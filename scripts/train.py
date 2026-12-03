#!/usr/bin/env python3
"""End-to-end PPO training pipeline for Playing with Fire 2 (Bomberman C++ Engine).

Features:
- WSL-safe & Low-RAM Architecture:
  * Enforces single-threaded OpenMP/BLAS/PyTorch pools (`OMP_NUM_THREADS=1`, `th.set_num_threads(1)`)
    before importing heavy libraries to prevent CPU thread-pool oversubscription (150+ threads on 12-core WSL).
  * Defaults to `DummyVecEnv` (single-process in-memory vectorized envs) so all training and evaluation
    environments run inside 1 Python process (~280 MB total RSS instead of 13 processes × 300 MB = 3.9 GB OOM).
  * Supports optional `--vec-env subproc` with capped worker count if desired on high-RAM machines.
- Reproducible seeding across Python, NumPy, PyTorch, Gymnasium, and C++ `bme.seed_rng`
- Multi-scenario curriculum diversity (1-3 bots, 35-75% walls, Hammer/Ring/Speed/Sudden Death exposure)
- Periodic CheckpointCallback + deterministic EvalCallback + live EpisodeMetricsCallback
- Supports both Pilot Training (--pilot, 150,000 steps) and Full Training (1,500,000 steps)
- Supports resuming/fine-tuning from an existing checkpoint (--resume <path>)
"""

from __future__ import annotations

import os

# Must be set BEFORE importing numpy / torch to prevent OpenMP / MKL / OpenBLAS thread explosion in WSL
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import argparse
import gc
import json
import multiprocessing
import random
import shutil
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import bomberman_engine as bme
from rl.bomberman_env import BombermanCNN, BombermanEnv, EgoCNN, _get_shared_opponent_model

# Cap PyTorch CPU threads so training never starves the WSL host or VS Code / Antigravity IDE server
th.set_num_threads(2)
try:
    th.set_num_interop_threads(1)
except RuntimeError:
    pass


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, and C++ engine RNG."""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)
    bme.seed_rng(int(seed) & 0xFFFFFFFF)


def linear_schedule(initial_value: float, final_value: float = 5e-5) -> Callable[[float], float]:
    """Linear learning rate schedule from initial_value down to final_value."""
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


class EpisodeMetricsCallback(BaseCallback):
    """Logs detailed Bomberman gameplay metrics with a live progress bar, ETA, FPS, and game stats."""

    def __init__(
        self,
        total_timesteps: int,
        log_freq_steps: int = 4096,
        history_path: Optional[str] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.log_freq_steps = log_freq_steps
        self.history_path = history_path
        self._last_logged_step = 0
        self.ep_buffer: deque = deque(maxlen=80)
        self.reward_buffer: deque = deque(maxlen=80)
        self.history: List[Dict[str, Any]] = []
        self.start_time = time.perf_counter()
        self.start_timesteps = 0

    def _on_training_start(self) -> None:
        self.start_time = time.perf_counter()
        self.start_timesteps = int(self.model.num_timesteps)
        self._last_logged_step = self.start_timesteps

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep_m = info.get("episode_metrics")
            if ep_m is not None:
                self.ep_buffer.append(ep_m)
            if "episode" in info:
                self.reward_buffer.append(float(info["episode"]["r"]))

        current_step = self.num_timesteps
        if current_step - self._last_logged_step >= self.log_freq_steps and len(self.ep_buffer) > 0:
            self._last_logged_step = current_step
            run_steps = max(1, current_step - self.start_timesteps)
            elapsed = max(1e-6, time.perf_counter() - self.start_time)
            fps = int(run_steps / elapsed)
            progress = min(1.0, run_steps / max(1, self.total_timesteps))
            eta_seconds = int(max(0, self.total_timesteps - run_steps) / max(fps, 1))
            eta_str = time.strftime("%H:%M:%S", time.gmtime(max(0, eta_seconds)))
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(int(elapsed)))

            def mean_key(k: str) -> float:
                return float(np.mean([m.get(k, 0.0) for m in self.ep_buffer]))

            mean_rew = float(np.mean(self.reward_buffer)) if self.reward_buffer else 0.0
            win_pct = mean_key("won") * 100.0
            loss_pct = mean_key("lost") * 100.0
            draw_pct = mean_key("draw") * 100.0
            surv_pct = mean_key("survived") * 100.0
            kills = mean_key("kills")
            hits = mean_key("enemies_hit")
            lives_lost = mean_key("lives_lost")
            walls = mean_key("walls_destroyed")
            bombs = mean_key("bombs_placed")
            tact_bombs = mean_key("tactical_bombs")
            pushes = mean_key("bombs_pushed")
            dodges = mean_key("successful_dodges")
            shields = mean_key("shield_interventions")
            traps = mean_key("traps_created")
            rew_term = mean_key("rew_term")
            rew_combat = mean_key("rew_combat")
            rew_prog = mean_key("rew_prog")
            rew_pbrs = mean_key("rew_pbrs")
            rew_time = mean_key("rew_time")
            rew_stag = mean_key("rew_stagnation")

            bar_len = 16
            filled = int(progress * bar_len)
            bar = "█" * filled + "░" * (bar_len - filled)

            entry = {
                "timesteps": int(run_steps),
                "total_model_timesteps": int(current_step),
                "fps": fps,
                "elapsed_sec": round(elapsed, 1),
                "episodes_in_window": len(self.ep_buffer),
                "mean_reward": round(mean_rew, 2),
                "win_rate": round(win_pct, 2),
                "loss_rate": round(loss_pct, 2),
                "draw_rate": round(draw_pct, 2),
                "survival_rate": round(surv_pct, 2),
                "avg_kills": round(kills, 3),
                "avg_enemies_hit": round(hits, 3),
                "avg_lives_lost": round(lives_lost, 3),
                "avg_walls_destroyed": round(walls, 2),
                "avg_bombs_placed": round(bombs, 2),
                "avg_tactical_bombs": round(tact_bombs, 2),
                "avg_bombs_pushed": round(pushes, 3),
                "avg_dodges": round(dodges, 2),
                "avg_shield_interventions": round(shields, 2),
                "avg_traps_created": round(traps, 2),
                "reward_breakdown": {
                    "terminal": round(rew_term, 2),
                    "combat": round(rew_combat, 2),
                    "progression": round(rew_prog, 2),
                    "pbrs": round(rew_pbrs, 2),
                    "time": round(rew_time, 2),
                    "stagnation": round(rew_stag, 2),
                },
            }
            self.history.append(entry)

            if self.history_path:
                os.makedirs(os.path.dirname(self.history_path) or ".", exist_ok=True)
                with open(self.history_path, "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)

            if self.verbose >= 1:
                print(
                    f"[{bar}] {progress * 100:5.1f}% | "
                    f"Step {run_steps:>7,}/{self.total_timesteps:,} | "
                    f"FPS: {fps:>4d} | "
                    f"Time: {elapsed_str} (ETA: {eta_str}) | "
                    f"Rew: {mean_rew:>6.1f} | "
                    f"W/L/D: {win_pct:4.1f}/{loss_pct:4.1f}/{draw_pct:4.1f}% | "
                    f"Kills: {kills:4.2f} | Hits: {hits:4.2f} | "
                    f"Walls: {walls:4.1f} | Bombs: {bombs:4.1f} | "
                    f"Push: {pushes:4.2f} | "
                    f"R[T:{rew_term:+.1f} C:{rew_combat:+.1f} P:{rew_prog:+.1f} B:{rew_pbrs:+.1f} S:{rew_stag:+.1f}]",
                    flush=True,
                )
        return True


class SelfPlaySnapshotCallback(BaseCallback):
    """Periodically writes an atomic snapshot of the current policy for League Self-Play workers."""

    def __init__(self, snapshot_path: str, update_freq_steps: int = 250000, verbose: int = 1):
        super().__init__(verbose)
        self.snapshot_path = snapshot_path
        self.update_freq_steps = max(1, int(update_freq_steps))
        self._last_update_step = 0

    def _on_training_start(self) -> None:
        self._last_update_step = int(self.model.num_timesteps)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_update_step >= self.update_freq_steps:
            self._last_update_step = int(self.num_timesteps)
            tmp_base = self.snapshot_path[:-4] + ".tmp" if self.snapshot_path.endswith(".zip") else self.snapshot_path + ".tmp"
            tmp_zip = tmp_base + ".zip"
            self.model.save(tmp_base)
            os.replace(tmp_zip, self.snapshot_path)
            gc.collect()
            if self.verbose >= 1:
                print(
                    f"🔄 [League Self-Play] Refreshed opponent snapshot at total step {self.num_timesteps:,} -> {self.snapshot_path}",
                    flush=True,
                )
        return True


def make_train_env(
    rank: int,
    base_seed: int,
    total_envs: int = 4,
    total_timesteps: int = 1500000,
    self_play_model_path: Optional[str] = None,
    pure_self_play: bool = False,
    use_bfs_channels: bool = False,
    mask_mode: str = "clean",
    gamma: float = 0.995,
) -> Callable[[], Monitor]:
    """Create a seeded worker environment with synchronized 3-phase skill curriculum or 100% Pure Self-Play."""
    def _init() -> Monitor:
        th.set_num_threads(1)
        worker_seed = base_seed + rank * 1009
        seed_everything(worker_seed)
        has_sp = bool(self_play_model_path and (pure_self_play or os.path.exists(self_play_model_path)))
        worker_target_steps = max(1, int(total_timesteps) // max(1, int(total_envs)))
        env = BombermanEnv(
            max_steps=1500,
            max_match_ticks=3600,
            num_bots=3,
            num_ai_opponents=3 if pure_self_play else (1 if has_sp else 0),
            self_play_model_path=self_play_model_path if has_sp else None,
            pure_self_play=pure_self_play,
            wall_density=65,
            use_bfs_channels=use_bfs_channels,
            mask_mode=mask_mode,
            sudden_death_ticks=1200,
            gamma=gamma,
            curriculum_slot=rank,
            worker_target_steps=worker_target_steps,
        )
        env.reset(seed=worker_seed)
        return Monitor(env, info_keywords=("is_success", "win"))
    return _init


def make_eval_env(
    base_seed: int,
    self_play_model_path: Optional[str] = None,
    use_bfs_channels: bool = False,
    mask_mode: str = "clean",
    gamma: float = 0.995,
) -> Callable[[], Monitor]:
    """Create a lightweight in-process evaluation environment against DumbBots."""
    def _init() -> Monitor:
        eval_seed = base_seed + 50000
        seed_everything(eval_seed)
        env = BombermanEnv(
            max_steps=1500,
            max_match_ticks=3600,
            num_bots=2,
            num_ai_opponents=0,
            wall_density=55,
            sudden_death_ticks=1200,
            use_bfs_channels=use_bfs_channels,
            mask_mode=mask_mode,
            randomize_curriculum=True,
            gamma=gamma,
        )
        env.reset(seed=eval_seed)
        return Monitor(env, info_keywords=("is_success", "win"))
    return _init


def run_pure_training(args: argparse.Namespace) -> None:
    """Pure-RL training: standard PPO + raw 16-channel observations, isolated under models/pure_rl/."""
    from rl.checkpoint_meta import read_checkpoint_metadata, save_ppo_with_metadata, write_run_manifest
    from rl.pure_training import (
        PURE_RL_MODELS_ROOT,
        STAGE_BENCHMARK,
        PureBenchmarkEvalCallback,
        PureCheckpointCallback,
        PureEpisodeMetricsCallback,
        PureSelfPlaySnapshotCallback,
        ShapingAnnealCallback,
        build_pure_metadata,
        default_pure_hyperparameters,
        make_pure_train_env,
        pure_policy_kwargs,
    )

    # Hard safety rails: pure RL never masks and never touches GUI default checkpoints.
    args.mask_actions = False
    args.export_gui = False
    stage = int(args.stage)
    timesteps = 150000 if (args.pilot and args.timesteps == 1500000) else int(args.timesteps)
    run_name = args.run_name or f"pure_s{stage}_{timesteps // 1000}k_seed{args.seed}"
    if os.sep in run_name or run_name.startswith("."):
        raise SystemExit(f"--run-name must be a plain directory name, got: {run_name}")
    run_dir = os.path.join(PURE_RL_MODELS_ROOT, run_name)
    if os.path.exists(run_dir) and os.listdir(run_dir):
        raise SystemExit(f"Refusing to overwrite existing run directory {run_dir}; pass a new --run-name.")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)

    ego_obs = True
    if args.resume:
        resume_meta = read_checkpoint_metadata(args.resume)
        if not resume_meta.pure_rl:
            raise SystemExit(f"--resume {args.resume} is not a pure-RL checkpoint; pure RL must start from scratch "
                             "or from another pure-RL checkpoint.")
        ego_obs = bool(resume_meta.is_ego_obs)

    default_shaping = {0: (1.0, 0.5), 1: (0.5, 0.0), 2: (0.0, 0.0), 3: (0.0, 0.0)}[stage]
    shaping_start = float(default_shaping[0] if args.shaping_start is None else args.shaping_start)
    shaping_end = float(default_shaping[1] if args.shaping_end is None else args.shaping_end)

    hyper = default_pure_hyperparameters(ent_coef=args.ent_coef)
    hyper.update(
        n_envs=int(args.n_envs),
        seed=int(args.seed),
        total_timesteps=timesteps,
        resumed_from=args.resume,
        ego_obs=ego_obs,
        shaping_start=shaping_start,
        shaping_end=shaping_end,
    )
    metadata = build_pure_metadata(stage, hyper, run_name, ego_obs=ego_obs)
    write_run_manifest(run_dir, metadata)

    # Stage 3 league self-play: frozen pure-RL snapshot lives inside this run directory.
    sp_path: Optional[str] = None
    if stage == 3:
        sp_path = os.path.join(run_dir, "frozen_opponent.zip")
        source = args.self_play_model or args.resume
        if source:
            src_meta = read_checkpoint_metadata(source)
            if not src_meta.pure_rl:
                raise SystemExit(f"Self-play opponent {source} is not a pure-RL checkpoint.")
            shutil.copy2(source, sp_path)

    seed_everything(args.seed)
    env_fns = [
        make_pure_train_env(i, args.seed, stage, sp_path, ego_obs=ego_obs, shaping_scale=shaping_start)
        for i in range(args.n_envs)
    ]
    if args.vec_env == "subproc" and args.n_envs > 1:
        multiprocessing.set_start_method("spawn", force=True)
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    lr = linear_schedule(hyper["learning_rate_start"], hyper["learning_rate_end"])
    if args.resume:
        print(f"Resuming pure-RL PPO from {args.resume}", flush=True)
        model = PPO.load(args.resume, env=env, device="cpu",
                         custom_objects={"BombermanCNN": BombermanCNN, "EgoCNN": EgoCNN,
                                         "learning_rate": lr, "ent_coef": hyper["ent_coef"]},
                         seed=args.seed, verbose=0)
    else:
        model = PPO(
            "CnnPolicy",
            env,
            policy_kwargs=pure_policy_kwargs(
                hyper["features_dim"],
                share_features_extractor=hyper["share_features_extractor"],
                ego_obs=ego_obs,
            ),
            learning_rate=lr,
            n_steps=hyper["n_steps"],
            batch_size=hyper["batch_size"],
            n_epochs=hyper["n_epochs"],
            ent_coef=hyper["ent_coef"],
            gamma=hyper["gamma"],
            gae_lambda=hyper["gae_lambda"],
            clip_range=hyper["clip_range"],
            max_grad_norm=hyper["max_grad_norm"],
            device="cpu",
            seed=args.seed,
            verbose=0,
        )
    if sp_path and not os.path.exists(sp_path):
        save_ppo_with_metadata(model, sp_path, metadata)

    suite = STAGE_BENCHMARK[stage]
    cb_list: List[BaseCallback] = [
        PureCheckpointCallback(args.save_freq, ckpt_dir, f"ppo_{run_name}", metadata),
        PureBenchmarkEvalCallback(suite, args.eval_freq, args.eval_episodes, best_dir, metadata,
                                  history_path=os.path.join(run_dir, "eval_history.json"),
                                  deterministic=False, ego_obs=ego_obs),
        PureEpisodeMetricsCallback(timesteps, log_freq_steps=2048 if args.pilot else 4096,
                                   history_path=os.path.join(run_dir, "training_metrics.json")),
    ]
    if shaping_start > 0.0 or shaping_end > 0.0:
        cb_list.append(ShapingAnnealCallback(shaping_start, shaping_end, timesteps))
    if sp_path and args.self_play_update_freq > 0:
        cb_list.append(PureSelfPlaySnapshotCallback(sp_path, args.self_play_update_freq, metadata))

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(
        f"STARTING PURE-RL PPO [{run_name}] stage={stage} | {timesteps:,} steps | {args.n_envs} envs | "
        f"params={n_params:,} | ego={ego_obs} | shaping={shaping_start:.2f}->{shaping_end:.2f} | "
        f"mask=OFF shield=OFF bfs=OFF | eval {suite} x{args.eval_episodes}",
        flush=True,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=CallbackList(cb_list),
                reset_num_timesteps=not bool(args.resume))
    elapsed = time.perf_counter() - t0

    final_path = save_ppo_with_metadata(model, os.path.join(run_dir, "final_model.zip"), metadata)
    env.close()
    print(f"Pure-RL training complete in {elapsed:.1f}s ({int(timesteps / max(1e-6, elapsed))} sps). "
          f"Final: {final_path} | Best: {os.path.join(best_dir, 'best_model.zip')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bomberman PPO Agent (Pilot & Full Training)")
    parser.add_argument("--timesteps", type=int, default=1500000, help="Total training timesteps.")
    parser.add_argument("--pilot", action="store_true", help="Run Stage 4 Pilot training preset (150,000 steps).")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of vectorized environments (default: 4).")
    parser.add_argument(
        "--vec-env",
        type=str,
        choices=["dummy", "subproc"],
        default="dummy",
        help="Vectorized env backend: 'dummy' (in-process, ~280MB RAM, WSL-safe) or 'subproc' (multiprocess).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .zip to resume from.")
    parser.add_argument(
        "--self-play-model",
        type=str,
        default=None,
        help="Optional frozen checkpoint .zip for Self-Play opponents (defaults to --resume checkpoint if omitted).",
    )
    parser.add_argument(
        "--self-play",
        action="store_true",
        help="Enable mixed League Self-Play against --self-play-model (or --resume checkpoint if omitted).",
    )
    parser.add_argument(
        "--pure-self-play",
        action="store_true",
        help="Enable 100%% Pure League Self-Play (zero DumbBots, periodic automatic opponent snapshot updates).",
    )
    parser.add_argument(
        "--self-play-update-freq",
        type=int,
        default=250000,
        help="Steps between automatic League Self-Play opponent snapshot refreshes (default: 250000).",
    )
    parser.add_argument(
        "--no-self-play",
        action="store_true",
        help="Explicitly disable Self-Play AI opponents (default behavior unless --self-play or --self-play-model is passed).",
    )
    parser.add_argument(
        "--mask-actions",
        dest="mask_actions",
        action="store_true",
        default=True,
        help="Enable Invalid Action Masking via sb3_contrib.MaskablePPO (default: True).",
    )
    parser.add_argument(
        "--no-mask-actions",
        dest="mask_actions",
        action="store_false",
        help="Disable action masking and train with standard PPO.",
    )
    parser.add_argument(
        "--legacy-bfs",
        action="store_true",
        help="Use legacy 19-channel BFS observations and target-forced action masking (Option C). Default is Option B (17-channel pure C++ CNN + physics/suicide mask).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Run directory name under models/.")
    parser.add_argument("--export-gui", action="store_true", default=True, help="Export best/final model to GUI default paths.")
    # ---- Pure RL pipeline (standard PPO, raw 16ch obs, no mask/shield/BFS/PBRS) ----
    parser.add_argument(
        "--pure-rl",
        action="store_true",
        help="Train a pure-RL agent (standard PPO, raw 16-channel obs, no masking/shield/BFS/PBRS). "
             "Saves only under models/pure_rl/<run-name>/ and never exports to GUI default paths.",
    )
    parser.add_argument("--stage", type=int, choices=[0, 1, 2, 3], default=0, help="Pure-RL curriculum stage.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Pure-RL entropy coefficient (default 0.01).")
    parser.add_argument("--eval-freq", type=int, default=50000, help="Pure-RL benchmark eval frequency (total steps).")
    parser.add_argument("--eval-episodes", type=int, default=40, help="Pure-RL periodic eval episodes (gate uses 100).")
    parser.add_argument("--save-freq", type=int, default=100000, help="Pure-RL checkpoint frequency (total steps).")
    parser.add_argument("--shaping-start", type=float, default=None, help="Override initial training-only shaping scale.")
    parser.add_argument("--shaping-end", type=float, default=None, help="Override final training-only shaping scale.")
    args = parser.parse_args()

    if args.pure_rl:
        run_pure_training(args)
        return

    use_bfs_channels = bool(args.legacy_bfs)
    mask_mode = "legacy" if args.legacy_bfs else "clean"
    timesteps = 150000 if (args.pilot and args.timesteps == 1500000) else args.timesteps
    gamma = 0.995
    algo_tag = ("v10_legacy_bfs" if args.legacy_bfs else "v12_clean_cnn") if args.mask_actions else "v12_unmasked_cnn"
    run_name = args.run_name or (f"{algo_tag}_pilot" if args.pilot else f"{algo_tag}_{timesteps // 1000}k")
    run_dir = os.path.join("models", run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs("models/v3_best", exist_ok=True)

    sp_model_path: Optional[str] = None
    pure_self_play = bool(args.pure_self_play) and (not args.no_self_play)
    use_self_play = (pure_self_play or bool(args.self_play) or bool(args.self_play_model)) and (not args.no_self_play)
    frozen_sp_path = os.path.join(run_dir, "frozen_opponent.zip")
    if use_self_play:
        candidate_sp = args.self_play_model or args.resume
        if candidate_sp and os.path.exists(candidate_sp):
            loaded_sp, _ = _get_shared_opponent_model(candidate_sp, 13, 15)
            if loaded_sp is not None:
                # Copy frozen snapshot into run_dir so Self-Play opponent stays stable even if source is overwritten
                shutil.copy2(candidate_sp, frozen_sp_path)
                sp_model_path = frozen_sp_path
                mode_label = "100% PURE League Self-Play (0 DumbBots)" if pure_self_play else "League Self-Play"
                print(
                    f"🤖 {mode_label} Enabled — Initial Opponent: {candidate_sp} | Refresh every {args.self_play_update_freq:,} steps",
                    flush=True,
                )
            else:
                print(
                    f"ℹ️ Skipping incompatible Self-Play checkpoint ({candidate_sp} is not 15x13); using DumbBot opponents.",
                    flush=True,
                )
                pure_self_play = False
        elif pure_self_play:
            # Pure self-play from scratch: will seed frozen_opponent.zip right after model creation
            sp_model_path = frozen_sp_path
            print(
                f"🤖 100% PURE League Self-Play Enabled (from scratch) | Refresh every {args.self_play_update_freq:,} steps",
                flush=True,
            )
    else:
        print("🎯 Stage-1 Bot Mastery Mode (Self-Play OFF — pass --self-play or --pure-self-play to enable).", flush=True)

    seed_everything(args.seed)
    gc.collect()

    env_fns = [
        make_train_env(
            i,
            args.seed,
            args.n_envs,
            total_timesteps=timesteps,
            self_play_model_path=sp_model_path,
            pure_self_play=pure_self_play,
            use_bfs_channels=use_bfs_channels,
            mask_mode=mask_mode,
            gamma=gamma,
        )
        for i in range(args.n_envs)
    ]
    if args.vec_env == "subproc" and args.n_envs > 1:
        multiprocessing.set_start_method("spawn", force=True)
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    # Always keep eval_env in-process via DummyVecEnv (1 env) to save ~1.2 GB of idle worker RAM
    eval_env = DummyVecEnv([
        make_eval_env(
            args.seed,
            self_play_model_path=sp_model_path,
            use_bfs_channels=use_bfs_channels,
            mask_mode=mask_mode,
            gamma=gamma,
        )
    ])

    policy_kwargs = dict(
        features_extractor_class=BombermanCNN,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
        normalize_images=False,
    )

    if args.mask_actions:
        if args.resume and os.path.exists(args.resume):
            print(f"🔄 Resuming MaskablePPO training from checkpoint: {args.resume}", flush=True)
            model = MaskablePPO.load(
                args.resume,
                env=env,
                device="cpu",
                custom_objects={
                    "BombermanCNN": BombermanCNN,
                    "policy_class": MaskableActorCriticPolicy,
                    "rollout_buffer_class": MaskableRolloutBuffer,
                    "learning_rate": linear_schedule(2.0e-4, 4.0e-5),
                },
                seed=args.seed,
                verbose=0,
            )
        else:
            model = MaskablePPO(
                MaskableActorCriticPolicy,
                env,
                policy_kwargs=policy_kwargs,
                learning_rate=linear_schedule(3.0e-4, 4.0e-5),
                n_steps=512,
                batch_size=256,
                n_epochs=4,
                ent_coef=0.02,
                gamma=gamma,
                gae_lambda=0.95,
                clip_range=0.2,
                max_grad_norm=0.5,
                device="cpu",
                seed=args.seed,
                verbose=0,
            )
        eval_cb_cls = MaskableEvalCallback
    else:
        if args.resume and os.path.exists(args.resume):
            print(f"🔄 Resuming PPO training from checkpoint: {args.resume}", flush=True)
            model = PPO.load(
                args.resume,
                env=env,
                device="cpu",
                custom_objects={
                    "BombermanCNN": BombermanCNN,
                    "learning_rate": linear_schedule(2.0e-4, 4.0e-5),
                },
                seed=args.seed,
                verbose=0,
            )
        else:
            model = PPO(
                "CnnPolicy",
                env,
                policy_kwargs=policy_kwargs,
                learning_rate=linear_schedule(3.0e-4, 4.0e-5),
                n_steps=512,
                batch_size=256,
                n_epochs=4,
                ent_coef=0.02,
                gamma=gamma,
                gae_lambda=0.95,
                clip_range=0.2,
                max_grad_norm=0.5,
                device="cpu",
                seed=args.seed,
                verbose=0,
            )
        eval_cb_cls = EvalCallback

    if pure_self_play and sp_model_path and not os.path.exists(sp_model_path):
        tmp_base = sp_model_path[:-4] + ".tmp" if sp_model_path.endswith(".zip") else sp_model_path + ".tmp"
        model.save(tmp_base)
        os.replace(tmp_base + ".zip", sp_model_path)

    save_freq_total = 25000 if args.pilot else (250000 if timesteps >= 3000000 else 100000)
    eval_freq_total = 25000 if args.pilot else (200000 if timesteps >= 3000000 else 75000)
    save_freq_per_env = max(1, save_freq_total // args.n_envs)
    eval_freq_per_env = max(1, eval_freq_total // args.n_envs)

    ckpt_cb = CheckpointCallback(
        save_freq=save_freq_per_env,
        save_path=ckpt_dir,
        name_prefix=f"{'maskable_ppo' if args.mask_actions else 'ppo'}_{run_name}",
        save_replay_buffer=False,
    )
    eval_cb = eval_cb_cls(
        eval_env,
        best_model_save_path=best_dir,
        log_path=run_dir,
        eval_freq=eval_freq_per_env,
        n_eval_episodes=8,
        deterministic=True,
        render=False,
        verbose=1,
    )
    metrics_cb = EpisodeMetricsCallback(
        total_timesteps=timesteps,
        log_freq_steps=2048 if args.pilot else 4096,
        history_path=os.path.join(run_dir, "training_metrics.json"),
        verbose=1,
    )

    cb_list = [ckpt_cb, eval_cb, metrics_cb]
    if use_self_play and sp_model_path and args.self_play_update_freq > 0:
        cb_list.append(
            SelfPlaySnapshotCallback(
                snapshot_path=sp_model_path,
                update_freq_steps=args.self_play_update_freq,
                verbose=1,
            )
        )
    callbacks = CallbackList(cb_list)

    algo_name = "MaskablePPO" if args.mask_actions else "PPO"
    print(
        f"🚀 STARTING {algo_name.upper()} TRAINING [{run_name}] — {timesteps:,} timesteps | "
        f"{args.n_envs} envs ({args.vec_env.upper()}) | Seed={args.seed} | ActionMasking={'ON' if args.mask_actions else 'OFF'} | WSL Low-RAM Safe Mode",
        flush=True,
    )
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        reset_num_timesteps=not bool(args.resume),
    )
    elapsed = time.perf_counter() - t0

    final_path = os.path.join(run_dir, "final_model.zip")
    model.save(final_path)
    best_model_zip = os.path.join(best_dir, "best_model.zip")

    if args.export_gui:
        source_for_gui = best_model_zip if os.path.exists(best_model_zip) else final_path
        shutil.copy2(source_for_gui, "models/v3_best/best_model.zip")
        shutil.copy2(final_path, "models/ppo_grandmaster_v3.zip")

    env.close()
    eval_env.close()
    print(
        f"✅ Training Complete in {elapsed:.1f}s ({int(timesteps / max(1e-6, elapsed))} fps)! "
        f"Saved final model to {final_path} and best model to {best_model_zip}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
