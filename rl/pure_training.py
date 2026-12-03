"""Pure-RL training/evaluation helpers shared by scripts/train.py, scripts/evaluate_ai.py and tests.

Everything here uses standard `stable_baselines3.PPO` with raw 16-channel observations:
no action masking, no tactical shield, no BFS, no PBRS.
"""

import json
import math
import os
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rl.bomberman_env import (
    PURE_RL_BENCHMARKS,
    PURE_RL_REWARD_KEYS,
    PURE_RL_REWARD_WEIGHTS,
    BombermanEnv,
    pure_benchmark_seed,
    reward_weights_to_dict,
)
from rl.checkpoint_meta import (
    PURE_EGO_OBS_VERSION,
    PURE_OBS_VERSION,
    CheckpointMetadata,
    make_pure_rl_metadata,
    save_ppo_with_metadata,
)
from rl.rl_utils import EGO_SIZE, RAW_STATE_CHANNELS

PURE_RL_MODELS_ROOT = os.path.join("models", "pure_rl")
PURE_MAX_STEPS = 4000

# Stage -> held-out benchmark suite used for periodic evaluation and advancement gates
STAGE_BENCHMARK = {0: "B0_DUMMY", 1: "B0_ROOM", 2: "B1", 3: "B2"}

# Advancement gates. Each entry: (metric, op, threshold)
STAGE_GATES: Dict[str, List[tuple]] = {
    "B0_DUMMY": [
        ("avg_bombs_placed", ">=", 2.0),
        ("obstacle_block_rate", "<=", 0.35),
        ("bomb_self_escape_rate", ">=", 0.70),
        ("suicide_rate", "<=", 0.25),
        ("win_rate", ">=", 0.65),
    ],
    "B0_ROOM": [
        ("avg_bombs_placed", ">=", 3.0),
        ("obstacle_block_rate", "<=", 0.25),
        ("bomb_self_escape_rate", ">=", 0.75),
        ("suicide_rate", "<=", 0.20),
        ("win_rate", ">=", 0.60),
    ],
    "B0": [
        ("avg_bombs_placed", ">=", 4.0),
        ("obstacle_block_rate", "<=", 0.15),
        ("bomb_self_escape_rate", ">=", 0.75),
        ("suicide_rate", "<=", 0.25),
        ("win_rate", ">=", 0.50),
    ],
    "B1": [
        ("win_rate", ">=", 0.50),
        ("bomb_self_escape_rate", ">=", 0.85),
        ("suicide_rate", "<=", 0.12),
        ("avg_kills", ">=", 0.55),
    ],
    "B2": [
        ("win_rate", ">=", 0.40),
        ("survival_rate", ">=", 0.60),
        ("suicide_rate", "<=", 0.10),
        ("bomb_self_escape_rate", ">=", 0.88),
    ],
}


def default_pure_hyperparameters(ent_coef: float = 0.01) -> Dict[str, Any]:
    return dict(
        gamma=0.995,
        gae_lambda=0.95,
        n_steps=1024,
        batch_size=256,
        n_epochs=4,
        ent_coef=float(ent_coef),
        clip_range=0.2,
        max_grad_norm=0.5,
        learning_rate_start=3.0e-4,
        learning_rate_end=4.0e-5,
        features_dim=128,
        share_features_extractor=False,
        ego_obs=True,
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
    )


def pure_policy_kwargs(
    features_dim: int = 128,
    share_features_extractor: bool = False,
    ego_obs: bool = True,
) -> Dict[str, Any]:
    from rl.bomberman_env import BombermanCNN, EgoCNN

    extractor_cls = EgoCNN if ego_obs else BombermanCNN
    return dict(
        features_extractor_class=extractor_cls,
        features_extractor_kwargs=dict(features_dim=int(features_dim)),
        share_features_extractor=bool(share_features_extractor),
        net_arch=dict(pi=[128, 64], vf=[128, 64]),
        normalize_images=False,
    )


def build_pure_metadata(
    stage: Optional[int],
    hyperparameters: Dict[str, Any],
    run_name: Optional[str],
    width: int = 15,
    height: int = 13,
    ego_obs: bool = True,
) -> CheckpointMetadata:
    obs_shape = [RAW_STATE_CHANNELS, EGO_SIZE, EGO_SIZE] if ego_obs else [RAW_STATE_CHANNELS, height, width]
    return make_pure_rl_metadata(
        curriculum_stage=stage,
        reward_weights=reward_weights_to_dict(PURE_RL_REWARD_WEIGHTS, PURE_RL_REWARD_KEYS),
        hyperparameters=hyperparameters,
        obs_shape=obs_shape,
        run_name=run_name,
        obs_version=PURE_EGO_OBS_VERSION if ego_obs else PURE_OBS_VERSION,
        features_extractor="EgoCNN" if ego_obs else "BombermanCNN",
    )


def make_pure_train_env(
    rank: int,
    base_seed: int,
    stage: int,
    self_play_model_path: Optional[str] = None,
    ego_obs: bool = True,
    shaping_scale: float = 0.0,
) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        worker_seed = int(base_seed) + int(rank) * 1009
        env = BombermanEnv(
            pure_rl=True,
            pure_curriculum_stage=int(stage),
            max_steps=PURE_MAX_STEPS,
            self_play_model_path=self_play_model_path,
            ego_obs=ego_obs,
            shaping_scale=shaping_scale,
        )
        env.reset(seed=worker_seed)
        return Monitor(env, info_keywords=("is_success", "win"))
    return _init


# ----------------------------------------------------------------------
# Metric aggregation (pooled rates; undefined rates reported as NaN)
# ----------------------------------------------------------------------

def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return float(np.mean(vals)) if vals else 0.0


def aggregate_episode_metrics(episodes: List[Dict[str, Any]]) -> Dict[str, float]:
    n = len(episodes)
    if n == 0:
        return {"episodes": 0}
    detonated = sum(int(e.get("bombs_detonated", 0)) for e in episodes)
    self_damaged = sum(int(e.get("bombs_self_damaged", 0)) for e in episodes)
    attempts = sum(int(e.get("move_attempts", 0)) for e in episodes)
    blocked = sum(int(e.get("move_blocked", 0)) for e in episodes)
    return {
        "episodes": n,
        "win_rate": _mean(e.get("won", 0.0) for e in episodes),
        "survival_rate": _mean(e.get("survived", 0.0) for e in episodes),
        "suicide_rate": _mean(e.get("suicided", 0.0) for e in episodes),
        "loss_rate": _mean(e.get("lost", 0.0) for e in episodes),
        "draw_rate": _mean(e.get("draw", 0.0) for e in episodes),
        # Pooled exact metric: own bombs that detonated without damaging their owner
        "bomb_self_escape_rate": (float(detonated - self_damaged) / detonated) if detonated > 0 else float("nan"),
        "obstacle_block_rate": (float(blocked) / attempts) if attempts > 0 else 0.0,
        "avg_bombs_placed": _mean(e.get("bombs_placed", 0) for e in episodes),
        "avg_bombs_detonated": _mean(e.get("bombs_detonated", 0) for e in episodes),
        "avg_kills": _mean(e.get("kills", 0) for e in episodes),
        "avg_enemies_hit": _mean(e.get("enemies_hit", 0) for e in episodes),
        "avg_walls_destroyed": _mean(e.get("walls_destroyed", 0) for e in episodes),
        "avg_powerups": _mean(e.get("powerups", 0) for e in episodes),
        "avg_self_hits": _mean(e.get("self_hits", 0) for e in episodes),
        "avg_sd_deaths": _mean(e.get("sd_deaths", 0) for e in episodes),
        "avg_lives_lost": _mean(e.get("lives_lost", 0) for e in episodes),
        "avg_ticks": _mean(e.get("ticks", 0) for e in episodes),
        "avg_idle_actions": _mean(e.get("idle_actions", 0) for e in episodes),
        "avg_steps": _mean(e.get("steps", 0) for e in episodes),
    }


def check_gate(suite: str, metrics: Dict[str, float]) -> Dict[str, Any]:
    results = []
    passed_all = True
    for key, op, threshold in STAGE_GATES.get(suite, []):
        value = float(metrics.get(key, float("nan")))
        ok = (not math.isnan(value)) and (value >= threshold if op == ">=" else value <= threshold)
        passed_all = passed_all and ok
        results.append(dict(metric=key, op=op, threshold=threshold, value=value, passed=ok))
    return {"suite": suite, "passed": passed_all, "checks": results}


def format_metrics_line(m: Dict[str, float]) -> str:
    esc = m.get("bomb_self_escape_rate", float("nan"))
    esc_str = "  n/a" if math.isnan(esc) else f"{esc * 100:5.1f}%"
    return (
        f"Win {m.get('win_rate', 0) * 100:5.1f}% | Surv {m.get('survival_rate', 0) * 100:5.1f}% | "
        f"Suic {m.get('suicide_rate', 0) * 100:5.1f}% | Esc {esc_str} | "
        f"Blk {m.get('obstacle_block_rate', 0) * 100:5.1f}% | Bombs {m.get('avg_bombs_placed', 0):4.1f} | "
        f"Kills {m.get('avg_kills', 0):4.2f} | Hits {m.get('avg_enemies_hit', 0):4.2f} | "
        f"Walls {m.get('avg_walls_destroyed', 0):4.1f}"
    )


# ----------------------------------------------------------------------
# Deterministic held-out benchmark evaluation (plain model.predict, no mask/shield)
# ----------------------------------------------------------------------

def run_pure_episodes(
    model: Any,
    n_episodes: int,
    deterministic: bool = False,
    suite: Optional[str] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
    seed_fn: Callable[[int], int] = pure_benchmark_seed,
    ego_obs: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    if ego_obs is None:
        meta = getattr(model, "bomberman_metadata", None)
        if meta is not None:
            ego_obs = bool(meta.is_ego_obs)
        else:
            shape = getattr(getattr(model, "observation_space", None), "shape", None)
            ego_obs = bool(shape and len(shape) == 3 and int(shape[1]) == EGO_SIZE and int(shape[2]) == EGO_SIZE)
    kwargs = dict(pure_rl=True, max_steps=PURE_MAX_STEPS, ego_obs=bool(ego_obs), shaping_scale=0.0)
    if suite is not None:
        kwargs["pure_benchmark"] = suite
    if env_kwargs:
        kwargs.update(env_kwargs)
    env = BombermanEnv(**kwargs)
    episodes: List[Dict[str, Any]] = []
    for i in range(int(n_episodes)):
        obs, _ = env.reset(seed=seed_fn(i))
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            if terminated or truncated:
                episodes.append(info["episode_metrics"])
                break
    env.close()
    return episodes


def evaluate_pure_benchmark(
    model: Any,
    suite: str,
    n_episodes: int = 100,
    deterministic: bool = False,
    ego_obs: Optional[bool] = None,
) -> Dict[str, float]:
    if suite not in PURE_RL_BENCHMARKS:
        raise ValueError(f"Unknown benchmark suite: {suite}")
    return aggregate_episode_metrics(
        run_pure_episodes(model, n_episodes, deterministic, suite=suite, ego_obs=ego_obs)
    )


# ----------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _fmt_hms(seconds: float) -> str:
    """Formats non-negative seconds as HH:MM:SS without wrapping at 24h."""
    h, rem = divmod(int(max(0, seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class PureEpisodeMetricsCallback(BaseCallback):
    """Rolling training-episode metrics (win / survival / suicide / escape / block rates)."""

    def __init__(self, total_timesteps: int, log_freq_steps: int = 4096,
                 history_path: Optional[str] = None, window: int = 100, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = int(total_timesteps)
        self.log_freq_steps = int(log_freq_steps)
        self.history_path = history_path
        self.window = int(window)
        self.episodes: List[Dict[str, Any]] = []
        self.rewards: List[float] = []
        self.history: List[Dict[str, Any]] = []
        self._last_logged = 0
        self._start_time: float = 0.0
        self._start_timesteps: int = 0

    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()
        self._start_timesteps = int(self.model.num_timesteps)
        self._last_logged = self._start_timesteps

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("episode_metrics") is not None:
                self.episodes.append(info["episode_metrics"])
                self.episodes = self.episodes[-self.window:]
            if "episode" in info:
                self.rewards.append(float(info["episode"]["r"]))
                self.rewards = self.rewards[-self.window:]
        if self.num_timesteps - self._last_logged >= self.log_freq_steps and self.episodes:
            self._last_logged = int(self.num_timesteps)
            run_steps = max(1, int(self.num_timesteps) - self._start_timesteps)
            elapsed = max(1e-6, time.perf_counter() - self._start_time)
            fps = run_steps / elapsed
            remaining = max(0, self.total_timesteps - run_steps)
            eta_sec = remaining / max(fps, 1e-6)
            finish_time = (datetime.now() + timedelta(seconds=eta_sec)).strftime("%H:%M:%S")

            m = aggregate_episode_metrics(self.episodes)
            m["mean_reward"] = _mean(self.rewards)
            m["timesteps"] = int(self.num_timesteps)
            m["fps"] = round(fps, 1)
            m["elapsed_sec"] = round(elapsed, 1)
            m["eta_sec"] = round(eta_sec, 1)
            self.history.append(_json_safe(m))
            for key in ("win_rate", "survival_rate", "suicide_rate", "obstacle_block_rate",
                        "avg_bombs_placed", "avg_kills"):
                self.logger.record(f"pure/{key}", m[key])
            if not math.isnan(m["bomb_self_escape_rate"]):
                self.logger.record("pure/bomb_self_escape_rate", m["bomb_self_escape_rate"])
            if self.history_path:
                with open(self.history_path, "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)
            if self.verbose:
                pct = 100.0 * min(1.0, run_steps / max(1, self.total_timesteps))
                print(f"[{pct:5.1f}%] step {run_steps:>9,}/{self.total_timesteps:,} | "
                      f"{fps:5.0f} sps | Elapsed {_fmt_hms(elapsed)} | ETA {_fmt_hms(eta_sec)} (~{finish_time}) | "
                      f"Rew {m['mean_reward']:+7.3f} | {format_metrics_line(m)}", flush=True)
        return True


class PureCheckpointCallback(BaseCallback):
    """Periodic checkpoints with embedded bomberman_meta.json."""

    def __init__(self, save_freq_steps: int, save_dir: str, prefix: str,
                 metadata: CheckpointMetadata, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq_steps = max(1, int(save_freq_steps))
        self.save_dir = save_dir
        self.prefix = prefix
        self.metadata = metadata
        self._last = 0

    def _on_training_start(self) -> None:
        self._last = int(self.model.num_timesteps)
        os.makedirs(self.save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.save_freq_steps:
            self._last = int(self.num_timesteps)
            path = os.path.join(self.save_dir, f"{self.prefix}_{self.num_timesteps}_steps.zip")
            save_ppo_with_metadata(self.model, path, self.metadata)
        return True


class ShapingAnnealCallback(BaseCallback):
    """Linearly anneals training-only shaping_scale from start_scale to end_scale."""

    def __init__(self, start_scale: float, end_scale: float, total_timesteps: int):
        super().__init__(verbose=0)
        self.start_scale = float(start_scale)
        self.end_scale = float(end_scale)
        self.total_timesteps = max(1, int(total_timesteps))
        self._start_steps = 0

    def _on_training_start(self) -> None:
        self._start_steps = int(self.model.num_timesteps)
        self.training_env.env_method("set_shaping_scale", self.start_scale)

    def _on_step(self) -> bool:
        progress = min(1.0, max(0.0, float(self.num_timesteps - self._start_steps) / float(self.total_timesteps)))
        scale = self.start_scale + progress * (self.end_scale - self.start_scale)
        self.training_env.env_method("set_shaping_scale", scale)
        return True


class PureBenchmarkEvalCallback(BaseCallback):
    """Periodic evaluation on the stage's held-out benchmark suite (fixed seeds, zero shaping).

    Saves best/best_model.zip (with metadata) by win rate, tie-broken by lower suicide rate.
    """

    def __init__(self, suite: str, eval_freq_steps: int, n_episodes: int, best_dir: str,
                 metadata: CheckpointMetadata, history_path: Optional[str] = None,
                 deterministic: bool = False, ego_obs: bool = True, verbose: int = 1):
        super().__init__(verbose)
        self.suite = suite
        self.eval_freq_steps = max(1, int(eval_freq_steps))
        self.n_episodes = int(n_episodes)
        self.best_dir = best_dir
        self.metadata = metadata
        self.history_path = history_path
        self.deterministic = bool(deterministic)
        self.ego_obs = bool(ego_obs)
        self.history: List[Dict[str, Any]] = []
        self.best_score: Optional[tuple] = None
        self._last = 0

    def _on_training_start(self) -> None:
        self._last = int(self.model.num_timesteps)
        os.makedirs(self.best_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last < self.eval_freq_steps:
            return True
        self._last = int(self.model.num_timesteps)
        m = evaluate_pure_benchmark(
            self.model, self.suite, self.n_episodes,
            deterministic=self.deterministic, ego_obs=self.ego_obs,
        )
        gate = check_gate(self.suite, m)
        score = (round(m["win_rate"], 6), -round(m["suicide_rate"], 6))
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score = score
            save_ppo_with_metadata(self.model, os.path.join(self.best_dir, "best_model.zip"), self.metadata)
        entry = dict(timesteps=int(self.num_timesteps), suite=self.suite, deterministic=self.deterministic,
                     metrics=m, gate_passed=gate["passed"], new_best=improved)
        self.history.append(_json_safe(entry))
        if self.history_path:
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)
        self.logger.record(f"eval_{self.suite}/win_rate", m["win_rate"])
        self.logger.record(f"eval_{self.suite}/suicide_rate", m["suicide_rate"])
        if self.verbose:
            mode = "DET" if self.deterministic else "STO"
            flag = " NEW BEST" if improved else ""
            gate_str = "GATE PASS" if gate["passed"] else "gate fail"
            print(f"[EVAL {self.suite} x{self.n_episodes} {mode}] step {self.num_timesteps:,} | "
                  f"{format_metrics_line(m)} | {gate_str}{flag}", flush=True)
        return True


class PureSelfPlaySnapshotCallback(BaseCallback):
    """Stage 3: periodically refreshes the frozen pure-RL opponent snapshot (atomic replace)."""

    def __init__(self, snapshot_path: str, update_freq_steps: int, metadata: CheckpointMetadata,
                 verbose: int = 1):
        super().__init__(verbose)
        self.snapshot_path = snapshot_path
        self.update_freq_steps = max(1, int(update_freq_steps))
        self.metadata = metadata
        self._last = 0

    def _on_training_start(self) -> None:
        self._last = int(self.model.num_timesteps)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.update_freq_steps:
            self._last = int(self.num_timesteps)
            tmp = self.snapshot_path[:-4] + ".tmp.zip"
            save_ppo_with_metadata(self.model, tmp, self.metadata)
            os.replace(tmp, self.snapshot_path)
            if self.verbose:
                print(f"[SELF-PLAY] refreshed pure-RL opponent snapshot at step {self.num_timesteps:,}", flush=True)
        return True
