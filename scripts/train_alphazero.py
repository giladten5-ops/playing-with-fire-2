#!/usr/bin/env python3
"""Iterative AlphaZero C++17 Neural MCTS Self-Play & Training Pipeline."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import torch as th
import torch.nn.functional as F

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import bomberman_engine as bme
from rl.alphazero_net import (
    AZNet,
    augment_batch_4x,
    load_az_checkpoint,
    save_az_checkpoint,
)

MODELS_AZ_DIR = os.path.join("models", "alphazero")


class RollingAZReplayBuffer:
    """RAM-safe uint8 rolling replay buffer keeping newest samples up to `max_size`."""

    def __init__(self, max_size: int = 120000) -> None:
        self.max_size = int(max_size)
        self.obs: Optional[np.ndarray] = None
        self.scalars: Optional[np.ndarray] = None
        self.px: Optional[np.ndarray] = None
        self.py: Optional[np.ndarray] = None
        self.pi: Optional[np.ndarray] = None
        self.z: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return 0 if self.obs is None else int(self.obs.shape[0])

    def add_batch(self, batch: Dict[str, Any], rng: np.random.Generator) -> None:
        n_new = int(batch["num_samples"])
        if n_new <= 0:
            return
        new_obs = np.asarray(batch["obs"], dtype=np.uint8)
        new_sc = np.asarray(batch["scalars"], dtype=np.float32)
        new_px = np.asarray(batch["px"], dtype=np.int32)
        new_py = np.asarray(batch["py"], dtype=np.int32)
        new_pi = np.asarray(batch["pi"], dtype=np.float32)
        new_z = np.asarray(batch["z"], dtype=np.float32)

        if n_new > self.max_size:
            sel = rng.choice(n_new, size=self.max_size, replace=False)
            new_obs, new_sc = new_obs[sel], new_sc[sel]
            new_px, new_py = new_px[sel], new_py[sel]
            new_pi, new_z = new_pi[sel], new_z[sel]

        if self.obs is None:
            self.obs, self.scalars = new_obs, new_sc
            self.px, self.py = new_px, new_py
            self.pi, self.z = new_pi, new_z
            return

        keep = max(0, self.max_size - len(new_obs))
        if keep < len(self):
            idx = rng.choice(len(self), size=keep, replace=False) if keep > 0 else np.empty(0, dtype=np.int64)
            self.obs = np.concatenate([self.obs[idx], new_obs], axis=0)
            self.scalars = np.concatenate([self.scalars[idx], new_sc], axis=0)
            self.px = np.concatenate([self.px[idx], new_px], axis=0)
            self.py = np.concatenate([self.py[idx], new_py], axis=0)
            self.pi = np.concatenate([self.pi[idx], new_pi], axis=0)
            self.z = np.concatenate([self.z[idx], new_z], axis=0)
        else:
            self.obs = np.concatenate([self.obs, new_obs], axis=0)
            self.scalars = np.concatenate([self.scalars, new_sc], axis=0)
            self.px = np.concatenate([self.px, new_px], axis=0)
            self.py = np.concatenate([self.py, new_py], axis=0)
            self.pi = np.concatenate([self.pi, new_pi], axis=0)
            self.z = np.concatenate([self.z, new_z], axis=0)

    def save(self, path: str) -> None:
        """Atomically persists the replay buffer to a compressed .npz archive."""
        if len(self) == 0 or self.obs is None:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                obs=self.obs,
                scalars=self.scalars,
                px=self.px,
                py=self.py,
                pi=self.pi,
                z=self.z,
            )
        os.replace(tmp_path, path)

    def load(self, path: str, rng: np.random.Generator) -> bool:
        """Loads a saved .npz replay buffer, trimming safely to `max_size`."""
        if not os.path.isfile(path):
            return False
        with np.load(path, allow_pickle=False) as data:
            obs = np.asarray(data["obs"], dtype=np.uint8)
            scalars = np.asarray(data["scalars"], dtype=np.float32)
            px = np.asarray(data["px"], dtype=np.int32)
            py = np.asarray(data["py"], dtype=np.int32)
            pi = np.asarray(data["pi"], dtype=np.float32)
            z = np.asarray(data["z"], dtype=np.float32)

        n = int(obs.shape[0])
        if n <= 0:
            return False
        if n > self.max_size:
            sel = rng.choice(n, size=self.max_size, replace=False)
            obs, scalars = obs[sel], scalars[sel]
            px, py = px[sel], py[sel]
            pi, z = pi[sel], z[sel]

        self.obs, self.scalars = obs, scalars
        self.px, self.py = px, py
        self.pi, self.z = pi, z
        return True


def resolve_resume_state(
    models_dir: str,
    resume_flag: bool,
    fresh_flag: bool,
) -> Tuple[bool, int, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Determines whether to resume from an existing champion or start fresh from Iter 0."""
    if resume_flag and fresh_flag:
        raise ValueError("Cannot specify both --resume and --fresh.")

    champ_pt = os.path.join(models_dir, "champion.pt")
    champ_bin = os.path.join(models_dir, "champion.azbin")
    has_champ = os.path.isfile(champ_pt) and os.path.isfile(champ_bin)

    if resume_flag and not has_champ:
        raise ValueError(f"--resume requested, but champion files not found in '{models_dir}'.")

    should_resume = (not fresh_flag) and has_champ
    if not should_resume:
        return False, 1, [], None

    hist_path = os.path.join(models_dir, "training_history.json")
    history: List[Dict[str, Any]] = []
    if os.path.isfile(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                history = [entry for entry in loaded if isinstance(entry, dict)]
        except (OSError, ValueError):
            history = []

    start_iter = max((int(h.get("iteration", 0)) for h in history), default=0) + 1
    last_champ_eval: Optional[Dict[str, Any]] = None
    for entry in reversed(history):
        if entry.get("promoted", False):
            be = entry.get("bot_eval")
            if isinstance(be, dict) and {"w_12", "w_ffa", "l_def"}.issubset(be.keys()):
                last_champ_eval = be
                break
    if last_champ_eval is None:
        for entry in reversed(history):
            be = entry.get("bot_eval")
            if isinstance(be, dict) and {"w_12", "w_ffa", "l_def"}.issubset(be.keys()):
                last_champ_eval = be
                break

    return True, start_iter, history, last_champ_eval


def train_az_epochs(
    model: AZNet,
    buf: RollingAZReplayBuffer,
    epochs: int,
    batch_size: int,
    lr_start: float,
    lr_end: float,
    seed: int,
    label: str,
) -> Dict[str, float]:
    n = len(buf)
    assert n > 0
    th.set_num_threads(4)
    model.train()
    optimizer = th.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4)
    steps_per_ep = max(1, (n + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    rng = np.random.default_rng(seed)
    step_idx = 0
    last_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        sum_pi = sum_v = sum_acc = 0.0
        n_batches = 0
        t_ep = time.perf_counter()

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            progress = min(1.0, float(step_idx) / float(total_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = lr_end + (lr_start - lr_end) * cosine
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            obs_t = th.from_numpy(buf.obs[idx]).float() * (1.0 / 255.0)
            sc_t = th.from_numpy(buf.scalars[idx]).float()
            px_t = th.from_numpy(buf.px[idx]).long()
            py_t = th.from_numpy(buf.py[idx]).long()
            pi_t = th.from_numpy(buf.pi[idx]).float()
            z_t = th.from_numpy(buf.z[idx]).float()

            a_obs, a_sc, a_px, a_py, a_pi, a_z = augment_batch_4x(obs_t, sc_t, px_t, py_t, pi_t, z_t)
            logits, val = model(a_obs, a_sc, a_px, a_py)

            log_probs = F.log_softmax(logits, dim=1)
            pi_loss = -(a_pi * log_probs).sum(dim=1).mean()
            v_loss = F.mse_loss(val, a_z)
            loss = pi_loss + 1.5 * v_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with th.no_grad():
                acc = float((logits.argmax(dim=1) == a_pi.argmax(dim=1)).float().mean().item())
            sum_pi += float(pi_loss.item())
            sum_v += float(v_loss.item())
            sum_acc += acc
            n_batches += 1
            step_idx += 1

        last_metrics = {
            "pi_loss": round(sum_pi / n_batches, 4),
            "v_loss": round(sum_v / n_batches, 4),
            "acc": round(sum_acc / n_batches, 4),
        }
        print(
            f"  [{label}] epoch {ep}/{epochs} ({time.perf_counter() - t_ep:.1f}s) | "
            f"pi={last_metrics['pi_loss']:.4f} | v={last_metrics['v_loss']:.4f} | acc={100*last_metrics['acc']:5.1f}%",
            flush=True,
        )

    model.eval()
    th.set_num_threads(2)
    return last_metrics


def quick_dumbbot_check(
    azbin_path: str,
    simulations: int = 64,
    nn_policy_weight: float = 0.80,
    nn_value_weight: float = 0.65,
    seed: int = 80000,
) -> Dict[str, Any]:
    """Evaluates 1v1 (default 9999 + lookahead=12) and 1v3 FFA (lookahead=12) vs DumbBots."""
    eng = bme.AlphaZeroEngine(seed)
    if azbin_path:
        eng.load_model(azbin_path)

    all_latencies_ms: List[float] = []
    cmd_map = [
        bme.Command.NONE, bme.Command.UP, bme.Command.DOWN,
        bme.Command.LEFT, bme.Command.RIGHT, bme.Command.PLACE_BOMB,
    ]

    def run_mode(num_bots: int, n_games: int, dens: int, lookahead: Optional[int], seed_off: int) -> Tuple[int, int, int]:
        wins = losses = draws = 0
        for g in range(n_games):
            game = bme.Game(15, 13)
            game.seed(seed + seed_off + g * 97)
            lvl = bme.ClassicLevel(1 + num_bots, 15, 13, dens)
            game.reset(lvl, 1, num_bots)
            game.setSuddenDeathTimer(1200)
            if lookahead is not None:
                for bpid in range(2, 2 + num_bots):
                    game.setBotEnemyBombLookahead(bpid, lookahead)
            tick = 0
            idle_cd = 0
            recent: List[Tuple[int, int]] = []
            while tick < 3600 and not game.isGameOver():
                p = game.getPlayerInfo(1)
                cmd = bme.Command.NONE
                if p.isAlive and p.cooldown <= 1:
                    if idle_cd > 0:
                        idle_cd -= 1
                    else:
                        ts = time.perf_counter()
                        sr = eng.search(
                            game, 1, simulations, 1.2, nn_policy_weight, nn_value_weight,
                            0.0, False, recent[-6:], 16,
                        )
                        all_latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                        recent.append((p.x, p.y))
                        act = int(sr["action"])
                        if act == 0:
                            idle_cd = 3
                        else:
                            idle_cd = 0
                            cmd = cmd_map[act]
                game.step(1, cmd, [])
                tick += 1
            if game.isGameOver() and game.getWinnerId() == 1:
                wins += 1
            elif not game.getPlayerInfo(1).isAlive:
                losses += 1
            else:
                draws += 1
        return wins, losses, draws

    w_def, l_def, d_def = run_mode(1, 10, 65, None, 100)
    w_12, l_12, d_12 = run_mode(1, 10, 65, 12, 2000)
    w_ffa, l_ffa, d_ffa = run_mode(3, 6, 65, 12, 4000)
    avg_ms = float(np.mean(all_latencies_ms)) if all_latencies_ms else 0.0
    return {
        "w_def": w_def, "l_def": l_def, "d_def": d_def,
        "w_12": w_12, "l_12": l_12, "d_12": d_12,
        "w_ffa": w_ffa, "l_ffa": l_ffa, "d_ffa": d_ffa,
        "avg_ms": round(avg_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative AlphaZero MCTS Self-Play Trainer.")
    parser.add_argument("--iterations", type=int, default=5, help="Neural self-play iterations to run (0 = endless until Ctrl+C).")
    parser.add_argument("--bootstrap-games", type=int, default=160)
    parser.add_argument("--games-per-iter", type=int, default=160)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-buffer", type=int, default=90000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Require resuming from existing champion (default: auto-resume if present).")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing champion and start fresh from Iter 0.")
    parser.add_argument(
        "--save-buffer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist and reload replay_buffer.npz across runs.",
    )
    args = parser.parse_args()

    os.makedirs(MODELS_AZ_DIR, exist_ok=True)
    champ_pt = os.path.join(MODELS_AZ_DIR, "champion.pt")
    champ_bin = os.path.join(MODELS_AZ_DIR, "champion.azbin")
    hist_path = os.path.join(MODELS_AZ_DIR, "training_history.json")
    buf_path = os.path.join(MODELS_AZ_DIR, "replay_buffer.npz")

    should_resume, start_iter, history, champ_eval = resolve_resume_state(
        MODELS_AZ_DIR, args.resume, args.fresh
    )

    model = AZNet()
    n_params = sum(p.numel() for p in model.parameters())
    buf = RollingAZReplayBuffer(max_size=args.max_buffer)
    rng = np.random.default_rng(args.seed)

    print(
        f"=== ALPHAZERO C++ MCTS TRAINING === params={n_params:,} | threads={args.threads} "
        f"| max_buffer={args.max_buffer:,} | mode={'RESUME' if should_resume else 'FRESH'}",
        flush=True,
    )

    last_completed_iter = max(0, start_iter - 1)
    try:
        if should_resume:
            model, _ = load_az_checkpoint(champ_pt, device="cpu")
            loaded_buf = args.save_buffer and buf.load(buf_path, rng)
            if loaded_buf:
                print(f"[RESUME] Loaded champion ({champ_pt}) and replay buffer ({len(buf):,} samples). Starting at ITER {start_iter}.", flush=True)
            else:
                print(f"[RESUME] Loaded champion ({champ_pt}). No replay_buffer.npz found; starting buffer fresh from ITER {start_iter} self-play.", flush=True)
            if champ_eval is None:
                print("[RESUME] Evaluating existing champion baseline...", flush=True)
                champ_eval = quick_dumbbot_check(
                    champ_bin, simulations=64, nn_policy_weight=0.85, nn_value_weight=0.70, seed=90000,
                )
            print(
                f"  [CHAMPION BASELINE] def9999={champ_eval['w_def']}W-{champ_eval['l_def']}L-{champ_eval['d_def']}D | "
                f"la12={champ_eval['w_12']}W-{champ_eval['l_12']}L-{champ_eval['d_12']}D | "
                f"ffa12={champ_eval['w_ffa']}W-{champ_eval['l_ffa']}L-{champ_eval['d_ffa']}D",
                flush=True,
            )
        else:
            # Iter 0: Bootstrap from Heuristic Voronoi MCTS
            t0 = time.perf_counter()
            print(f"\n[ITER 0] Generating {args.bootstrap_games} C++ bootstrap games (48 sims)...", flush=True)
            b0 = bme.generate_alphazero_games(
                model_path="",
                num_games=args.bootstrap_games,
                simulations=48,
                nn_policy_weight=0.0,
                nn_value_weight=0.0,
                num_threads=args.threads,
                seed=args.seed * 100 + 1,
            )
            dt0 = max(1e-6, time.perf_counter() - t0)
            buf.add_batch(b0, rng)
            if args.save_buffer:
                buf.save(buf_path)
            print(
                f"  Iter 0 self-play: {b0['num_games']} games ({b0['num_samples']:,} samples) in {dt0:.1f}s "
                f"({60.0 * b0['num_games'] / dt0:.1f} games/min) | P1={b0['p1_wins']} Bot={b0['bot_wins']} Draw={b0['draws']} "
                f"| avg_ticks={b0['avg_ticks']:.0f}",
                flush=True,
            )
            train_m0 = train_az_epochs(
                model, buf, epochs=8, batch_size=args.batch_size,
                lr_start=1.5e-3, lr_end=2.0e-4, seed=args.seed, label="ITER-0",
            )
            iter0_pt = os.path.join(MODELS_AZ_DIR, "iter_0.pt")
            iter0_bin = os.path.join(MODELS_AZ_DIR, "iter_0.azbin")
            meta0 = {"iteration": 0, "samples": len(buf), "train": train_m0}
            save_az_checkpoint(model, iter0_pt, iter0_bin, meta0)
            save_az_checkpoint(model, champ_pt, champ_bin, meta0)
            champ_eval = quick_dumbbot_check(
                champ_bin, simulations=64, nn_policy_weight=0.70, nn_value_weight=0.45, seed=90000,
            )
            print(
                f"  [ITER 0 CHECK] def9999={champ_eval['w_def']}W-{champ_eval['l_def']}L-{champ_eval['d_def']}D | "
                f"la12={champ_eval['w_12']}W-{champ_eval['l_12']}L-{champ_eval['d_12']}D | "
                f"ffa12={champ_eval['w_ffa']}W-{champ_eval['l_ffa']}L-{champ_eval['d_ffa']}D | "
                f"avg_ms={champ_eval['avg_ms']:.2f}ms",
                flush=True,
            )
            history = [{"iteration": 0, "promoted": True, "train": train_m0, "bot_eval": champ_eval, "buffer_size": len(buf)}]
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            start_iter = 1
            last_completed_iter = 0

        sim_sched = [56, 56, 64, 64, 64]
        wp_sched = [0.70, 0.75, 0.80, 0.85, 0.85]
        wv_sched = [0.45, 0.55, 0.65, 0.70, 0.70]

        endless = args.iterations <= 0
        end_iter = None if endless else (start_iter + args.iterations - 1)
        total_label = "INF" if endless else str(end_iter)

        it = start_iter
        while endless or (end_iter is not None and it <= end_iter):
            idx = min(it - 1, len(sim_sched) - 1)
            sims = sim_sched[idx]
            wp = wp_sched[idx]
            wv = wv_sched[idx]
            lr_start, lr_end = (5.0e-4, 5.0e-5) if it >= 6 else (8.0e-4, 1.0e-4)

            # Always generate self-play games from current strongest champion
            t_sp = time.perf_counter()
            print(
                f"\n[ITER {it}/{total_label}] Generating {args.games_per_iter} C++ AlphaZero games "
                f"(sims={sims}, wp={wp:.2f}, wv={wv:.2f})...",
                flush=True,
            )
            batch = bme.generate_alphazero_games(
                model_path=champ_bin,
                num_games=args.games_per_iter,
                simulations=sims,
                nn_policy_weight=wp,
                nn_value_weight=wv,
                num_threads=args.threads,
                seed=args.seed * 1000 + it * 97,
            )
            dt_sp = max(1e-6, time.perf_counter() - t_sp)
            buf.add_batch(batch, rng)
            if args.save_buffer:
                buf.save(buf_path)
            print(
                f"  Iter {it} self-play: {batch['num_games']} games ({batch['num_samples']:,} samples, buf={len(buf):,}) "
                f"in {dt_sp:.1f}s ({60.0 * batch['num_games'] / dt_sp:.1f} games/min) | "
                f"P1={batch['p1_wins']} Bot={batch['bot_wins']} Draw={batch['draws']} | avg_ticks={batch['avg_ticks']:.0f}",
                flush=True,
            )

            # Initialize training weights from champion so rejection safely discards weaker runs
            cand_model, _ = load_az_checkpoint(champ_pt, device="cpu")
            train_m = train_az_epochs(
                cand_model, buf, epochs=6, batch_size=args.batch_size,
                lr_start=lr_start, lr_end=lr_end, seed=args.seed + it * 31, label=f"ITER-{it}",
            )
            cand_pt = os.path.join(MODELS_AZ_DIR, f"iter_{it}.pt")
            cand_bin = os.path.join(MODELS_AZ_DIR, f"iter_{it}.azbin")
            save_az_checkpoint(cand_model, cand_pt, cand_bin, {"iteration": it, "train": train_m})

            t_ar = time.perf_counter()
            arena = bme.run_alphazero_arena(
                cand_path=cand_bin,
                champ_path=champ_bin,
                num_games=24,
                simulations=64,
                nn_policy_weight=wp,
                nn_value_weight=wv,
                num_threads=args.threads,
                seed=args.seed * 2000 + it * 13,
            )
            cw, chw, dr = int(arena["cand_wins"]), int(arena["champ_wins"]), int(arena["draws"])
            win_score = (cw + 0.5 * dr) / max(1, cw + chw + dr)

            cand_eval = quick_dumbbot_check(
                cand_bin, simulations=64, nn_policy_weight=wp, nn_value_weight=wv, seed=90000 + it * 100,
            )
            promoted = (cw > chw) or (
                cw == chw
                and (cand_eval["w_12"] + cand_eval["w_ffa"]) >= (champ_eval["w_12"] + champ_eval["w_ffa"])
                and cand_eval["l_def"] <= champ_eval["l_def"]
            )
            print(
                f"  [ARENA iter_{it} vs champion] {cw}W-{chw}L-{dr}D (score={100*win_score:.1f}%, "
                f"avg_ticks={arena['avg_ticks']:.0f}, {time.perf_counter()-t_ar:.1f}s) -> "
                f"{'PROMOTED' if promoted else 'kept previous champion'}",
                flush=True,
            )
            print(
                f"  [ITER {it} CHECK] def9999={cand_eval['w_def']}W-{cand_eval['l_def']}L-{cand_eval['d_def']}D | "
                f"la12={cand_eval['w_12']}W-{cand_eval['l_12']}L-{cand_eval['d_12']}D | "
                f"ffa12={cand_eval['w_ffa']}W-{cand_eval['l_ffa']}L-{cand_eval['d_ffa']}D | "
                f"avg_ms={cand_eval['avg_ms']:.2f}ms",
                flush=True,
            )
            if promoted:
                champ_eval = cand_eval
                save_az_checkpoint(cand_model, champ_pt, champ_bin, {"iteration": it, "train": train_m, "arena": arena, "bot_eval": cand_eval})

            history.append({
                "iteration": it,
                "promoted": promoted,
                "arena": arena,
                "win_score": round(win_score, 4),
                "train": train_m,
                "bot_eval": cand_eval,
                "buffer_size": len(buf),
            })
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            last_completed_iter = it
            it += 1

        print(f"\nAlphaZero training complete (last completed iter={last_completed_iter})! Champion: {champ_bin}", flush=True)
    except KeyboardInterrupt:
        print(
            f"\n[STOPPED BY USER] Clean exit after iteration {last_completed_iter}. "
            f"Champion preserved safely at: {champ_bin}",
            flush=True,
        )


if __name__ == "__main__":
    main()
