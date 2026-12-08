#!/usr/bin/env python3
"""Head-to-head AI Duel Suite (AlphaZero MCTS / Legacy PPO checkpoints).

Supports three modes:
1. Pygame GUI Spectator Mode:
   ./venv/bin/python scripts/duel.py --gui
   (or: make duel)
   Launches the full 60 FPS retro graphical window in 1v1 spectator duel mode.
   Hotkeys:
     P / Space : Pause / Resume
     N         : Step single tick forward (frame-by-frame analysis)
     H / F2    : Live BFS debug heatmap & action probabilities overlay
     R / F5    : Restart match with a fresh random seed
     Esc       : Return / Exit

2. Terminal ASCII Live Spectator Mode:
   ./venv/bin/python scripts/duel.py
   (or: ./venv/bin/python scripts/duel.py --cli --speed 0.05)
   Streams live tick-by-tick animated matches directly in your terminal.

3. Statistical Head-to-Head Tournament:
   ./venv/bin/python scripts/duel.py --tournament 20
   Simulates N full games head-to-head and prints comprehensive win/kill/push statistics.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np

# Low-RAM / WSL thread caps
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import bomberman_engine as bme
from rl.bomberman_env import load_ppo_checkpoint
from gui.config import DEFAULT_DUEL_P1_REL, resolve_default_duel_p2_path
from gui.controllers import PPOAgentController
from gui.engine_adapter import CppGameSession


DEFAULT_P1_PATH = DEFAULT_DUEL_P1_REL
DEFAULT_P2_PATH = resolve_default_duel_p2_path()


def load_model(path: str):
    """Loads either an AlphaZero marker (None -> loaded via path), MaskablePPO, or PPO checkpoint."""
    if str(path).endswith(".azbin"):
        return None
    model, _ = load_ppo_checkpoint(path, device="cpu")
    return model


def render_ascii_board(
    session: CppGameSession,
    p1_info: Dict[str, int],
    p2_info: Dict[str, int],
    tick: int,
    p1_name: str = "P1 (AI)",
    p2_name: str = "P2 (AI)",
) -> str:
    """Renders a colorized ASCII board directly from a decoupled GameSnapshot."""
    snap = session.get_snapshot(0.0)
    height = len(snap.board)
    width = len(snap.board[0]) if height > 0 else 15
    ticks_per_sec = int(getattr(bme, "TICKS_PER_SECOND", 30))

    p1_pos = (snap.players[1].grid_x, snap.players[1].grid_y) if (1 in snap.players and snap.players[1].is_alive) else None
    p2_pos = (snap.players[2].grid_x, snap.players[2].grid_y) if (2 in snap.players and snap.players[2].is_alive) else None
    flame_coords = {(f.grid_x, f.grid_y) for f in snap.flames}
    bomb_coords = {(b.grid_x, b.grid_y) for b in snap.bombs}
    pu_coords = {(pu.grid_x, pu.grid_y): pu.type_char for pu in snap.powerups}

    lines = []
    lines.append("╔" + "═" * (width * 3 + 2) + "╗")
    header_title = f" AI DUEL: \033[94m{p1_name}\033[0m VS \033[91m{p2_name}\033[0m "
    lines.append(f"║ {header_title:<{width * 3 + 18}}║")
    timer_str = f"Tick: {tick:04d} | SD: {'ACTIVE!' if snap.sd_active else f'{snap.sd_timer // ticks_per_sec}s'}"
    lines.append(f"║ {timer_str:<{width * 3}} ║")
    lines.append("╠" + "═" * (width * 3 + 2) + "╣")

    for y in range(height):
        row = "║ "
        for x in range(width):
            pos = (x, y)
            cell_val = snap.board[y][x]
            if p1_pos == pos and p2_pos == pos:
                cell = "\033[95m!X\033[0m"
            elif p1_pos == pos:
                cell = "\033[94;1mP1\033[0m"
            elif p2_pos == pos:
                cell = "\033[91;1mP2\033[0m"
            elif pos in flame_coords:
                cell = "\033[93;1m**\033[0m"
            elif pos in bomb_coords:
                cell = "\033[91m@@\033[0m"
            elif pos in pu_coords:
                cell = f"\033[92m{pu_coords[pos]} \033[0m"
            elif cell_val == 1:
                cell = "\033[90m██\033[0m"
            elif cell_val == 2:
                cell = "\033[33m▒▒\033[0m"
            else:
                cell = "  "
            row += cell + " "
        row += "║"
        lines.append(row)

    lines.append("╠" + "═" * (width * 3 + 2) + "╣")
    p1_status = "\033[92mALIVE\033[0m" if p1_info["is_alive"] else "\033[91mDEAD\033[0m"
    p2_status = "\033[92mALIVE\033[0m" if p2_info["is_alive"] else "\033[91mDEAD\033[0m"
    lines.append(f"║ \033[94mP1 ({p1_name})\033[0m: {p1_status} (pos: {p1_info['x']},{p1_info['y']} | Bombs: {p1_info['avail_bombs']})")
    lines.append(f"║ \033[91mP2 ({p2_name})\033[0m: {p2_status} (pos: {p2_info['x']},{p2_info['y']} | Bombs: {p2_info['avail_bombs']})")
    lines.append("╚" + "═" * (width * 3 + 2) + "╝")
    return "\n".join(lines)


def _make_duel_controller(player_id: int, path: str, loaded_model: Optional[object], temperature: float) -> PPOAgentController:
    if loaded_model is None and str(path).endswith(".azbin"):
        return PPOAgentController(player_id=player_id, model_path=path, temperature=temperature)
    return PPOAgentController(player_id=player_id, shared_model=loaded_model, lazy=True, temperature=temperature)


def run_cli_spectator(
    p1_path: str,
    p2_path: str,
    wall_density: int = 55,
    sudden_death_ticks: int = 450,
    speed: float = 0.05,
    temperature: float = 0.2,
) -> None:
    """Runs a single live animated duel in the terminal."""
    print("Loading models for terminal duel...")
    m1 = load_model(p1_path)
    m2 = load_model(p2_path)
    p1_name = PPOAgentController._format_model_name(Path(p1_path))
    p2_name = PPOAgentController._format_model_name(Path(p2_path))

    session = CppGameSession(wall_density=wall_density)
    session.reset(num_human=1, num_bots=1, trained_ai_bots=1)
    if sudden_death_ticks:
        session.set_sudden_death_timer(sudden_death_ticks)

    ctrl1 = _make_duel_controller(1, p1_path, m1, temperature)
    ctrl2 = _make_duel_controller(2, p2_path, m2, temperature)

    print("\033[H\033[J", end="")
    tick = 0
    max_ticks = 1800
    while tick < max_ticks and not session.is_game_over():
        cmd1 = ctrl1.get_command(session)
        cmd2 = ctrl2.get_command(session)
        session.step_tick(cmd1, extra_actions={2: cmd2})
        tick += 1

        p1_state = session.get_player_tactical_state(1)
        p2_state = session.get_player_tactical_state(2)

        output = render_ascii_board(session, p1_state, p2_state, tick, p1_name=p1_name, p2_name=p2_name)
        print("\033[H" + output, flush=True)
        time.sleep(speed)

    p1_final = session.get_player_tactical_state(1)
    p2_final = session.get_player_tactical_state(2)
    print("\n" + "=" * 45)
    if p1_final["is_alive"] and not p2_final["is_alive"]:
        print(f"MATCH RESULT: \033[94mPLAYER 1 ({p1_name}) VICTORIOUS!\033[0m")
    elif p2_final["is_alive"] and not p1_final["is_alive"]:
        print(f"MATCH RESULT: \033[91mPLAYER 2 ({p2_name}) VICTORIOUS!\033[0m")
    else:
        print("MATCH RESULT: DRAW (STALEMATE / TIMEOUT)")
    print(f"Total Ticks: {tick} ({tick / 30:.1f}s)")
    print("=" * 45)


def run_tournament(
    p1_path: str,
    p2_path: str,
    num_games: int = 20,
    wall_density: int = 55,
    sudden_death_ticks: int = 450,
    temperature: float = 0.2,
) -> None:
    """Runs a batch head-to-head tournament and aggregates win/loss statistics."""
    p1_name = PPOAgentController._format_model_name(Path(p1_path))
    p2_name = PPOAgentController._format_model_name(Path(p2_path))
    print(f"\n{'=' * 75}")
    print(f"RUNNING AI DUEL TOURNAMENT: {num_games} GAMES")
    print(f"Player 1 (Blue): {p1_path} [{p1_name}]")
    print(f"Player 2 (Red):  {p2_path} [{p2_name}]")
    print(f"Wall Density: {wall_density}% | Sudden Death Ticks: {sudden_death_ticks}")
    print(f"{'=' * 75}\n")

    m1 = load_model(p1_path)
    m2 = load_model(p2_path)

    stats = {
        "p1_wins": 0,
        "p2_wins": 0,
        "draws": 0,
        "total_ticks": 0,
    }

    t0 = time.perf_counter()
    header = f"{'Game':<6} | {'Winner':<22} | {'Ticks':>6} | {'Time (s)':>8} | {'P1 Status':>10} | {'P2 Status':>10}"
    print(header)
    print("-" * len(header))

    for g in range(1, num_games + 1):
        session = CppGameSession(wall_density=wall_density)
        session.seed(int(20000 + g * 101) & 0xFFFFFFFF)
        session.reset(num_human=1, num_bots=1, trained_ai_bots=1)
        if sudden_death_ticks:
            session.set_sudden_death_timer(sudden_death_ticks)

        ctrl1 = _make_duel_controller(1, p1_path, m1, temperature)
        ctrl2 = _make_duel_controller(2, p2_path, m2, temperature)

        tick = 0
        max_ticks = 3600
        while tick < max_ticks and not session.is_game_over():
            cmd1 = ctrl1.get_command(session)
            cmd2 = ctrl2.get_command(session)
            session.step_tick(cmd1, extra_actions={2: cmd2})
            tick += 1

        stats["total_ticks"] += tick
        p1 = session.get_player_tactical_state(1)
        p2 = session.get_player_tactical_state(2)

        if p1["is_alive"] and not p2["is_alive"]:
            stats["p1_wins"] += 1
            winner_str = f"P1 ({p1_name[:15]})"
        elif p2["is_alive"] and not p1["is_alive"]:
            stats["p2_wins"] += 1
            winner_str = f"P2 ({p2_name[:15]})"
        else:
            stats["draws"] += 1
            winner_str = "Draw / Timeout"

        p1_st = "Alive" if p1["is_alive"] else "Dead"
        p2_st = "Alive" if p2["is_alive"] else "Dead"
        print(f"#{g:<5} | {winner_str:<22} | {tick:6d} | {tick / 30:8.1f} | {p1_st:>10} | {p2_st:>10}")

    elapsed = time.perf_counter() - t0
    print("-" * len(header))
    p1_pct = (stats["p1_wins"] / num_games) * 100.0
    p2_pct = (stats["p2_wins"] / num_games) * 100.0
    draw_pct = (stats["draws"] / num_games) * 100.0
    print(f"\nFINAL TOURNAMENT SCORE ACROSS {num_games} MATCHES ({elapsed:.1f}s):")
    print(f"  * P1 ({p1_name}) Wins : {stats['p1_wins']:>3d} / {num_games} ({p1_pct:5.1f}%)")
    print(f"  * P2 ({p2_name}) Wins : {stats['p2_wins']:>3d} / {num_games} ({p2_pct:5.1f}%)")
    print(f"  * Draws / Timeouts          : {stats['draws']:>3d} / {num_games} ({draw_pct:5.1f}%)")
    print(f"  * Avg Match Length          : {stats['total_ticks'] / num_games:.1f} ticks ({(stats['total_ticks'] / num_games) / 30:.1f}s)")
    print(f"{'=' * 75}\n")


def main():
    parser = argparse.ArgumentParser(description="Head-to-head AI Duel Suite (.azbin / .zip checkpoints)")
    parser.add_argument("--gui", action="store_true", help="Launch interactive 60 FPS Pygame GUI spectator window.")
    parser.add_argument("--cli", action="store_true", help="Run live animated ASCII terminal spectator match.")
    parser.add_argument("--tournament", type=int, default=None, help="Run an automated N-game tournament and print statistics.")
    parser.add_argument("--speed", type=float, default=0.04, help="Playback speed for terminal ASCII mode (seconds per tick).")
    parser.add_argument("--temperature", type=float, default=0.2, help="Softmax sampling temperature for AI actions (default: 0.2, 0.0 = greedy argmax).")
    parser.add_argument("--walls", type=int, default=55, help="Wall density percentage (default: 55).")
    parser.add_argument("--sudden-death", type=int, default=450, help="Ticks before Sudden Death starts (default: 450 = 15s).")
    parser.add_argument("--p1", type=str, default=DEFAULT_P1_PATH, help="Checkpoint for Player 1 (.azbin or .zip).")
    parser.add_argument("--p2", type=str, default=DEFAULT_P2_PATH, help="Checkpoint for Player 2 (.azbin or .zip).")
    args = parser.parse_args()

    if args.gui:
        from gui.app import BombermanGUIApp
        app = BombermanGUIApp(
            duel_mode=True,
            p1_model_path=args.p1,
            p2_model_path=args.p2,
        )
        app.run()
    elif args.tournament is not None and args.tournament > 0:
        run_tournament(
            p1_path=args.p1,
            p2_path=args.p2,
            num_games=args.tournament,
            wall_density=args.walls,
            sudden_death_ticks=args.sudden_death,
            temperature=args.temperature,
        )
    else:
        # Default: Terminal ASCII live match
        run_cli_spectator(
            p1_path=args.p1,
            p2_path=args.p2,
            wall_density=args.walls,
            sudden_death_ticks=args.sudden_death,
            speed=args.speed,
            temperature=args.temperature,
        )


if __name__ == "__main__":
    main()

