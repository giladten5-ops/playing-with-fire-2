#!/usr/bin/env python3
"""Playing with Fire 2 — Pygame GUI Entry Point.

Supports normal interactive play (Main Menu wizard) and direct 1v1 AI Duel mode:
  ./venv/bin/python scripts/play_gui.py          # Normal interactive game
  ./venv/bin/python scripts/play_gui.py --duel   # Spectate 1v1 AI Duel
"""

import argparse
import os
import sys
from pathlib import Path

# Prevent PyTorch / OpenMP / BLAS thread-pool oversubscription on CPU/WSL2
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.app import BombermanGUIApp


def main():
    parser = argparse.ArgumentParser(description="Playing with Fire 2 — Pygame GUI")
    parser.add_argument(
        "--duel",
        action="store_true",
        help="Launch directly in 1v1 AI Duel mode (AlphaZero champion vs legacy PPO or mirror).",
    )
    parser.add_argument("--p1-model", type=str, default=None, help="Custom model path for Player 1 (Blue).")
    parser.add_argument("--p2-model", type=str, default=None, help="Custom model path for Player 2 (Red).")
    args = parser.parse_args()

    app = BombermanGUIApp(
        duel_mode=args.duel,
        p1_model_path=args.p1_model,
        p2_model_path=args.p2_model,
    )
    app.run()


if __name__ == "__main__":
    main()