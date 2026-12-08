# Playing With Fire 2 — C++17 Tactical Engine & AlphaZero Neural MCTS Arena

A Bomberman-style tactical arena (`15x13` grid) combining a deterministic **C++17 simulation engine**, **Pybind11** Python bindings, a decoupled **60 FPS Pygame GUI**, and a **C++17 AlphaZero Neural MCTS** AI system (with a legacy **MaskablePPO / PPO** pipeline retained for baseline comparisons).

---

## Overview

**Playing With Fire 2** separates high-throughput simulation and tree search from rendering and neural network training:

- **C++17 Simulation & Search Core (`include/`, `src/`):** Runs deterministic `30 Hz` grid physics, bomb chain reactions, Hammer bomb-kicking, Ring bomb-walking, 5 power-up types, Sudden Death spiral closure, fuse-aware BFS analysis (`TacticalAnalyzer`), stack-only neural network inference (`AZNetInfer`), and multithreaded PUCT Monte Carlo Tree Search (`AlphaZeroMCTS`).
- **Pybind11 Bridge (`src/bindings/bindings.cpp`):** Compiles the engine and search core into `bomberman_engine*.so`, exposing contiguous NumPy state tensors, exact `Game::clone()` state copying, and GIL-released multithreaded self-play and arena evaluation.
- **Decoupled 60 FPS Pygame GUI (`gui/`):** Steps the C++ engine at `30 Hz` and renders at `60 FPS` with sub-tick linear interpolation (`alpha` blending), procedural retro sprites, 1–2 player local keyboard control, `DumbBot` and trained AI opponents, 3 arena presets, live BFS debug heatmaps, and `1v1` AI Duel spectator mode.
- **AI Training & Evaluation (`rl/`, `scripts/`):** Trains the `40,943`-parameter `AZNet` policy+value network in PyTorch with 4x board-symmetry augmentation, rolling `uint8` replay buffer persistence, atomic `.azbin` export, and 24-game C++ arena champion gating. Includes an optional legacy `Gymnasium` + `sb3-contrib` `MaskablePPO` pipeline (`scripts/train.py`).

A clean clone includes the pre-trained Iter 14 AlphaZero champion ([`models/alphazero/champion.azbin`](models/alphazero/champion.azbin), `160 KB`) and its full training record ([`models/alphazero/training_history.json`](models/alphazero/training_history.json)), so you can play against or benchmark the AI immediately after building.

---

## Main Features

### C++17 Game Engine
- **Fixed `30 Hz` Simulation & Isolated RNG:** Every `Game` instance owns an independent `std::mt19937` generator (`game.seed(s)`) and supports exact deep cloning (`game.clone()`) for MCTS lookahead and parallel workers.
- **Tactical Mechanics:**
  - **Chain-Reaction Detonations:** Bombs caught in another explosion detonate with propagated fuse timing.
  - **Hammer & Ring Abilities:** Hammer kicks bombs across corridors (`SLIDE_COOLDOWN_FRAMES = 3`); sliding bombs pass through active flames, keep the original planter's visual color (`ownerId`), and transfer kill/hit credit to the kicker (`creditOwnerId`). Ring lets players walk across stationary bombs.
  - **5 Typed Power-Ups:** Extra Bomb (`+`), Lightning / Blast Radius (`L`), Speed (`S`, reducing movement cooldown `6 -> 5 -> 4` ticks), Hammer (`H`), and Ring (`R`), dropping at `30%` default chance from destroyed breakable walls.
  - **Gradual Sudden Death:** Starts after `2,400` ticks (`80s` at `30 Hz`), drops `1` perimeter solid tile every `11` ticks (`160` tiles over `1,750` ticks on `15x13`, halting at a `7x5` center arena), and deals `1 HP` on contact plus `1 HP` every `150` ticks while trapped.
- **Dual Build Targets:** Compiles under `-O3 -Wall -Wextra -std=c++17` into both `bomberman_engine*.so` (Python module) and `./bomberman` (standalone POSIX console game).

### Pygame 60 FPS GUI & AI Spectator Modes
- **Strict Adapter Boundary:** `gui/engine_adapter.py` is the sole importer of `bomberman_engine` (enforced by unit test). Renderers and controllers interact only through immutable `GameSnapshot` objects and `IGameSession`.
- **4-Step Menu Wizard:** Configure 1–2 human players, `DumbBot` opponents, trained AI opponents (up to 4 total seats), and 3 arena presets:
  1. **Classic Arena** (`65%` breakable walls)
  2. **Open Battleground** (`35%` breakable walls)
  3. **Dense Labyrinth** (`80%` breakable walls)
- **Live Controls:** Pause (`P`), single-step tick while paused (`N`), toggle AI control for Player 1 (`T` / `F1`), toggle BFS reachability/bomb debug overlay (`H` / `F2`), adjust player walk-speed preset (`-` / `+`), restart match (`R` / `F5`), return to menu (`M` / `Esc`), and P1 debug cheats (`F6`–`F9`).
- **Procedural Graphics:** Tiles, animated directional characters, pulsing bombs, flames, and badges are generated procedurally in `gui/assets.py`, with optional PNG overrides placed directly at `assets/*.png`.

### AI Systems
- **Primary AI — AlphaZero Neural MCTS:** C++17 PUCT MCTS backed by the `160 KB` `.azbin` `AZNetInfer` network (`~16.5 ms/move` on CPU at `64` simulations; `80` simulations in GUI/eval), with auto-resuming and endless training modes.
- **Legacy Baseline — MaskablePPO / PPO:** Retained `Gymnasium` + `sb3-contrib` pipeline (`BombermanEnv`, `BombermanCNN`, invalid-action masking, tactical shield, `RewardWeights`) for baseline duels and evaluation.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Game Engine & Search** | C++17 (`g++ 13.3.0`), `std::thread`, `std::mt19937`, GNU Make |
| **Python–C++ Bindings** | Pybind11 (`3.1.0`), NumPy C-API arrays |
| **AlphaZero Training & Inference** | C++17 `AZNetInfer` (`.azbin` inference), PyTorch (`2.x`, CPU training & export), NumPy (`2.x`) |
| **Legacy PPO Baseline (Optional)** | Gymnasium (`1.x`), Stable-Baselines3 (`2.x`), `sb3-contrib` (`2.x`) |
| **GUI & Testing** | Pygame (`2.6.x`), Python `unittest` (`43` passing tests) |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph CPP["C++17 Core (include/ & src/)"]
        Engine["Game / World / Board\n(30 Hz, clone(), mt19937)"]
        Systems["ExplosionSystem\nCollisionSystem\nSuddenDeathSystem"]
        Tactical["TacticalAnalyzer\n(Fuse-Aware C++17 BFS)"]
        AZCpp["AlphaZeroMCTS + AZNetInfer\n(PUCT Search & .azbin Forward)"]
        Engine <--> Systems
        Engine <--> Tactical
        Engine <--> AZCpp
        Tactical --> AZCpp
    end

    Bridge["Pybind11 Extension\nsrc/bindings/bindings.cpp\n(bomberman_engine*.so)"]

    subgraph GUI["Pygame GUI (gui/ — 60 FPS Render / 30 Hz Sim)"]
        Adapter["CppGameSession & SnapshotBuilder\n(gui/engine_adapter.py)"]
        App["BombermanGUIApp\nBoard / HUD / Menu Renderers"]
        Ctrl["Keyboard & AI Controllers\n(AlphaZero / PPO / BFS)"]
        Adapter --> App
        Ctrl <--> Adapter
    end

    subgraph AI["AI Training & Evaluation (rl/ & scripts/)"]
        AZTrain["train_alphazero.py + AZNet\n(4x Symmetry, Rolling Buffer, Arena)"]
        Eval["evaluate_ai.py & duel.py\n(6-Suite Benchmark & Head-to-Head)"]
        LegacyPPO["train.py + BombermanEnv\n(Legacy MaskablePPO / PPO)"]
    end

    Engine <--> Bridge
    Tactical <--> Bridge
    AZCpp <--> Bridge
    Bridge <--> Adapter
    Bridge <--> AZTrain
    Bridge <--> Eval
    Bridge <--> LegacyPPO
```

### C++17 Engine & Pybind11 Bridge
- **`Game` / `World` / `Board`:** Fixed-timestep `15x13` board state, entity lifecycle, spawn queue, Sudden Death cursor, and isolated per-world `std::mt19937` RNG. `Game::clone()` creates a complete independent simulation copy for MCTS search.
- **`src/bindings/bindings.cpp`:** Exposes `Game`, `ClassicLevel`, `Command`, `StepResult`, `compute_bfs_features`, and `AlphaZeroEngine` (`search`, `generate_alphazero_games`, `run_alphazero_arena` with `py::gil_scoped_release`). Note: legacy `getRawState` / `fillRawState` bindings remain intact for backward compatibility.

### Pygame GUI (`gui/`)
- `gui/engine_adapter.py` caches per-tick engine state and interpolates sub-tick motion (`alpha = accumulator / TICK_DURATION`).
- `gui/controllers.py` provides `KeyboardController` (P1), `Player2KeyboardController` (P2), and `PPOAgentController` (unified AI controller handling `.azbin` AlphaZero MCTS, `.zip` PPO checkpoints, and BFS fallback).

---

## Current AI Model & Inference Pipeline

### AlphaZero Neural MCTS (Primary)
- **Action Space:** `Discrete(6)` — `0: NONE`, `1: UP`, `2: DOWN`, `3: LEFT`, `4: RIGHT`, `5: PLACE_BOMB`.
- **Observation Inputs (`AZFeatures`):**
  - `obs`: `(19, 13, 15)` `float32` grid (`17` `Game::fillState` channels covering walls, fuse-weighted bombs, composite danger, flames, power-ups, self/enemy `(HP, invincibility, cooldown)`, bomb quota, gear, and speed/radius planes + `2` `TacticalAnalyzer` channels `reachMap` and `bombMap`).
  - `scalars`: `(20,)` symmetry-invariant state scalars (lives, Voronoi territory differential, danger/escape flags, gear/bomb ratios, Sudden Death progress).
  - `(px, py)`: agent position used for an ego-centered `3x3` patch from `conv1`.
- **Network (`AZNet` ↔ `AZNetInfer`):** `40,943` parameters (`Conv2d(19->20, s1)` → `Conv2d(20->28, s2)` → `Conv2d(28->28, s1)`, concatenating `3x3` local patch + global avg/max pools + 20 scalars into `Linear(256->96)` → `pi_head(6)` + `v_head(1, tanh)`).
- **Search:** PUCT MCTS (`maxDepth = 16`, `nn_policy_weight = 0.85`, `nn_value_weight = 0.70`, `80` sims in GUI/eval) combining `AZNetInfer` outputs with legal action masking and tactical heuristics.
- **Included Champion Results (Iter 14, verified in `models/alphazero/training_history.json`):**
  - Arena promotion vs previous champion (Iter 12, `24` games @ `64` sims): **`6W-2L-16D` (`58.3%` score)**.
  - Quick DumbBot check (`64` sims): `def9999 = 2W-0L-8D` (`10` games vs default unbounded-lookahead DumbBot), `la12 = 7W-0L-3D` (`10` games vs lookahead-12 DumbBot), `ffa12 = 2W-0L-4D` (`6` 1v3 games vs lookahead-12 DumbBots), `16.52 ms` avg move time on CPU.
  - Full model details and Iter 0–14 logs are documented in [`docs/MODELS.md`](docs/MODELS.md).

### Model Discovery & Fallback Behavior
When launching a match with Trained AI seats, `gui/controllers.py` checks `DEFAULT_MODEL_PATHS` (`gui/config.py`) in order:
1. `models/alphazero/champion.azbin` *(included on clean clone — C++ AlphaZero MCTS)*
2. `models/v14_tactical_selfplay_1500k/best/best_model.zip` *(optional untracked legacy PPO)*
3. `models/v3_best/best_model.zip` *(optional untracked legacy PPO)*
4. **Pure BFS Fallback** *(used automatically without crashing if no model file is present or if a custom `--p1-model` / `--p2-model` path does not exist)*

In `1v1` Duel mode (`make duel` / `scripts/duel.py`), `P1` defaults to `models/alphazero/champion.azbin`; `P2` uses the local legacy `v14` PPO checkpoint if present, or cleanly falls back to an AlphaZero champion mirror match on a clean clone.

---

## Project Structure

```text
.
├── Makefile                        # Build (.so & console), run, duel, test, train, alphazero targets
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies with role breakdown
├── docs/
│   └── MODELS.md                   # AZNet architecture, .azbin spec, Iter 0–14 history, legacy PPO notes
├── include/
│   ├── ai/                         # AZNetInfer.h, AlphaZeroMCTS.h, TacticalAnalyzer.h
│   ├── core/                       # Board.h, ConsoleInput.h, ConsoleRenderer.h, Game.h, World.h
│   ├── entities/                   # Entity, Player, DumbBot, Bomb, Flame, PowerUp & 5 subclasses
│   ├── factories/                  # PowerUpFactory.h
│   ├── interfaces/                 # IInput.h, ILevel.h, IPushable.h, IRenderer.h
│   ├── levels/                     # ClassicLevel.h
│   └── systems/                    # CollisionSystem.h, ExplosionSystem.h, SuddenDeathSystem.h
├── src/
│   ├── ai/                         # AZNetInfer.cpp, AlphaZeroMCTS.cpp, TacticalAnalyzer.cpp
│   ├── bindings/bindings.cpp       # Pybind11 module (bomberman_engine)
│   ├── core/, entities/, factories/, levels/, systems/
│   └── main.cpp                    # Standalone POSIX console entry point
├── gui/
│   ├── app.py                      # BombermanGUIApp coordinator & 4-step menu wizard
│   ├── engine_adapter.py           # CppGameSession & SnapshotBuilder (sole bomberman_engine importer)
│   ├── state_snapshot.py           # Immutable snapshots & IGameSession protocol
│   ├── controllers.py              # Keyboard P1/P2 & unified AI controller (AlphaZero / PPO / BFS)
│   ├── board_renderer.py           # Cached tile/entity renderer + BFS debug heatmaps
│   ├── hud_renderer.py             # Sidebar HUD cards, timer & telemetry
│   ├── menu_renderer.py            # Retro pre-game menu renderer
│   ├── assets.py                   # Procedural sprite generator + optional flat PNG overrides
│   ├── config.py                   # Display constants, 30 Hz rate, presets & model defaults
│   └── text_cache.py               # Bounded LRUTextCache
├── rl/
│   ├── alphazero_net.py            # PyTorch AZNet, .azbin exporter, 4x symmetry augmentation
│   ├── bomberman_env.py            # Legacy Gymnasium BombermanEnv, BombermanCNN, RewardWeights, PPO loader
│   ├── checkpoint_meta.py          # Legacy PPO checkpoint metadata reader
│   └── rl_utils.py                 # Channel constants, action masks, tactical shield, Python BFS fallback
├── scripts/
│   ├── play_gui.py                 # Pygame GUI & 1v1 GUI Duel launcher
│   ├── train_alphazero.py          # Iterative / endless AlphaZero C++ MCTS trainer
│   ├── evaluate_ai.py              # 6-scenario deterministic AI benchmark suite (.azbin / .zip / BFS)
│   ├── duel.py                     # 1v1 AI Duel in GUI, terminal ASCII, or N-game tournament
│   └── train.py                    # Legacy MaskablePPO / PPO training pipeline
├── tests/
│   ├── test_alphazero.py           # Clone parity, AZNet parity, MCTS checks, 4x aug, resume
│   ├── test_engine.py              # Engine physics, RNG isolation, Sudden Death, speed/cheats
│   ├── test_gui.py                 # Import boundary, English-only comments, menu, HUD, duel defaults
│   └── test_rl.py                  # BFS C++/Python parity, masks, PBRS telescoping, rewards
└── models/
    └── alphazero/
        ├── champion.azbin          # Tracked (160 KB) — deployed Iter 14 AlphaZero weights
        └── training_history.json   # Tracked (7.5 KB) — Iter 0–14 metrics & arena log
                                    # (other checkpoints, buffers & legacy .zip models are gitignored)
```

---

## Prerequisites & Dependencies

- **Operating System:** Linux or Windows via **WSL2** (verified on Ubuntu 24.04 / WSL2). Native Windows is not directly supported because `Makefile` uses Unix shell tools and `src/core/ConsoleInput.cpp` uses POSIX `<termios.h>`.
- **System Packages (Debian / Ubuntu):**
  ```bash
  sudo apt update
  sudo apt install -y build-essential python3 python3-dev python3-venv
  ```
- **Compiler & Python:** `g++` supporting C++17 (verified: `13.3.0`) and Python `3.12+` (verified: `3.12.3`).
- **Dependency Breakdown (`requirements.txt`):**
  - **Core Game, GUI & AlphaZero Inference:** `numpy>=2.0.0`, `pygame>=2.5.0`, `pybind11>=2.12.0` *(C++ `AZNetInfer` evaluates the tracked `.azbin` champion directly in C++ without needing PyTorch at runtime).*
  - **AlphaZero Training (`scripts/train_alphazero.py`):** adds `torch>=2.2.0` *(CPU-only recommended — all training and inference in this repository run on CPU).*
  - **Legacy PPO Training & `.zip` Evaluation (`scripts/train.py`, optional):** adds `gymnasium>=1.0.0`, `stable-baselines3>=2.4.0`, `sb3-contrib>=2.4.0` *(also imported by `tests/test_rl.py` and `scripts/evaluate_ai.py`).*

---

## Installation & Build

### 1. Set Up Python Virtual Environment
Installing the CPU-only PyTorch wheel before `requirements.txt` avoids downloading ~5 GB of unused CUDA packages on Linux:

```bash
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install -r requirements.txt
```

### 2. Compile the C++17 Engine Extension
```bash
# Build bomberman_engine*.so in parallel
make -j

# (Optional) Build the standalone POSIX terminal game binary (./bomberman)
make console
```

Maintenance commands:
```bash
make clean      # Remove build/, .o/.d, .so, ./bomberman, and __pycache__
make rebuild    # Clean and recompile from scratch
make help       # Show all Makefile targets
```

---

## How to Run the Game (Using Included AlphaZero Champion)

### Pygame 60 FPS GUI
```bash
make run
# Equivalent: ./venv/bin/python scripts/play_gui.py
```
Select **1 or 2 Human Players**, **Dumb Bots**, **Trained AI** (automatically loads `models/alphazero/champion.azbin`), and an **Arena Preset**.

### 1v1 AI Duel Mode
```bash
# Pygame 60 FPS Duel window (AlphaZero vs legacy PPO if present locally, else AlphaZero mirror)
make duel

# Custom checkpoints in GUI Duel
./venv/bin/python scripts/play_gui.py --duel \
  --p1-model models/alphazero/champion.azbin \
  --p2-model models/alphazero/champion.azbin

# Terminal ASCII live duel
./venv/bin/python scripts/duel.py --cli --speed 0.04 \
  --p1 models/alphazero/champion.azbin \
  --p2 models/alphazero/champion.azbin

# Batch statistical tournament
./venv/bin/python scripts/duel.py --tournament 20 \
  --p1 models/alphazero/champion.azbin \
  --p2 models/alphazero/champion.azbin
```

### Standalone C++ Terminal Binary
```bash
make console
./bomberman
```

---

## How to Train & Evaluate AI Models

### Train a New or Continued AlphaZero Model
`scripts/train_alphazero.py` builds on `models/alphazero/champion.{pt,azbin}` when present (generated from `--fresh` or locally continued runs). On a clean clone without `champion.pt`, running `make alphazero` bootstraps a fresh network from Iter 0 heuristic MCTS self-play:

```bash
# Run 5 iterations (auto-resumes if champion.pt + champion.azbin exist, else starts from Iter 0)
make alphazero

# Run continuous iterations until Ctrl+C (preserves the last promoted champion safely)
make alphazero-forever

# Force a clean start from Iter 0 (replaces local champion weights in models/alphazero/)
make alphazero-fresh

# Direct script invocation with custom parameters
./venv/bin/python scripts/train_alphazero.py \
  --iterations 5 \
  --games-per-iter 160 \
  --threads 8 \
  --max-buffer 90000 \
  --batch-size 256
```

### Evaluate Across the 6-Scenario Benchmark Suite
```bash
# Evaluate the included AlphaZero champion (80 MCTS simulations/move)
./venv/bin/python scripts/evaluate_ai.py \
  --model models/alphazero/champion.azbin \
  --episodes 20 \
  --simulations 80

# Evaluate the pure BFS heuristic baseline (no checkpoint required)
./venv/bin/python scripts/evaluate_ai.py --baseline-bfs --episodes 20
```

### Optional: Run the Legacy PPO Pipeline
```bash
# 150k-step MaskablePPO pilot run (17-channel BombermanCNN + DummyVecEnv)
./venv/bin/python scripts/train.py --pilot --mask-actions --run-name ppo_pilot
```

---

## Checkpoint & Model Management

- **Tracked in Git:** Only [`models/alphazero/champion.azbin`](models/alphazero/champion.azbin) (`160 KB`) and [`models/alphazero/training_history.json`](models/alphazero/training_history.json) (`7.5 KB`) are tracked.
- **Gitignored (local training state & legacy baselines):** `models/alphazero/champion.pt`, per-iteration snapshots (`iter_*.{pt,azbin}`), `models/alphazero/replay_buffer.npz`, and any legacy SB3 `.zip` checkpoints (`models/v14_tactical_selfplay_1500k/`, `models/v3_best/`).
- **Note on Resuming:** If you run `make alphazero` on a fresh clone (where `champion.pt` is not tracked), `train_alphazero.py` starts a new training run from Iter 0 because optimizer-ready PyTorch training continues from `.pt` checkpoints. Running `make alphazero` again later on that machine resumes from your local `champion.pt` and `replay_buffer.npz`.

---

## Tests & Validation

```bash
# Compile (if needed) and run all 43 unit tests
make test
```

On headless Linux/CI environments without a graphical display:
```bash
SDL_VIDEODRIVER=dummy make test
```

Test modules:
- `tests/test_engine.py`: `30 Hz` invariants, isolated `World` RNG, Hammer push credit, `1,750`-tick / `160`-tile Sudden Death closure, speed cooldowns, and cheats.
- `tests/test_alphazero.py`: Bit-for-bit `Game::clone()` rollout parity, exact `AZNet` vs `AZNetInfer` numerical parity, 4x symmetry augmentation invariance, MCTS zero-suicide/trapping checks, GUI integration, and replay buffer persistence.
- `tests/test_rl.py`: C++ vs Python `compute_bfs_features` parity, action masks, discounted PBRS telescoping invariants, `RewardWeights` accounting, and self-play slots.
- `tests/test_gui.py`: Strict `bomberman_engine` import boundary (`gui/engine_adapter.py` only), English-only comments in `gui/*.py`, menu flow, keyboard bindings, duel defaults/fallbacks, and ASCII duel rendering.

---

## Known Limitations

- **Linux / WSL2 Required for Default Build:** `Makefile` and `src/core/ConsoleInput.cpp` rely on Unix shell commands and POSIX terminal APIs (`termios.h`); native Windows builds are not supported without WSL2.
- **CPU-Bound Self-Play & Search:** `AlphaZeroMCTS` self-play and PyTorch training run on CPU (`~16–22` minutes per `160`-game iteration on 8 CPU threads).
- **Clean-Clone `.pt` Absence:** To keep Git lightweight, `champion.pt` (`165 KB`, PyTorch training weights) and `replay_buffer.npz` (`9.7 MB`) are gitignored; a fresh clone includes `champion.azbin` for immediate C++ inference and starts fresh if training is invoked.
- **Draws vs. Default `DumbBot`:** Default `DumbBot` (`lookahead=9999`) has unbounded bomb-evasion lookahead, leading to frequent survival draws in 1v1 until Sudden Death compresses the arena.

---

## Future Development Directions

- Cross-platform CMake build configuration alongside `Makefile`.
- Batched leaf neural network evaluation for higher-simulation MCTS throughput.
- Configurable in-GUI checkpoint selector for comparing `.azbin` and `.zip` models interactively.
