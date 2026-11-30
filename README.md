# Playing With Fire 2 — C++17 Game Engine & Reinforcement Learning Arena

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Pybind11](https://img.shields.io/badge/Bindings-Pybind11-yellow?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/RL-MaskablePPO%20(SB3)-blue?style=flat-square)
![Pygame](https://img.shields.io/badge/GUI-Pygame%2060%20FPS-green?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-34%20Passing-brightgreen?style=flat-square)

A high-performance Bomberman-style tactical arena (`15x13` grid) combining a deterministic **C++17 simulation engine**, **Pybind11** Python bindings, a decoupled **60 FPS Pygame GUI**, and a **Reinforcement Learning (`MaskablePPO`)** training and evaluation pipeline.

---

## Overview

**Playing With Fire 2** separates simulation performance from high-level rendering and machine learning workflows:

- **Simulation Core (C++17):** Handles `15x13` grid physics, bomb chain reactions, sliding bomb mechanics, 5 distinct power-ups, Sudden Death spiral closure, per-`World` deterministic `std::mt19937` RNG, C++17 tactical BFS analysis (`TacticalAnalyzer`), and heuristic `DumbBot` AI at a unified `30 Hz` tick rate (`Game::TICKS_PER_SECOND = 30`).
- **Cross-Language Bridge (Pybind11):** Exposes the C++ `Game` engine and `TacticalAnalyzer` to Python as `bomberman_engine`, writing `17 x 13 x 15` spatial state tensors directly into contiguous NumPy arrays with strict capacity bounds checking.
- **Interactive GUI & Spectator Modes (Pygame):** Steps the engine at `30 Hz` while rendering at `60 FPS` with sub-tick linear interpolation (`alpha` blending), supporting local 1–2 player keyboard play, `DumbBot` matches, trained PPO opponents, all 3 arena presets, live BFS debug heatmaps, and `1v1` AI Duel mode.
- **Reinforcement Learning Stack (Gymnasium + `sb3-contrib`):** Trains a pure `17`-channel `BombermanCNN` policy under physics/suicide invalid-action masking, exact standard Potential-Based Reward Shaping (PBRS), unified `RewardWeights`, curriculum progression, and `100%` League Self-Play (`--pure-self-play`).

---

## Key Features

### C++17 Game Engine
- **Unified `30 Hz` Simulation & Isolated RNG:** Fixed-timestep simulation (`Game::TICKS_PER_SECOND = 30`) across C++, GUI, and CLI modes, with an independent `std::mt19937` generator inside each `World` (`game.seed(s)`) so vectorized RL environments never cross-contaminate RNG streams.
- **Rich Bomberman Mechanics:**
  - **Chain-Reaction Detonations:** Bombs in line-of-fire trigger cascading explosions with propagated fuse timing.
  - **Hammer & Ring Abilities:** Hammer lets players kick bombs across corridors (sliding bombs pass cleanly through existing flames and retain the original planter's visual color via `ownerId` while attributing RL hit/kill credit to the pusher via `creditOwnerId`); Ring lets players walk across stationary bombs.
  - **5 Typed Power-Ups (`PowerUpType`):** Lightning (blast radius), Speed (movement cooldown `6 -> 5 -> 4` ticks), Extra Bomb, Hammer, and Ring, with configurable drop probability (`30%` default on breakable walls).
  - **Gradual Sudden Death:** Perimeter spiral closes `4` rings (`160` tiles in `1,750` ticks on `15x13`, leaving a `7x5` center arena), dealing `1 HP` on initial contact and `1 HP` every `150` ticks (`5.0s` at `30 Hz`) while trapped.
- **Dual Targets:** Compiles cleanly under `-O3 -Wall -Wextra -std=c++17` to both `bomberman_engine*.so` and the standalone console binary `./bomberman`.

### Pygame 60 FPS GUI & AI Duel Mode
- **Strict Adapter Boundary:** Only `gui/engine_adapter.py` imports `bomberman_engine`; `BombermanGUIApp`, `BoardRenderer`, `HUDRenderer`, `MenuRenderer`, and controllers communicate exclusively through the `IGameSession` protocol (`gui/state_snapshot.py`).
- **Pre-Game Configuration Wizard:** Configure 1–2 human players, `DumbBot` count, trained PPO AI opponents, and 3 arena presets (*Classic Arena* `65%`, *Open Battleground* `35%`, *Dense Labyrinth* `80%`).
- **AI Debug Overlay (`H` / `F2`) & Duel Suite (`scripts/duel.py`):** Visualizes live `reach_map` and `bomb_map` overlays and supports head-to-head checkpoint duels in Pygame (`--gui`), colorized snapshot-driven ASCII CLI (`--cli`), or batch tournaments (`--tournament N`).

---

## System Architecture

```mermaid
flowchart LR
    subgraph CPP["C++17 Engine (include/ & src/)"]
        Game["Game / World / Board\n(30 Hz, Per-World mt19937)"]
        Systems["ExplosionSystem\nCollisionSystem\nSuddenDeathSystem"]
        Tactical["TacticalAnalyzer\n(Fuse-Aware C++17 BFS)"]
        Game <--> Systems
    end

    Bindings["Pybind11 Thin Bridge\nsrc/bindings/bindings.cpp\n(17, 13, 15) NumPy State"]

    subgraph GUI["Pygame GUI (60 FPS Render / 30 Hz Sim)"]
        Adapter["CppGameSession\n(gui/engine_adapter.py)"]
        App["BombermanGUIApp\nBoard / HUD / Menu Renderers"]
        Adapter --> App
    end

    subgraph RL["Reinforcement Learning (rl/)"]
        Env["BombermanEnv\n+ RewardWeights"]
        Utils["rl_utils.py\nAction Mask + Shield + PBRS"]
        PPO["MaskablePPO\n(BombermanCNN)"]
        Env <--> Utils
        Utils <--> PPO
    end

    Game <--> Bindings
    Tactical <--> Bindings
    Bindings <--> Adapter
    Bindings <--> Env
```

---

## AI & Reinforcement Learning

### Observation Space (`17 x 13 x 15` `float32` — Clean CNN Default)
`Game::fillState` populates `17` pure C++ spatial channels directly into a `(17, 13, 15)` tensor (legacy `19`-channel checkpoints with appended BFS `reach_map` / `bomb_map` channels remain backward-compatible via `use_bfs_channels=True` and `infer_mask_mode`):

| Channel | Constant (`rl/rl_utils.py`) | Representation |
| :--- | :--- | :--- |
| `0` | `CH_SOLID` | Indestructible pillars and dropped Sudden Death blocks |
| `1` | `CH_BREAKABLE` | Destructible barrels/crates |
| `2` | `CH_BOMBS` | Active bombs weighted by chain-propagated fuse urgency |
| `3` | `CH_DANGER` | Composite danger map: flames, blast rays, chain timers, sliding bomb paths, and imminent Sudden Death tiles |
| `4` | `CH_FLAMES` | Active explosion flames |
| `5` | `CH_POWERUPS` | Any power-up item on the board |
| `6` | `CH_SELF` | Agent position encoding `(HP, Invincibility, Cooldown)` |
| `7` | `CH_ENEMIES` | Enemy positions encoding `(HP, Invincibility)` |
| `8` | `CH_AVAIL_BOMBS` | Broadcast available bomb quota (`availBombs / 10`) |
| `9` | `CH_SPECIAL_GEAR` | Broadcast special gear (`+0.6` Hammer, `+0.4` Ring) |
| `10 – 14` | `CH_PU_LIGHTNING .. CH_PU_RING` | Per-type power-up maps: Lightning (`10`), Speed (`11`), Extra Bomb (`12`), Hammer (`13`), Ring (`14`) |
| `15` | `CH_BOMB_RADIUS` | Broadcast normalized blast radius (`bombRadius / 10`) |
| `16` | `CH_SPEED_LEVEL` | Broadcast normalized speed level (`speedLevel / 2`) |

### Action Space, Fuse-Accurate Masking & Cooldown Stepping
- **Action Space:** `Discrete(6)` — `0: NONE`, `1: UP`, `2: DOWN`, `3: LEFT`, `4: RIGHT`, `5: PLACE_BOMB`.
- **Clean Physics & Suicide Masking (`mode="clean"`):** Blocks walking into solid walls, flames, or inescapable imminent blasts and blocks guaranteed self-suicide bombs while permitting fuse-safe blast-ray transit (`safe_transit_moves`), off-axis enemy zoning bombs (`enemy_in_zoning_range`), and fuse-verified chain double-bombs.
- **Cooldown-Aware Frame Skip:** `BombermanEnv.step` runs up to `frame_skip` (`6`) ticks and returns as soon as the agent's movement cooldown reaches `<= 1` (`6`, `5`, or `4` ticks depending on Speed level).

### Unified Reward Design (`RewardWeights`)
All step rewards and episode breakdown metrics are computed from a single frozen `RewardWeights` dataclass in `rl/bomberman_env.py`:
- **Terminal Outcomes:** Win `+100.0` + up to `+20.0` speed bonus; Death `-72.0` (yielding `-90.0` total with `3 x -6.0` life-loss penalties); Match Timeout `-max(0.0, 90.0 - 6.0 * lives_lost)` (exact `-90.0` non-win parity).
- **Combat & Progression:** Enemy hit `+6.0`, Enemy kill `+12.0` (`+18.0` on lethal blow), Self life lost `-6.0`, Wall destroyed `+0.20`, Power-up stat gained `+0.80`.
- **Time & Shaping:** Tick tax `-0.003 / tick`, open-space 60-tick stagnation `-0.005 / tick`, wasted kick `-0.10`, and exact standard **PBRS** (`gamma * Phi(s') - Phi(s)` with `gamma = 0.995`, `Phi(s_terminal) = 0.0`, and `Phi(s) = -0.05 * min(d_manhattan_enemy, 24)`).

---

## Getting Started

### 1. Set Up Python Environment & Dependencies
```bash
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
```

### 2. Build the C++ Engine & Run Tests
```bash
# Compile the Pybind11 C++ extension (bomberman_engine*.so)
make -j

# Run the modular engine, RL, and GUI test suite
make test

# (Optional) Compile and run the standalone 30 Hz C++ console binary
make console
./bomberman
```

### 3. Run the GUI or AI Duel Modes
```bash
# Launch the Pygame GUI (Main Menu wizard with 3 arena presets)
make run

# Launch 1v1 AI Duel in Pygame (requires model checkpoints under models/)
make duel

# Spectate an AI Duel in terminal ASCII mode or run a statistical tournament
./venv/bin/python scripts/duel.py --cli --speed 0.04
./venv/bin/python scripts/duel.py --tournament 20
```

### 4. Train & Evaluate an RL Agent
```bash
# 150k-step pilot run (17-channel Clean CNN + MaskablePPO)
./venv/bin/python scripts/train.py --pilot --mask-actions --run-name my_pilot

# Full League Self-Play continuation run (100% AI opponents, 1v1 / 1v2 / 1v3)
./venv/bin/python scripts/train.py \
  --resume models/v14_clean_unlock_3m/best/best_model.zip \
  --pure-self-play \
  --self-play \
  --timesteps 10000000 \
  --n-envs 4 \
  --vec-env dummy \
  --mask-actions \
  --run-name v15_pure_selfplay_10m

# Evaluate a checkpoint across all 6 benchmark scenarios on CPU
./venv/bin/python scripts/evaluate_ai.py --model models/v14_clean_unlock_3m/best/best_model.zip --episodes 20
```

---

## Project Structure

```text
.
├── include/
│   ├── ai/                     # TacticalAnalyzer.h (pure C++17 BFS & fuse-timing analysis)
│   ├── core/                   # Game.h, World.h, Board.h, ConsoleInput.h, ConsoleRenderer.h
│   ├── entities/               # Entity, Player, DumbBot, Bomb, Flame, PowerUp & 5 subclasses
│   ├── factories/              # PowerUpFactory.h
│   ├── interfaces/             # IInput.h, ILevel.h, IPushable.h, IRenderer.h
│   ├── levels/                 # ClassicLevel.h
│   └── systems/                # ExplosionSystem.h, CollisionSystem.h, SuddenDeathSystem.h
├── src/                        # C++17 implementations + thin Pybind11 bridge (src/bindings/bindings.cpp)
├── rl/                         # Reinforcement Learning core package
│   ├── bomberman_env.py        # BombermanEnv, BombermanCNN, RewardWeights, load_ppo_checkpoint
│   └── rl_utils.py             # Channel constants, action masks, safety shield, Python BFS fallback
├── gui/                        # Decoupled 60 FPS Pygame UI
│   ├── app.py                  # BombermanGUIApp coordinator & wizard state machine
│   ├── engine_adapter.py       # CppGameSession & SnapshotBuilder (sole bomberman_engine importer)
│   ├── menu_renderer.py        # Retro 'Playing with Fire 2' procedural menu renderer
│   ├── board_renderer.py       # Cached board & entity renderer + AI debug heatmaps
│   ├── hud_renderer.py         # Sidebar HUD cards, 30 Hz timer & telemetry
│   ├── controllers.py          # Shared _BaseKeyboardController (P1/P2) & PPOAgentController
│   ├── text_cache.py           # Shared bounded LRUTextCache
│   ├── assets.py               # Sprite sheet loader & procedural fallback generator
│   ├── config.py               # Display dimensions, 30 Hz tick rate & LEVEL_PRESETS
│   └── state_snapshot.py       # Immutable snapshots & IGameSession protocol
├── scripts/                    # CLI & GUI entry points (play_gui.py, train.py, duel.py, evaluate_ai.py, watch.py)
├── tests/                      # Modular test suite (test_engine.py, test_rl.py, test_gui.py)
├── requirements.txt            # Python package dependencies
└── Makefile                    # Build (-Wall -Wextra), console, test, and run targets
```
