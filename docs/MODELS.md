# Model Cards & Training History

This document summarizes the verified neural network models, binary checkpoint format, and training history for **Playing With Fire 2**.

---

## 1. Primary AI: AlphaZero Neural MCTS (`AZNet` / `AZNetInfer`)

### Architecture Summary
- **PyTorch definition:** `rl/alphazero_net.py` (`AZNet`)
- **C++17 inference mirror:** `include/ai/AZNetInfer.h` & `src/ai/AZNetInfer.cpp` (`AZNetInfer`, stack-only zero-heap forward pass, verified against PyTorch by `test_aznet_cpp_pytorch_exact_parity`)
- **Parameter count:** `40,943` float32 weights (`160 KB` `.azbin` file)
- **Inputs:**
  - `obs`: `(19, 13, 15)` float32 tensor (`17` C++ `Game::fillState` spatial channels + `2` `TacticalAnalyzer` BFS maps `reachMap` / `bombMap`)
  - `scalars`: `(20,)` symmetry-invariant float32 vector (HP, opponent state, Voronoi territory differential, danger/escape indicators, gear/bomb ratios, Sudden Death progress)
  - `(px, py)`: agent tile coordinates used to slice a `3x3` ego-centered patch from `conv1`
- **Trunk & Heads:**
  - `conv1`: `Conv2d(19 -> 20, 3x3, stride=1, padding=1)` + ReLU
  - `conv2`: `Conv2d(20 -> 28, 3x3, stride=2, padding=1)` + ReLU
  - `conv3`: `Conv2d(28 -> 28, 3x3, stride=1, padding=1)` + ReLU
  - Feature vector (`256` dims): `3x3` patch from `h1` (`180`) + `GlobalAvgPool(h3)` (`28`) + `GlobalMaxPool(h3)` (`28`) + `scalars` (`20`)
  - `fc1`: `Linear(256 -> 96)` + ReLU
  - `pi_head`: `Linear(96 -> 6)` (action logits for `NONE`, `UP`, `DOWN`, `LEFT`, `RIGHT`, `PLACE_BOMB`)
  - `v_head`: `Linear(96 -> 1)` + `tanh` (state value in `[-1, 1]`)

### Binary Format (`.azbin` — `AZB1` v1)
1. `4` bytes magic: `b"AZB1"`
2. `1` uint32 little-endian version (`1`)
3. `9` int32 little-endian metadata dimensions: `(19, 13, 15, 20, 28, 28, 20, 96, 6)`
4. `12` contiguous little-endian `float32` C-order weight/bias arrays (`conv1.{weight,bias}`, `conv2.{weight,bias}`, `conv3.{weight,bias}`, `fc1.{weight,bias}`, `pi_head.{weight,bias}`, `v_head.{weight,bias}`)

---

## 2. Verified Training Progression (`models/alphazero/training_history.json`)

The tracked champion (`models/alphazero/champion.azbin`, `160 KB`) was promoted at **Iteration 14** by `scripts/train_alphazero.py`.

### Column & Evaluation Context
- **Self-Play Generation:** `160` C++ games per iteration across a mixed 55/25/20 curriculum (1v1/1v3 tactical league, early Sudden Death asymmetric self-play, and full-strength 3-HP defense), stored in a `90,000`-sample uint8 rolling replay buffer and trained for `6` PyTorch epochs (`8` at Iter 0) with 4x board-symmetry augmentation (`augment_batch_4x`).
- **Arena (`W-L-D` / Score):** `24`-game C++ head-to-head match (`64` MCTS simulations/move) comparing the new iteration candidate against the reigning champion (`score = (wins + 0.5 * draws) / 24`).
- **Quick DumbBot Checks (`64` MCTS simulations/move):**
  - `def9999`: `10` x 1v1 games vs default `DumbBot` (unbounded enemy-bomb lookahead `9999`, `65%` walls)
  - `la12`: `10` x 1v1 games vs `DumbBot` with `lookahead=12` (`65%` walls)
  - `ffa12`: `6` x 1v3 free-for-all games vs `DumbBot` with `lookahead=12` (`65%` walls)
  - `Avg ms`: average CPU decision latency per move during the quick check

| Iter | Promoted | Arena vs Champion (`W-L-D`) | Arena Score | Policy Loss | Value Loss | Top-1 Acc | `def9999` (`W-L-D`) | `la12` (`W-L-D`) | `ffa12` (`W-L-D`) | Avg ms/move | Buffer Size |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| 0 | Yes | *(Bootstrap)* | — | 0.6196 | 0.0222 | 0.8098 | 0-0-10 | 3-0-7 | 0-0-6 | 16.96 | 86,011 |
| 1 | No | 2-6-16 | 41.7% | 0.6435 | 0.0267 | 0.8212 | 2-0-8 | 7-0-3 | 1-0-5 | 17.22 | 90,000 |
| 2 | No | 3-6-15 | 43.8% | 0.6435 | 0.0266 | 0.8243 | 1-2-7 | 3-0-7 | 1-0-5 | 15.83 | 90,000 |
| 3 | Yes | 3-2-19 | 52.1% | 0.6563 | 0.0326 | 0.8167 | 0-1-9 | 7-0-3 | 4-0-2 | 16.47 | 90,000 |
| 4 | Yes | 4-1-19 | 56.2% | 0.6628 | 0.0268 | 0.8029 | 3-0-7 | 5-0-5 | 0-0-6 | 16.29 | 90,000 |
| 5 | Yes | 5-4-15 | 52.1% | 0.6715 | 0.0224 | 0.7935 | 0-0-10 | 5-0-5 | 0-0-6 | 16.18 | 90,000 |
| 6 | No | 0-3-21 | 43.8% | 0.6803 | 0.0203 | 0.7887 | 2-0-8 | 8-1-1 | 2-0-4 | 15.21 | 89,298 |
| 7 | Yes | 5-3-16 | 54.2% | 0.6770 | 0.0276 | 0.7887 | 0-0-10 | 6-0-4 | 3-0-3 | 15.27 | 90,000 |
| 8 | No | 3-4-17 | 47.9% | 0.6591 | 0.0312 | 0.7961 | 1-0-9 | 7-0-3 | 3-0-3 | 15.81 | 90,000 |
| 9 | No | 2-2-20 | 50.0% | 0.6695 | 0.0276 | 0.7902 | 1-1-8 | 6-0-4 | 0-0-6 | 18.31 | 90,000 |
| 10 | No | 4-5-15 | 47.9% | 0.6569 | 0.0295 | 0.7916 | 4-1-5 | 5-0-5 | 0-0-6 | 16.90 | 90,000 |
| 11 | Yes | 3-1-20 | 54.2% | 0.6578 | 0.0348 | 0.7938 | 1-0-9 | 6-0-4 | 0-0-6 | 16.61 | 90,000 |
| 12 | Yes | 5-3-16 | 54.2% | 0.6742 | 0.0257 | 0.7806 | 3-0-7 | 5-0-5 | 0-0-6 | 16.98 | 90,000 |
| 13 | No | 2-7-15 | 39.6% | 0.6689 | 0.0328 | 0.7839 | 3-0-7 | 5-0-5 | 0-0-6 | 16.50 | 90,000 |
| **14** | **Yes** | **6-2-16** | **58.3%** | **0.6602** | **0.0281** | **0.7876** | **2-0-8** | **7-0-3** | **2-0-4** | **16.52** | **90,000** |

---

## 3. Legacy PPO Baseline (Untracked Checkpoints)

- **Pipeline:** `rl/bomberman_env.py` (`BombermanEnv`, `BombermanCNN`, `RewardWeights`), `rl/rl_utils.py` (`compute_action_mask`, `apply_tactical_shield`), `rl/checkpoint_meta.py`, and `scripts/train.py`.
- **Policy:** `sb3_contrib.MaskablePPO` / `stable_baselines3.PPO` with `17 x 13 x 15` spatial CNN (plus backward-compatible `19`-channel legacy BFS mode), `pi=[128, 64]`, `vf=[128, 64]`, and exact discounted PBRS (`gamma = 0.995`).
- **Git Status:** Legacy `.zip` checkpoints (`~7.5 MB` each) are intentionally **gitignored** to keep the repository lightweight.
  - When legacy checkpoints exist locally (e.g., `models/v14_tactical_selfplay_1500k/best/best_model.zip`), `make duel` and `scripts/duel.py` default to pitting AlphaZero (`P1`) against Legacy PPO (`P2`).
  - On a clean clone without `.zip` checkpoints, `make duel` automatically falls back to an AlphaZero champion mirror match (`champion.azbin` vs `champion.azbin`).
