import os
import sys
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import bomberman_engine as bme
import rl.rl_utils as _rl_utils_mod
from rl.checkpoint_meta import (
    CheckpointMetadata,
    legacy_metadata_from_model,
    read_embedded_metadata,
    read_run_manifest,
)
from rl.rl_utils import (
    DIRS,
    apply_tactical_shield,
    choose_bfs_fallback_action,
    compute_action_mask,
    compute_bfs_features,
    format_obs,
    infer_mask_mode,
    EGO_RADIUS,
    EGO_SIZE,
    RAW_STATE_CHANNELS,
    to_ego_crop,
)

# Process-global singleton cache for frozen Self-Play PPO opponent models (saves RAM across DummyVecEnv)
_SHARED_OPPONENT_MODELS: Dict[str, Tuple[float, Any, int]] = {}


@dataclass(frozen=True)
class RewardWeights:
    """Single source of truth for BombermanEnv reward shaping and episode accounting."""

    tick_tax: float = -0.003
    wall_destroyed: float = 0.20
    powerup_collected: float = 0.80
    enemy_hit: float = 6.0
    enemy_kill: float = 12.0
    self_life_lost: float = -6.0
    win_base: float = 100.0
    win_speed_max: float = 20.0
    terminal_death: float = -72.0
    non_win_total_cost: float = 90.0
    wasted_push: float = -0.10
    shield_danger_pen: float = -0.20
    shield_move_pen: float = -0.08
    invalid_move_unshielded: float = -0.15
    stagnation_per_tick: float = -0.005


DEFAULT_REWARD_WEIGHTS = RewardWeights()

# Pure-RL reward: actual game outcomes and events only. No PBRS, no BFS-derived
# tactical bonuses/penalties, no shield penalties, no stagnation heuristics.
PURE_RL_REWARD_WEIGHTS = RewardWeights(
    tick_tax=-0.0002,
    wall_destroyed=0.01,
    powerup_collected=0.02,
    enemy_hit=0.30,
    enemy_kill=0.50,
    self_life_lost=-0.10,
    win_base=1.50,
    win_speed_max=0.50,
    terminal_death=-0.30,
    non_win_total_cost=0.60,
    wasted_push=0.0,
    shield_danger_pen=0.0,
    shield_move_pen=0.0,
    invalid_move_unshielded=0.0,
    stagnation_per_tick=0.0,
)

PURE_RL_REWARD_KEYS = (
    "tick_tax", "wall_destroyed", "powerup_collected", "enemy_hit", "enemy_kill",
    "self_life_lost", "win_base", "win_speed_max", "terminal_death", "non_win_total_cost",
)

# Pure-RL curriculum stages
PURE_RL_STAGE_MAX_TICKS = {0: 600, 1: 900, 2: 2400, 3: 3600}

# Held-out deterministic benchmark suites (fixed configs; seeds 50000 + 97*i)
PURE_RL_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "B0_DUMMY": dict(bots=1, density=15, sd_ticks=1800, max_ticks=600, opp_lives=1, opp_lookahead=12, room_size=7, dummy_bot=True),
    "B0_ROOM": dict(bots=1, density=25, sd_ticks=1800, max_ticks=900, opp_lives=1, opp_lookahead=12, room_size=7),
    "B0": dict(bots=1, density=40, sd_ticks=1200, max_ticks=1800, opp_lives=1, opp_lookahead=12),
    "B1": dict(bots=1, density=50, sd_ticks=1200, max_ticks=2400, opp_lives=3, opp_lookahead=9999),
    "B2": dict(bots=3, density=65, sd_ticks=1200, max_ticks=3600, opp_lives=3, opp_lookahead=9999),
}
PURE_RL_BENCHMARK_SEED_BASE = 50000
PURE_RL_BENCHMARK_SEED_STRIDE = 97


def pure_benchmark_seed(episode_index: int) -> int:
    return PURE_RL_BENCHMARK_SEED_BASE + PURE_RL_BENCHMARK_SEED_STRIDE * int(episode_index)


def reward_weights_to_dict(weights: RewardWeights, keys: Optional[Tuple[str, ...]] = None) -> Dict[str, float]:
    data = {k: float(getattr(weights, k)) for k in weights.__dataclass_fields__}
    if keys is not None:
        data = {k: data[k] for k in keys}
    return data


def _register_legacy_pickle_aliases() -> None:
    """Ensures checkpoints pickled before the rl/ package move still resolve bomberman_env & rl_utils."""
    sys.modules.setdefault("bomberman_env", sys.modules[__name__])
    sys.modules.setdefault("rl_utils", _rl_utils_mod)


def load_ppo_checkpoint(
    model_path: Union[str, Path],
    device: str = "cpu",
) -> Tuple[Any, int]:
    """Loads a MaskablePPO or standard PPO checkpoint onto `device` (default CPU) and returns (model, expected_channels)."""
    model, meta = load_ppo_checkpoint_with_metadata(model_path, device=device)
    return model, meta.n_channels


def load_ppo_checkpoint_with_metadata(
    model_path: Union[str, Path],
    device: str = "cpu",
) -> Tuple[Any, CheckpointMetadata]:
    """Loads a checkpoint and resolves its CheckpointMetadata.

    Checkpoints with explicit metadata declaring algorithm 'PPO' are loaded strictly with
    standard `stable_baselines3.PPO` (never MaskablePPO). Legacy checkpoints keep the
    original MaskablePPO -> PPO fallback order.
    """
    path_str = str(model_path)
    if not os.path.exists(path_str) and not os.path.exists(path_str + ".zip"):
        raise FileNotFoundError(f"Model checkpoint not found: {path_str}")
    _register_legacy_pickle_aliases()
    custom_objs = {"BombermanCNN": BombermanCNN, "EgoCNN": EgoCNN}
    declared = read_embedded_metadata(path_str) or read_run_manifest(path_str)
    model: Any = None
    if declared is not None and declared.algorithm == "PPO":
        model = PPO.load(path_str, device=device, custom_objects=custom_objs)
    else:
        maskable_err: Optional[Exception] = None
        try:
            from sb3_contrib import MaskablePPO
            model = MaskablePPO.load(path_str, device=device, custom_objects=custom_objs)
        except Exception as exc:
            maskable_err = exc
            try:
                model = PPO.load(path_str, device=device, custom_objects=custom_objs)
            except Exception as ppo_exc:
                raise RuntimeError(
                    f"Failed to load checkpoint '{path_str}' as MaskablePPO ({maskable_err}) or PPO ({ppo_exc})"
                ) from ppo_exc

    model.policy.set_training_mode(False)
    meta = declared if declared is not None else legacy_metadata_from_model(model)
    obs_shape = getattr(model.observation_space, "shape", None)
    if obs_shape and len(obs_shape) == 3 and int(obs_shape[0]) != meta.n_channels:
        raise RuntimeError(
            f"Checkpoint '{path_str}' metadata declares {meta.n_channels} channels but the "
            f"model observation space has {int(obs_shape[0])}"
        )
    # Attach metadata to the model object so shared-model consumers (GUI, duel) can
    # identify pure-RL checkpoints explicitly instead of guessing from channel counts.
    try:
        setattr(model, "bomberman_metadata", meta)
    except AttributeError:
        pass
    return model, meta


def _get_shared_opponent_model(
    model_path: Optional[str],
    expected_height: int = 13,
    expected_width: int = 15,
) -> Tuple[Optional[Any], int]:
    """Loads and caches a frozen PPO or MaskablePPO checkpoint once per process, reloading only if file mtime changes."""
    if not model_path or not os.path.exists(model_path):
        return None, 19
    cache_key = f"{model_path}:{expected_height}x{expected_width}"
    try:
        mtime = os.path.getmtime(model_path)
        cached = _SHARED_OPPONENT_MODELS.get(cache_key)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2]
        model, meta = load_ppo_checkpoint_with_metadata(model_path, device="cpu")
        expected_channels = meta.n_channels
        obs_shape = getattr(model.observation_space, "shape", (19, 13, 15))
        if obs_shape and len(obs_shape) == 3:
            if getattr(meta, "is_ego_obs", False):
                valid_shape = (int(obs_shape[1]) == EGO_SIZE and int(obs_shape[2]) == EGO_SIZE)
            else:
                valid_shape = (int(obs_shape[1]) == int(expected_height) and int(obs_shape[2]) == int(expected_width))
            if not valid_shape:
                _SHARED_OPPONENT_MODELS[cache_key] = (mtime, None, 19)
                return None, 19
        _SHARED_OPPONENT_MODELS[cache_key] = (mtime, model, expected_channels)
        return model, expected_channels
    except Exception as exc:
        warnings.warn(f"Failed to load Self-Play opponent model '{model_path}': {exc}", RuntimeWarning)
        cached = _SHARED_OPPONENT_MODELS.get(cache_key)
        if cached is not None:
            return cached[1], cached[2]
        return None, 19


class BombermanCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample_tensor = th.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample_tensor).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


class EgoCNN(BaseFeaturesExtractor):
    """Pure-RL ego-centric CNN with a direct 3x3 center skip connection for exact local precision."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_input_channels = int(observation_space.shape[0])
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample_tensor = th.zeros((1,) + tuple(observation_space.shape), dtype=th.float32)
            n_flatten = int(self.cnn(sample_tensor).shape[1])
        self._center = int(observation_space.shape[1]) // 2
        local_dim = n_input_channels * 9
        self.linear = nn.Sequential(nn.Linear(n_flatten + local_dim, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        c = self._center
        conv_feat = self.cnn(observations)
        local_feat = observations[:, :, c - 1 : c + 2, c - 1 : c + 2].reshape(observations.shape[0], -1)
        return self.linear(th.cat([conv_feat, local_feat], dim=1))


class BombermanEnv(gym.Env):
    DIRS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}

    def __init__(
        self,
        board_width=15,
        board_height=13,
        max_steps=1500,
        max_match_ticks=3600,
        frame_skip=6,
        num_bots=3,
        wall_density=65,
        tactical_shield=True,
        use_10_channels=False,
        use_bfs_channels=False,
        mask_mode="clean",
        randomize_curriculum=False,
        sudden_death_ticks=1200,
        num_ai_opponents=0,
        self_play_model_path=None,
        pure_self_play=False,
        gamma=0.995,
        curriculum_slot=None,
        worker_target_steps=0,
        reward_weights: Optional[RewardWeights] = None,
        pure_rl: bool = False,
        pure_curriculum_stage: Optional[int] = None,
        pure_benchmark: Optional[str] = None,
        ego_obs: bool = True,
        shaping_scale: float = 0.0,
    ):
        super().__init__()
        self.pure_rl = bool(pure_rl)
        self.ego_obs = bool(ego_obs) if self.pure_rl else False
        self.shaping_scale = float(shaping_scale) if self.pure_rl else 0.0
        if pure_curriculum_stage is not None and int(pure_curriculum_stage) not in PURE_RL_STAGE_MAX_TICKS:
            raise ValueError(f"pure_curriculum_stage must be one of {sorted(PURE_RL_STAGE_MAX_TICKS)}")
        if pure_benchmark is not None and pure_benchmark not in PURE_RL_BENCHMARKS:
            raise ValueError(f"pure_benchmark must be one of {sorted(PURE_RL_BENCHMARKS)}")
        if (pure_curriculum_stage is not None or pure_benchmark is not None) and not self.pure_rl:
            raise ValueError("pure_curriculum_stage / pure_benchmark require pure_rl=True")
        self.pure_curriculum_stage = None if pure_curriculum_stage is None else int(pure_curriculum_stage)
        self.pure_benchmark = pure_benchmark
        if reward_weights is None:
            reward_weights = PURE_RL_REWARD_WEIGHTS if self.pure_rl else DEFAULT_REWARD_WEIGHTS
        if self.pure_rl:
            # Pure RL: the agent's chosen action is always the executed action.
            tactical_shield = False
            use_10_channels = False
            use_bfs_channels = False
        self.width = board_width
        self.height = board_height
        self.num_bots = num_bots
        self.num_ai_opponents = num_ai_opponents
        self.self_play_model_path = self_play_model_path
        self.pure_self_play = bool(pure_self_play)
        self.wall_density = wall_density
        self.player_id = 1
        self.max_steps = max_steps
        self.max_match_ticks = int(max_match_ticks)
        self.frame_skip = frame_skip
        self.tactical_shield = tactical_shield
        self.use_10_channels = use_10_channels
        self.use_bfs_channels = use_bfs_channels
        self.mask_mode = mask_mode
        self.randomize_curriculum = randomize_curriculum
        self.sudden_death_ticks = sudden_death_ticks
        self.gamma = float(gamma)
        self.curriculum_slot = curriculum_slot
        self.worker_target_steps = int(worker_target_steps)
        self.reward_weights = reward_weights
        self._worker_steps_completed = 0

        self.game = bme.Game(self.width, self.height)
        self.action_space = spaces.Discrete(6)
        if self.pure_rl:
            self.n_channels = RAW_STATE_CHANNELS
        elif self.use_10_channels:
            self.n_channels = 10
        elif self.use_bfs_channels:
            self.n_channels = 19
        else:
            self.n_channels = 17
        obs_h = EGO_SIZE if (self.pure_rl and self.ego_obs) else self.height
        obs_w = EGO_SIZE if (self.pure_rl and self.ego_obs) else self.width
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_channels, obs_h, obs_w), dtype=np.float32
        )
        self.action_mapping = {
            0: bme.Command.NONE,
            1: bme.Command.UP,
            2: bme.Command.DOWN,
            3: bme.Command.LEFT,
            4: bme.Command.RIGHT,
            5: bme.Command.PLACE_BOMB,
        }
        self.ep_stats = {}
        self.current_step = 0
        self.idle_streak = 0
        self.visited_tiles = set()
        self._stagnation_window: deque = deque()
        self._active_ai_opponent_ids: List[int] = []
        self._opp_idle_cooldowns: Dict[int, int] = {}
        self._cached_obs = None
        self._cached_potential = 0.0
        self._cached_analysis = None
        self._episode_max_ticks = self.max_match_ticks
        self._active_num_opponents = int(self.num_bots)
        self._prev_enemy_dist: Optional[int] = None
        self._prev_in_bomb_line: bool = False

    def set_shaping_scale(self, scale: float) -> None:
        self.shaping_scale = max(0.0, float(scale))

    def _get_raw_obs(self, player_id: Optional[int] = None, ego: Optional[bool] = None) -> np.ndarray:
        pid = self.player_id if player_id is None else int(player_id)
        raw = np.asarray(self.game.getRawState(pid), dtype=np.float32)
        use_ego = self.ego_obs if ego is None else bool(ego)
        if use_ego:
            p = self.game.getPlayerInfo(pid)
            px = int(p.x) if p.isAlive else -1
            py = int(p.y) if p.isAlive else -1
            return to_ego_crop(raw, px, py)
        return raw

    def _compute_bfs_features(self, base_obs):
        pinfo = self.game.getPlayerInfo(self.player_id)
        return compute_bfs_features(base_obs, pinfo, self.width, self.height)

    def _format_obs(self, base_obs, reach_map, bomb_map):
        return format_obs(base_obs, reach_map, bomb_map, expected_channels=self.n_channels)

    def action_masks(self) -> np.ndarray:
        """Returns boolean action mask [idle, up, down, left, right, bomb] for MaskablePPO."""
        if self.pure_rl:
            # Pure RL never masks actions; exposed only for interface compatibility.
            return np.ones(6, dtype=bool)
        return compute_action_mask(self._cached_analysis, mode=self.mask_mode)

    def _get_ai_opponent_commands_for_tick(self) -> List[bme.PlayerCommand]:
        """Computes frozen Self-Play PPO + Shield commands on the exact tick each opponent's cooldown <= 1."""
        if not self._active_ai_opponent_ids:
            return []
        if self.pure_rl:
            return self._get_pure_opponent_commands_for_tick()
        opp_model, opp_channels = _get_shared_opponent_model(
            self.self_play_model_path, self.height, self.width
        )
        cmds: List[bme.PlayerCommand] = []
        for opp_id in self._active_ai_opponent_ids:
            opp_info = self.game.getPlayerInfo(opp_id)
            if not opp_info.isAlive:
                continue
            if opp_info.cooldown > 1:
                continue
            idle_cd = self._opp_idle_cooldowns.get(opp_id, 0)
            if idle_cd > 0:
                self._opp_idle_cooldowns[opp_id] = idle_cd - 1
                continue
            opp_base = np.asarray(self.game.getState(opp_id), dtype=np.float32).reshape(
                -1, self.height, self.width
            )
            opp_reach, opp_bomb, _, opp_analysis = compute_bfs_features(
                opp_base, opp_info, self.width, self.height
            )
            if opp_model is not None:
                opp_obs = format_obs(
                    opp_base, opp_reach, opp_bomb, expected_channels=opp_channels
                )
                opp_mode = infer_mask_mode(opp_channels)
                with th.no_grad():
                    opp_mask = compute_action_mask(opp_analysis, mode=opp_mode)
                    obs_t = th.as_tensor(opp_obs[None], dtype=th.float32)
                    try:
                        dist = opp_model.policy.get_distribution(obs_t, action_masks=opp_mask[None])
                        raw_act = int(dist.get_actions(deterministic=False).item())
                    except Exception:
                        try:
                            raw_act, _ = opp_model.predict(
                                opp_obs, action_masks=opp_mask, deterministic=False
                            )
                        except (TypeError, ValueError):
                            raw_act, _ = opp_model.predict(opp_obs, deterministic=False)
                exec_act, _ = apply_tactical_shield(
                    int(raw_act), opp_analysis, rng=self.np_random, mode=opp_mode
                )
            else:
                exec_act = choose_bfs_fallback_action(opp_analysis, rng=self.np_random)
            if exec_act == 0:
                self._opp_idle_cooldowns[opp_id] = max(0, self.frame_skip - 1)
            else:
                self._opp_idle_cooldowns[opp_id] = 0
                cmds.append(bme.PlayerCommand(opp_id, self.action_mapping[exec_act]))
        return cmds

    # ------------------------------------------------------------------
    # Pure-RL path: raw 16-channel observation, no BFS, no shield, no mask,
    # no PBRS. Rewards come exclusively from engine game events.
    # ------------------------------------------------------------------

    def _pure_opponent_model(self) -> Optional[Any]:
        model, channels = _get_shared_opponent_model(self.self_play_model_path, self.height, self.width)
        if model is None or int(channels) != RAW_STATE_CHANNELS:
            return None
        return model

    def _get_pure_opponent_commands_for_tick(self) -> List[bme.PlayerCommand]:
        """Frozen pure-RL snapshot opponents: plain model.predict() on their own raw observation."""
        opp_model = self._pure_opponent_model()
        if opp_model is None:
            return []
        opp_meta = getattr(opp_model, "bomberman_metadata", None)
        opp_ego = bool(getattr(opp_meta, "is_ego_obs", False))
        cmds: List[bme.PlayerCommand] = []
        for opp_id in self._active_ai_opponent_ids:
            opp_info = self.game.getPlayerInfo(opp_id)
            if not opp_info.isAlive or opp_info.cooldown > 1:
                continue
            idle_cd = self._opp_idle_cooldowns.get(opp_id, 0)
            if idle_cd > 0:
                self._opp_idle_cooldowns[opp_id] = idle_cd - 1
                continue
            raw_act, _ = opp_model.predict(self._get_raw_obs(opp_id, ego=opp_ego), deterministic=False)
            act = int(np.asarray(raw_act).item())
            if act == 0:
                self._opp_idle_cooldowns[opp_id] = max(0, self.frame_skip - 1)
            else:
                self._opp_idle_cooldowns[opp_id] = 0
                cmds.append(bme.PlayerCommand(opp_id, self.action_mapping[act]))
        return cmds

    @staticmethod
    def _new_telemetry_stats() -> Dict[str, Any]:
        return {
            "self_hits": 0,
            "suicides": 0,
            "sd_hits": 0,
            "sd_deaths": 0,
            "bombs_detonated": 0,
            "bombs_self_damaged": 0,
            "move_attempts": 0,
            "move_blocked": 0,
        }

    def _accumulate_telemetry(self, res: Any) -> None:
        self.ep_stats["self_hits"] += int(res.selfHits)
        self.ep_stats["suicides"] += int(res.selfKilled)
        self.ep_stats["sd_hits"] += int(res.suddenDeathHits)
        self.ep_stats["sd_deaths"] += int(res.suddenDeathKilled)
        self.ep_stats["bombs_detonated"] += int(res.bombsDetonated)
        self.ep_stats["bombs_self_damaged"] += int(res.bombsSelfDamaged)
        self.ep_stats["move_attempts"] += int(bool(res.moveAttemptedOffCooldown))
        self.ep_stats["move_blocked"] += int(bool(res.moveBlocked))

    def _finalize_telemetry_rates(self) -> None:
        attempts = int(self.ep_stats.get("move_attempts", 0))
        detonated = int(self.ep_stats.get("bombs_detonated", 0))
        self.ep_stats["obstacle_block_rate"] = (
            float(self.ep_stats["move_blocked"]) / float(attempts) if attempts > 0 else 0.0
        )
        # NaN (not 0) when no own bomb detonated: an escape rate is undefined without bombs.
        self.ep_stats["bomb_self_escape_rate"] = (
            float(detonated - int(self.ep_stats["bombs_self_damaged"])) / float(detonated)
            if detonated > 0 else float("nan")
        )

    def _pure_episode_config(self) -> Dict[str, Any]:
        """Samples the episode setup for the active pure-RL stage or benchmark suite."""
        rng = self.np_random
        cfg = dict(
            bots=self.num_bots, ai_opps=0, density=self.wall_density,
            sd_ticks=self.sudden_death_ticks, max_ticks=self.max_match_ticks,
            opp_lives=3, opp_lookahead=9999, room_size=None, dummy_bot=False,
        )
        if self.pure_benchmark is not None:
            cfg.update(PURE_RL_BENCHMARKS[self.pure_benchmark])
            return cfg
        stage = self.pure_curriculum_stage
        if stage is None:
            # Free-form pure env: constructor arguments; self-play seats only with a pure snapshot.
            if self.num_ai_opponents > 0 and self._pure_opponent_model() is not None:
                cfg["ai_opps"] = min(self.num_ai_opponents, self.num_bots)
            return cfg
        cfg["max_ticks"] = PURE_RL_STAGE_MAX_TICKS[stage]
        cfg["sd_ticks"] = int(rng.choice([1200, 1800, 2400]))
        if stage == 0:
            # Stage 0A: 7x7 close-quarters room vs 1-HP stationary target
            cfg.update(bots=1, density=15, opp_lives=1, room_size=7, dummy_bot=True)
        elif stage == 1:
            # Stage 1: 7x7 close-quarters room vs moving DumbBot (50% Tier-0 / 50% Tier-1)
            tier1 = bool(rng.random() < 0.5)
            cfg.update(
                bots=1, density=int(rng.integers(20, 36)), room_size=7, dummy_bot=False,
                opp_lives=2 if tier1 else 1, opp_lookahead=18 if tier1 else 12,
            )
        elif stage == 2:
            # Stage 2: full 15x13 arena (50% 1v1, 25% 1v2, 25% 1v3) vs Tier-2 DumbBots
            cfg.update(
                bots=int(rng.choice([1, 2, 3], p=[0.50, 0.25, 0.25])),
                density=int(rng.integers(35, 66)),
            )
        else:
            # Stage 3: Pure League Self-Play vs frozen pure-RL snapshots (20% Tier-2 DumbBot anchor)
            bots = int(rng.choice([1, 2, 3], p=[0.50, 0.25, 0.25]))
            anchor = bool(rng.random() < 0.20)
            has_snapshot = self._pure_opponent_model() is not None
            cfg.update(
                bots=bots, density=int(rng.integers(35, 76)),
                ai_opps=0 if (anchor or not has_snapshot) else bots,
            )
        return cfg

    def _reset_pure_room(self, room_size: int, cfg: Dict[str, Any]) -> None:
        """Builds a randomized room_size x room_size arena inside the 15x13 board."""
        rng = self.np_random
        self.game.clearBoard()
        ox = int(rng.choice(list(range(0, self.width - room_size + 1, 2))))
        oy = int(rng.choice(list(range(0, self.height - room_size + 1, 2))))
        x_max = ox + room_size - 1
        y_max = oy + room_size - 1

        for y in range(self.height):
            for x in range(self.width):
                outside = not (ox <= x <= x_max and oy <= y <= y_max)
                pillar = (x % 2 == 1) and (y % 2 == 1)
                if outside or pillar:
                    self.game.setSolidWall(x, y, True)

        dummy_bot = bool(cfg.get("dummy_bot", False))
        if dummy_bot:
            corners = [(ox, oy), (x_max, y_max), (x_max, oy), (ox, y_max)]
            idx = rng.choice(4, size=2, replace=False)
            (p1x, p1y), (p2x, p2y) = corners[int(idx[0])], corners[int(idx[1])]
        else:
            diag = [(ox, oy), (x_max, y_max)] if rng.random() < 0.5 else [(x_max, oy), (ox, y_max)]
            if rng.random() < 0.5:
                diag = diag[::-1]
            (p1x, p1y), (p2x, p2y) = diag

        density = int(cfg["density"])
        for y in range(oy, y_max + 1):
            for x in range(ox, x_max + 1):
                if (x % 2 == 1) and (y % 2 == 1):
                    continue
                if abs(x - p1x) + abs(y - p1y) <= 1 or abs(x - p2x) + abs(y - p2y) <= 1:
                    continue
                if int(rng.integers(0, 100)) < density:
                    self.game.addBreakableWall(x, y)

        self.game.addPlayer(p1x, p1y, self.player_id, False)
        self.game.addPlayer(p2x, p2y, 2, not dummy_bot)

    def _nearest_enemy_manhattan_dist(self, px: int, py: int) -> Optional[int]:
        best: Optional[int] = None
        for pid in range(2, 2 + self._active_num_opponents):
            ep = self.game.getPlayerInfo(pid)
            if ep.isAlive:
                d = abs(px - int(ep.x)) + abs(py - int(ep.y))
                if best is None or d < best:
                    best = d
        return best

    def _in_bomb_blast_line(self, px: int, py: int) -> bool:
        for b in self.game.getBombs():
            bx, by, rad = int(b.x), int(b.y), int(b.radius)
            if (bx == px and abs(by - py) <= rad) or (by == py and abs(bx - px) <= rad):
                return True
        return False

    def _reset_pure(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        cfg = self._pure_episode_config()
        bots = int(cfg["bots"])
        ai_opps = max(0, min(int(cfg["ai_opps"]), bots))
        dumb_bots = bots - ai_opps
        self._active_num_opponents = bots
        self._active_ai_opponent_ids = list(range(2, 2 + ai_opps))
        self._episode_max_ticks = int(cfg["max_ticks"])

        if cfg.get("room_size") is not None and bots == 1 and ai_opps == 0:
            self._reset_pure_room(int(cfg["room_size"]), cfg)
        else:
            self.game.reset(
                bme.ClassicLevel(1 + bots, self.width, self.height, int(cfg["density"])),
                1 + ai_opps,
                dumb_bots,
            )
        opp_lives, opp_lookahead = int(cfg["opp_lives"]), int(cfg["opp_lookahead"])
        is_dummy = bool(cfg.get("dummy_bot", False))
        for pid in range(2 + ai_opps, 2 + bots):
            if opp_lives < 3:
                self.game.setPlayerLives(pid, opp_lives)
            if (not is_dummy) and opp_lookahead < 9999:
                self.game.setBotEnemyBombLookahead(pid, opp_lookahead)
        if cfg["sd_ticks"] is not None:
            self.game.setSuddenDeathTimer(int(cfg["sd_ticks"]))

        pinfo = self.game.getPlayerInfo(self.player_id)
        if pinfo.isAlive:
            self.visited_tiles.add((int(pinfo.x), int(pinfo.y)))
            self._prev_enemy_dist = self._nearest_enemy_manhattan_dist(int(pinfo.x), int(pinfo.y))
        else:
            self._prev_enemy_dist = None
        self._prev_in_bomb_line = False
        obs = self._get_raw_obs()
        self._cached_obs = obs
        info = {
            "pure_rl": True,
            "curriculum_stage": self.pure_curriculum_stage,
            "benchmark": self.pure_benchmark,
            "num_opponents": bots,
            "num_ai_opponents": ai_opps,
        }
        return obs, info

    def _step_pure(self, action: int):
        w = self.reward_weights
        prev_blocked = int(self.ep_stats["move_blocked"])
        prev_bombs = int(self.ep_stats["bombs_placed"])
        cpp_command = self.action_mapping[int(action)]
        max_ticks = self._episode_max_ticks
        moved_any = bomb_placed_any = bomb_pushed_any = won = died = res_done = False
        ticks_executed = step_walls = step_hits = step_kills = step_powerups = step_lives_lost = 0

        # Identical frame-skip cadence to the legacy env: the command executes on tick 0 and
        # the step ends when the agent can act again (no decision is made for the agent).
        for tick_idx in range(self.frame_skip):
            if self.ep_stats["ticks"] + ticks_executed >= max_ticks:
                break
            cmd = cpp_command if tick_idx == 0 else bme.Command.NONE
            tick_extra = self._get_ai_opponent_commands_for_tick() if self._active_ai_opponent_ids else []
            res = self.game.step(self.player_id, cmd, tick_extra)
            ticks_executed += 1
            moved_any |= res.moved
            bomb_placed_any |= res.bombPlaced
            bomb_pushed_any |= res.bombPushed
            won |= res.won
            died |= res.died
            res_done |= res.isDone
            step_walls += res.wallsDestroyed
            step_hits += res.enemiesHit
            step_kills += res.enemiesKilled
            step_powerups += res.powerUpsCollected
            step_lives_lost += res.livesLost
            self._accumulate_telemetry(res)
            if res.isDone or self.ep_stats["ticks"] + ticks_executed >= max_ticks:
                break
            pinfo = self.game.getPlayerInfo(self.player_id)
            if not pinfo.isAlive:
                break
            if tick_idx == 0 and (res.bombPlaced or res.bombPushed):
                if pinfo.cooldown <= 1:
                    break
            elif moved_any:
                if pinfo.cooldown <= 1:
                    break
            elif ticks_executed >= min(self.frame_skip, 4):
                break

        st = self.ep_stats
        st["ticks"] += ticks_executed
        st["walls_destroyed"] += step_walls
        st["enemies_hit"] += step_hits
        st["kills"] += step_kills
        st["powerups"] += step_powerups
        st["lives_lost"] += step_lives_lost
        st["steps"] += 1
        if int(action) == 0:
            st["idle_actions"] += 1
        if moved_any:
            st["moves"] += 1
        if bomb_placed_any:
            st["bombs_placed"] += 1
        if bomb_pushed_any:
            st["bombs_pushed"] += 1

        rew_time = w.tick_tax * float(ticks_executed)
        rew_prog = w.wall_destroyed * float(step_walls) + w.powerup_collected * float(step_powerups)
        rew_combat = (
            w.enemy_hit * float(step_hits)
            + w.enemy_kill * float(step_kills)
            + w.self_life_lost * float(step_lives_lost)
        )
        rew_term = (w.win_base if won else 0.0) + (w.terminal_death if died else 0.0)

        engine_done = bool(won or died or res_done)
        match_timeout = bool((not engine_done) and (st["ticks"] >= max_ticks))
        terminated = bool(engine_done or match_timeout)
        truncated = bool((not terminated) and (self.current_step >= self.max_steps))

        if won:
            rew_term += w.win_speed_max * max(0.0, 1.0 - float(st["ticks"]) / float(max(1, max_ticks)))
        elif match_timeout:
            already_paid = abs(w.self_life_lost) * float(st["lives_lost"])
            rew_term += -max(0.0, w.non_win_total_cost - already_paid)

        total_reward = rew_term + rew_combat + rew_prog + rew_time
        st["rew_term"] += rew_term
        st["rew_combat"] += rew_combat
        st["rew_prog"] += rew_prog
        st["rew_time"] += rew_time

        obs = self._get_raw_obs()
        self._cached_obs = obs
        pinfo = self.game.getPlayerInfo(self.player_id)
        if pinfo.isAlive:
            px, py = int(pinfo.x), int(pinfo.y)
            self.visited_tiles.add((px, py))
            if self.shaping_scale > 0.0 and not terminated and not truncated:
                # Training-only zero-BFS auxiliary signals (annealed down to 0.0; never used in inference/eval).
                s = self.shaping_scale
                if st["move_blocked"] > prev_blocked:
                    total_reward -= 0.005 * s
                in_line = self._in_bomb_blast_line(px, py)
                if in_line:
                    total_reward -= 0.012 * s
                elif self._prev_in_bomb_line:
                    total_reward += 0.04 * s
                self._prev_in_bomb_line = in_line
                d = self._nearest_enemy_manhattan_dist(px, py)
                if d is not None and self._prev_enemy_dist is not None:
                    total_reward += 0.02 * s * float(self._prev_enemy_dist - d)
                    if st["bombs_placed"] > prev_bombs and d <= int(pinfo.bombRadius):
                        total_reward += 0.12 * s
                self._prev_enemy_dist = d

        info: Dict[str, Any] = {"ticks_executed": ticks_executed, "match_timeout": match_timeout}
        if terminated or truncated:
            st["unique_tiles"] = len(self.visited_tiles)
            st["won"] = 1.0 if won else 0.0
            st["lost"] = 1.0 if died else 0.0
            st["draw"] = 1.0 if (not won and not died) else 0.0
            st["survived"] = 0.0 if died else 1.0
            st["suicided"] = 1.0 if (died and st["suicides"] > 0) else 0.0
            self._finalize_telemetry_rates()
            info["is_success"] = bool(won)
            info["win"] = 1.0 if won else 0.0
            info["episode_metrics"] = dict(st)
        return obs, float(total_reward), terminated, truncated, info

    def step(self, action):
        if self.pure_rl:
            self.current_step += 1
            self._worker_steps_completed += 1
            return self._step_pure(int(action))
        return self._step_legacy(action)

    def _step_legacy(self, action):
        self.current_step += 1
        self._worker_steps_completed += 1
        raw_action = int(action)

        if self._cached_analysis is None:
            base_obs = np.asarray(self.game.getState(self.player_id), dtype=np.float32).reshape(
                -1, self.height, self.width
            )
            _, _, prev_potential, analysis = self._compute_bfs_features(base_obs)
        else:
            prev_potential = self._cached_potential
            analysis = self._cached_analysis

        exec_action = raw_action
        shield_intervened = False
        if self.tactical_shield:
            exec_action, shield_intervened = apply_tactical_shield(
                raw_action, analysis, rng=self.np_random, mode=self.mask_mode
            )
            if shield_intervened:
                self.ep_stats["shield_interventions"] += 1

        w = self.reward_weights
        cpp_command = self.action_mapping[exec_action]
        moved_any, bomb_placed_any, bomb_pushed_any, won, died = False, False, False, False, False
        rew_tact = 0.0
        if shield_intervened:
            rew_tact += w.shield_danger_pen if (analysis["in_danger"] or raw_action == 5) else w.shield_move_pen

        ticks_executed = 0
        step_walls = 0
        step_hits = 0
        step_kills = 0
        step_powerups = 0
        step_lives_lost = 0
        res_done = False

        for tick_idx in range(self.frame_skip):
            if self.ep_stats["ticks"] + ticks_executed >= self.max_match_ticks:
                break
            cmd = cpp_command if tick_idx == 0 else bme.Command.NONE
            tick_extra = self._get_ai_opponent_commands_for_tick() if self._active_ai_opponent_ids else []
            res = self.game.step(self.player_id, cmd, tick_extra)
            ticks_executed += 1
            moved_any |= res.moved
            bomb_placed_any |= res.bombPlaced
            bomb_pushed_any |= res.bombPushed
            won |= res.won
            died |= res.died
            res_done |= res.isDone
            step_walls += res.wallsDestroyed
            step_hits += res.enemiesHit
            step_kills += res.enemiesKilled
            step_powerups += res.powerUpsCollected
            step_lives_lost += res.livesLost
            self._accumulate_telemetry(res)
            if res.isDone:
                break
            if self.ep_stats["ticks"] + ticks_executed >= self.max_match_ticks:
                break

            pinfo = self.game.getPlayerInfo(self.player_id)
            if not pinfo.isAlive:
                break

            if tick_idx == 0 and (res.bombPlaced or res.bombPushed):
                if pinfo.cooldown <= 1:
                    break
            elif moved_any:
                if pinfo.cooldown <= 1:
                    break
            else:
                if ticks_executed >= min(self.frame_skip, 4):
                    break

        self.ep_stats["ticks"] += ticks_executed
        self.ep_stats["walls_destroyed"] += step_walls
        self.ep_stats["enemies_hit"] += step_hits
        self.ep_stats["kills"] += step_kills
        self.ep_stats["powerups"] += step_powerups
        self.ep_stats["lives_lost"] += step_lives_lost

        rew_time = w.tick_tax * float(ticks_executed)
        rew_prog = w.wall_destroyed * float(step_walls) + w.powerup_collected * float(step_powerups)
        rew_combat = (
            w.enemy_hit * float(step_hits)
            + w.enemy_kill * float(step_kills)
            + w.self_life_lost * float(step_lives_lost)
        )
        rew_term = (w.win_base if won else 0.0) + (w.terminal_death if died else 0.0)

        new_base_obs = np.asarray(self.game.getState(self.player_id), dtype=np.float32).reshape(
            -1, self.height, self.width
        )
        reach_map, bomb_map, new_potential, post_analysis = self._compute_bfs_features(new_base_obs)
        obs = self._format_obs(new_base_obs, reach_map, bomb_map)
        self._cached_obs = obs
        self._cached_potential = new_potential
        self._cached_analysis = post_analysis

        self.ep_stats["steps"] += 1
        if raw_action == 0:
            self.ep_stats["idle_actions"] += 1
        if raw_action in (1, 2, 3, 4) and not moved_any and not bomb_pushed_any:
            self.ep_stats["wall_bumps"] += 1
        if moved_any:
            self.ep_stats["moves"] += 1
            if post_analysis.get("pos"):
                self.visited_tiles.add(post_analysis["pos"])
        if bomb_placed_any:
            self.ep_stats["bombs_placed"] += 1
            if analysis["safe_escape_from_here"] and analysis["bomb_targets_here"] > 0:
                self.ep_stats["tactical_bombs"] += 1
                if bool(analysis.get("trap_bomb_here", False)):
                    self.ep_stats["traps_created"] += 1
        if bomb_pushed_any:
            self.ep_stats["bombs_pushed"] += 1
            prev_en_safe = int(analysis.get("total_enemy_safe_tiles", 0))
            post_en_safe = int(post_analysis.get("total_enemy_safe_tiles", 0))
            push_compressed = max(0, prev_en_safe - post_en_safe)
            trapped_emergency = bool(analysis["in_danger"] and int(analysis.get("escape_action", 0)) == exec_action)
            if not (
                exec_action in analysis.get("tactical_push_actions", [])
                or trapped_emergency
                or push_compressed > 0
            ):
                rew_tact += w.wasted_push
        if analysis["in_danger"] and not post_analysis["in_danger"] and not died:
            self.ep_stats["successful_dodges"] += 1

        engine_done = bool(won or died or res_done)
        match_timeout = bool((not engine_done) and (self.ep_stats["ticks"] >= self.max_match_ticks))
        terminated = bool(engine_done or match_timeout)
        truncated = bool((not terminated) and (self.current_step >= self.max_steps))

        if won:
            win_speed_bonus = w.win_speed_max * max(
                0.0, 1.0 - float(self.ep_stats["ticks"]) / float(max(1, self.max_match_ticks))
            )
            rew_term += win_speed_bonus
        elif match_timeout:
            already_paid_life_pen = abs(w.self_life_lost) * float(self.ep_stats["lives_lost"])
            timeout_pen = -max(0.0, w.non_win_total_cost - already_paid_life_pen)
            rew_term += timeout_pen

        # Exact Standard Potential-Based Reward Shaping (Ng et al., 1999):
        # F(s_t, s_{t+1}) = gamma * Phi(s_{t+1}) - Phi(s_t), applied uniformly on EVERY transition
        # with Phi(s_terminal) = 0.0 and preserved Phi(s_T) on external truncation.
        phi_next = 0.0 if terminated else float(new_potential)
        rew_pbrs = float(self.gamma * phi_next - prev_potential)

        # Tick-proportional spatial stagnation heuristic (-0.005 * ticks_executed):
        # Evaluated only when safe, open (safe_reachable_count > 4), with no local bombs and no bomb placed.
        rew_stagnation = 0.0
        if not terminated and not truncated:
            if not self.tactical_shield and raw_action in (1, 2, 3, 4) and raw_action not in analysis["valid_moves"]:
                rew_tact += w.invalid_move_unshielded

            local_bombs = int(post_analysis.get("local_active_bombs", post_analysis.get("active_bombs_count", 0)))
            safe_reach = int(post_analysis.get("safe_reachable_count", 0))
            pos = post_analysis.get("pos")
            if (
                not post_analysis["in_danger"]
                and local_bombs == 0
                and safe_reach > 4
                and not bomb_placed_any
                and pos is not None
            ):
                cur_tick = int(self.ep_stats["ticks"])
                self._stagnation_window.append((cur_tick, int(pos[0]), int(pos[1])))
                while len(self._stagnation_window) > 1 and (cur_tick - self._stagnation_window[1][0]) >= 60:
                    self._stagnation_window.popleft()
                if (cur_tick - self._stagnation_window[0][0]) >= 60:
                    xs = [p[1] for p in self._stagnation_window]
                    ys = [p[2] for p in self._stagnation_window]
                    span = (max(xs) - min(xs)) + (max(ys) - min(ys))
                    if span <= 2:
                        rew_stagnation = w.stagnation_per_tick * float(ticks_executed)
            else:
                self._stagnation_window.clear()
        else:
            self._stagnation_window.clear()

        total_reward = (
            rew_term + rew_combat + rew_prog + rew_tact + rew_pbrs + rew_time + rew_stagnation
        )

        self.ep_stats["rew_term"] += rew_term
        self.ep_stats["rew_combat"] += rew_combat
        self.ep_stats["rew_prog"] += rew_prog
        self.ep_stats["rew_tact"] += rew_tact
        self.ep_stats["rew_pbrs"] += rew_pbrs
        self.ep_stats["rew_time"] += rew_time
        self.ep_stats["rew_stagnation"] += rew_stagnation
        self.ep_stats["last_pbrs_reward"] = rew_pbrs
        self.ep_stats["last_phi_prev"] = float(prev_potential)
        self.ep_stats["last_phi_next"] = float(phi_next)

        info: Dict[str, Any] = {
            "pbrs_reward": rew_pbrs,
            "phi_prev": float(prev_potential),
            "phi_next": float(phi_next),
            "ticks_executed": ticks_executed,
            "match_timeout": match_timeout,
            "rew_stagnation": rew_stagnation,
        }
        if terminated or truncated:
            self.ep_stats["unique_tiles"] = len(self.visited_tiles)
            self.ep_stats["won"] = 1.0 if won else 0.0
            self.ep_stats["lost"] = 1.0 if died else 0.0
            self.ep_stats["draw"] = 1.0 if (not won and not died) else 0.0
            self.ep_stats["survived"] = 0.0 if died else 1.0
            self.ep_stats["suicided"] = 1.0 if (died and self.ep_stats["suicides"] > 0) else 0.0
            self._finalize_telemetry_rates()
            info["is_success"] = bool(won)
            info["win"] = 1.0 if won else 0.0
            info["episode_metrics"] = dict(self.ep_stats)
        return obs, float(total_reward), terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.game.seed(int(seed) & 0xFFFFFFFF)
        self.current_step = 0
        self.idle_streak = 0
        self.visited_tiles = set()
        self._stagnation_window.clear()
        self._opp_idle_cooldowns.clear()
        self.ep_stats = {
            "steps": 0,
            "ticks": 0,
            "moves": 0,
            "idle_actions": 0,
            "wall_bumps": 0,
            "bombs_placed": 0,
            "bombs_pushed": 0,
            "tactical_bombs": 0,
            "walls_destroyed": 0,
            "enemies_hit": 0,
            "kills": 0,
            "powerups": 0,
            "lives_lost": 0,
            "successful_dodges": 0,
            "shield_interventions": 0,
            "traps_created": 0,
            "unique_tiles": 1,
            "won": 0.0,
            "lost": 0.0,
            "draw": 0.0,
            "survived": 1.0,
            "rew_term": 0.0,
            "rew_combat": 0.0,
            "rew_prog": 0.0,
            "rew_tact": 0.0,
            "rew_pbrs": 0.0,
            "rew_time": 0.0,
            "rew_stagnation": 0.0,
            "last_pbrs_reward": 0.0,
            "last_phi_prev": 0.0,
            "last_phi_next": 0.0,
        }
        self.ep_stats.update(self._new_telemetry_stats())
        self.ep_stats["suicided"] = 0.0
        if self.pure_rl:
            return self._reset_pure()
        self._episode_max_ticks = self.max_match_ticks
        active_bots = self.num_bots
        active_ai_opps = self.num_ai_opponents
        active_density = self.wall_density
        active_sd_ticks = self.sudden_death_ticks
        starting_powerup_chance = 0.0
        starting_powerup_pool: List[str] = ["H", "R", "S", "B", "L"]
        # Opponent difficulty tier (default: Full Standard Tier 2 -> 3 HP, 9999-tick instant reaction)
        opp_lives = 3
        opp_enemy_bomb_lookahead = 9999

        if self.pure_self_play:
            # 100% Pure Self-Play Mode (zero DumbBots): 50% 1v1 duels, 25% 1v2, 25% 1v3
            slot = int(self.curriculum_slot) % 4 if self.curriculum_slot is not None else int(self.np_random.integers(0, 4))
            if slot == 0:
                active_bots, active_density, active_sd_ticks = 1, 40, 450
                starting_powerup_chance = 0.15
            elif slot == 1:
                active_bots, active_density, active_sd_ticks = 1, 55, 750
                starting_powerup_chance = 0.10
            elif slot == 2:
                active_bots, active_density, active_sd_ticks = 2, 55, 900
                starting_powerup_chance = 0.15
            else:
                active_bots, active_density, active_sd_ticks = 3, 65, 1050
                starting_powerup_chance = 0.15
            active_ai_opps = active_bots
            opp_lives, opp_enemy_bomb_lookahead = 3, 9999
        elif self.curriculum_slot is not None and self.worker_target_steps > 0:
            progress = min(1.0, float(self._worker_steps_completed) / float(max(1, self.worker_target_steps)))
            slot = int(self.curriculum_slot) % 4
            has_sp = bool(self.self_play_model_path and os.path.exists(self.self_play_model_path))
            if progress < 0.35:
                # Phase 1 (0%-35%): Smooth Opponent Progression — 50% Tier 0 (1 HP, 12t) | 25% Tier 1 (2 HP, 18t) | 25% Tier 2 anchor
                if slot == 0:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 1, 30, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 1, 12
                elif slot == 1:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 1, 40, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 1, 12
                elif slot == 2:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 1, 45, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 2, 18
                else:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 2, 55, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 3, 9999
            elif progress < 0.70:
                # Phase 2 (35%-70%): Overlapping Ladder — 25% Tier 0 (12t) | 25% Tier 1 (18t) | 25% Tier 1.5 (24t) | 25% Tier 2 (9999t)
                if slot == 0:
                    active_bots, active_density, active_sd_ticks = 1, 35, 1000
                    active_ai_opps = 1 if has_sp else 0
                    opp_lives, opp_enemy_bomb_lookahead = 1, 12
                elif slot == 1:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 1, 45, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 2, 18
                    starting_powerup_chance = 0.15
                    starting_powerup_pool = ["H", "R"]
                elif slot == 2:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 2, 50, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 2, 24
                else:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 2, 60, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 3, 9999
            else:
                # Phase 3 (70%-100%): Combat Consolidation & Full Standard — 25% Tier 1 (or Self-Play) | 25% Tier 1.5 | 50% Tier 2
                if slot == 0:
                    active_bots, active_density, active_sd_ticks = 1, 40, 1000
                    active_ai_opps = 1 if has_sp else 0
                    opp_lives, opp_enemy_bomb_lookahead = 2, 18
                elif slot == 1:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 2, 50, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 2, 24
                elif slot == 2:
                    active_bots, active_density, active_sd_ticks, active_ai_opps = 2, 60, 1200, 0
                    opp_lives, opp_enemy_bomb_lookahead = 3, 9999
                else:
                    active_bots = int(self.np_random.choice([2, 3], p=[0.40, 0.60]))
                    active_density = int(self.np_random.choice([35, 50, 65, 75], p=[0.20, 0.30, 0.35, 0.15]))
                    active_sd_ticks = int(self.np_random.choice([900, 1200, 1500]))
                    active_ai_opps = int(self.np_random.integers(0, min(2, active_bots) + 1)) if has_sp else 0
                    starting_powerup_chance = 0.15
                    opp_lives, opp_enemy_bomb_lookahead = 3, 9999
        elif self.randomize_curriculum:
            active_bots = int(self.np_random.choice([1, 2, 3], p=[0.25, 0.35, 0.40]))
            active_density = int(self.np_random.choice([35, 50, 65, 75], p=[0.20, 0.30, 0.35, 0.15]))
            if self.self_play_model_path or self.num_ai_opponents > 0:
                max_ai = min(2, active_bots)
                active_ai_opps = int(self.np_random.integers(0, max_ai + 1))

        active_ai_opps = max(0, min(active_ai_opps, active_bots))
        active_dumb_bots = max(0, active_bots - active_ai_opps)
        self._active_ai_opponent_ids = list(range(2, 2 + active_ai_opps))

        self.game.reset(
            bme.ClassicLevel(1 + active_bots, self.width, self.height, active_density),
            1 + active_ai_opps,
            active_dumb_bots,
        )

        # Apply instance-level opponent skill tier to DumbBot opponents only (never modifies Player 1)
        if opp_lives < 3 or opp_enemy_bomb_lookahead < 9999:
            for pid in range(2, 2 + active_bots):
                if pid not in self._active_ai_opponent_ids:
                    if opp_lives < 3:
                        self.game.setPlayerLives(pid, opp_lives)
                    if opp_enemy_bomb_lookahead < 9999:
                        self.game.setBotEnemyBombLookahead(pid, opp_enemy_bomb_lookahead)

        if active_sd_ticks is not None:
            self.game.setSuddenDeathTimer(int(active_sd_ticks))

        if starting_powerup_chance > 0.0 and float(self.np_random.random()) < starting_powerup_chance:
            pu_choice = str(self.np_random.choice(starting_powerup_pool))
            self.game.givePlayerPowerUp(self.player_id, pu_choice)

        base_obs = np.asarray(self.game.getState(self.player_id), dtype=np.float32).reshape(
            -1, self.height, self.width
        )
        reach_map, bomb_map, potential, analysis = self._compute_bfs_features(base_obs)
        if analysis.get("pos"):
            self.visited_tiles.add(analysis["pos"])
            if (
                not analysis["in_danger"]
                and int(analysis.get("local_active_bombs", 0)) == 0
                and int(analysis.get("safe_reachable_count", 0)) > 4
            ):
                self._stagnation_window.append((0, int(analysis["pos"][0]), int(analysis["pos"][1])))
        obs = self._format_obs(base_obs, reach_map, bomb_map)
        self._cached_obs = obs
        self._cached_potential = potential
        self._cached_analysis = analysis
        return obs, {}
