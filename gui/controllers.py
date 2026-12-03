import threading
import warnings
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple
import numpy as np
import pygame

from gui.config import BOARD_HEIGHT_TILES, BOARD_WIDTH_TILES, DEFAULT_MODEL_PATHS
from gui.state_snapshot import AIDebugSnapshot, IGameSession, PlayerAction
from rl.rl_utils import (
    DIRS,
    apply_tactical_shield,
    choose_bfs_fallback_action,
    compute_action_mask,
    compute_bfs_features,
    format_obs,
    infer_mask_mode,
    to_ego_crop,
)


class IPlayerController(Protocol):
    """Interface for any player input source (Human Keyboard, PPO Agent, Heuristic Bot)."""

    def get_action(self, session: Optional[IGameSession] = None) -> PlayerAction:
        ...

    def get_command(self, session: Optional[IGameSession] = None) -> PlayerAction:
        ...

    def get_debug_snapshot(self) -> Optional[AIDebugSnapshot]:
        ...


class _BaseKeyboardController:
    """
    Shared event-driven + key-state-polled keyboard input controller.
    Matches keycodes, physical scancodes, and optional layout-independent characters
    with latched bomb placement so neither brief taps nor held keys are dropped.
    """

    _DIR_BINDINGS: Tuple[Tuple[PlayerAction, Tuple[int, ...], int, str], ...] = ()
    _BOMB_KEYS: Tuple[int, ...] = ()
    _BOMB_SCANCODES: Tuple[int, ...] = ()
    _BOMB_CHARS: str = ""

    def __init__(self) -> None:
        self._held_dirs: List[PlayerAction] = []
        self._held_bomb: bool = False
        self._bomb_latched: bool = False

    def reset_state(self) -> None:
        self._held_dirs.clear()
        self._held_bomb = False
        self._bomb_latched = False

    @classmethod
    def _match_action(cls, event: pygame.event.Event) -> Optional[PlayerAction]:
        ev_key = getattr(event, "key", None)
        ev_scan = getattr(event, "scancode", None)
        ev_uni = getattr(event, "unicode", "") or ""

        if (
            ev_key in cls._BOMB_KEYS
            or (ev_scan is not None and ev_scan in cls._BOMB_SCANCODES)
            or (cls._BOMB_CHARS and ev_uni and ev_uni in cls._BOMB_CHARS)
        ):
            return PlayerAction.PLACE_BOMB

        for act, key_codes, scan_code, chars in cls._DIR_BINDINGS:
            if (
                ev_key in key_codes
                or (ev_scan is not None and scan_code != 0 and ev_scan == scan_code)
                or (chars and ev_uni and ev_uni in chars)
            ):
                return act
        return None

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type not in (pygame.KEYDOWN, pygame.KEYUP):
            return
        act = self._match_action(event)
        if act is None:
            return
        if event.type == pygame.KEYDOWN:
            if act == PlayerAction.PLACE_BOMB:
                self._held_bomb = True
                self._bomb_latched = True
            else:
                if act in self._held_dirs:
                    self._held_dirs.remove(act)
                self._held_dirs.append(act)
        elif event.type == pygame.KEYUP:
            if act == PlayerAction.PLACE_BOMB:
                self._held_bomb = False
            elif act in self._held_dirs:
                self._held_dirs.remove(act)

    @staticmethod
    def _is_any_key_pressed(keys: object, key_codes: Tuple[int, ...]) -> bool:
        for k in key_codes:
            try:
                if keys[k]:  # type: ignore[index]
                    return True
            except (IndexError, KeyError, TypeError):
                continue
        return False

    def get_action(self, session: Optional[IGameSession] = None) -> PlayerAction:
        keys = pygame.key.get_pressed()

        if (
            self._bomb_latched
            or self._held_bomb
            or self._is_any_key_pressed(keys, self._BOMB_KEYS)
        ):
            self._bomb_latched = False
            return PlayerAction.PLACE_BOMB

        if self._held_dirs:
            return self._held_dirs[-1]

        for act, key_codes, _, _ in self._DIR_BINDINGS:
            if self._is_any_key_pressed(keys, key_codes):
                return act

        return PlayerAction.NONE

    def get_command(self, session: Optional[IGameSession] = None) -> PlayerAction:
        return self.get_action(session)

    def get_debug_snapshot(self) -> Optional[AIDebugSnapshot]:
        return None


class KeyboardController(_BaseKeyboardController):
    """Player 1 keyboard controller (Arrow keys to move, Space to place bomb)."""

    _DIR_BINDINGS = (
        (PlayerAction.UP, (pygame.K_UP,), getattr(pygame, "KSCAN_UP", 82), ""),
        (PlayerAction.DOWN, (pygame.K_DOWN,), getattr(pygame, "KSCAN_DOWN", 81), ""),
        (PlayerAction.LEFT, (pygame.K_LEFT,), getattr(pygame, "KSCAN_LEFT", 80), ""),
        (PlayerAction.RIGHT, (pygame.K_RIGHT,), getattr(pygame, "KSCAN_RIGHT", 79), ""),
    )
    _BOMB_KEYS = (pygame.K_SPACE,)
    _BOMB_SCANCODES = (getattr(pygame, "KSCAN_SPACE", 44),)


class Player2KeyboardController(_BaseKeyboardController):
    """
    Player 2 keyboard controller (WASD to move, E or Left Shift to place bomb).
    Includes physical scancodes and layout-independent unicode fallbacks.
    """

    # Physical scancodes: W=26, S=22, A=4, D=7, E=8, LSHIFT=225
    _DIR_BINDINGS = (
        (
            PlayerAction.UP,
            (pygame.K_w, ord("W"), ord("'")),
            getattr(pygame, "KSCAN_W", 26),
            "wW'",
        ),
        (
            PlayerAction.DOWN,
            (pygame.K_s, ord("S"), ord("\u05d3")),
            getattr(pygame, "KSCAN_S", 22),
            "sS\u05d3",
        ),
        (
            PlayerAction.LEFT,
            (pygame.K_a, ord("A"), ord("\u05e9")),
            getattr(pygame, "KSCAN_A", 4),
            "aA\u05e9",
        ),
        (
            PlayerAction.RIGHT,
            (pygame.K_d, ord("D"), ord("\u05d2")),
            getattr(pygame, "KSCAN_D", 7),
            "dD\u05d2",
        ),
    )
    _BOMB_KEYS = (
        pygame.K_e,
        ord("E"),
        ord("\u05e7"),
        pygame.K_LSHIFT,
    )
    _BOMB_SCANCODES = (
        getattr(pygame, "KSCAN_E", 8),
        getattr(pygame, "KSCAN_LSHIFT", 225),
    )
    _BOMB_CHARS = "eE\u05e7"


class PPOAgentController:
    """
    AI Controller that wraps a trained MaskablePPO/PPO model (or BFS tactical fallback)
    and produces real-time AIDebugSnapshot heatmaps for GUI visualization.
    Supports background preloading, thread-capped CPU inference, and batched multi-agent
    forward passes when multiple AI opponents act on the same engine tick.
    """

    DIRS: Dict[int, Tuple[int, int]] = DIRS

    _shared_model: Optional[object] = None
    _shared_expected_channels: int = 17
    _shared_model_name: str = "BFS Fallback"
    _model_load_attempted: bool = False
    _load_lock: threading.Lock = threading.Lock()
    _preload_thread: Optional[threading.Thread] = None

    def __init__(
        self,
        player_id: int = 1,
        width: int = BOARD_WIDTH_TILES,
        height: int = BOARD_HEIGHT_TILES,
        tactical_shield: bool = True,
        frame_skip: int = 6,
        shared_model: Optional[object] = None,
        expected_channels: int = 17,
        lazy: bool = False,
        model_path: Optional[str] = None,
        temperature: float = 0.2,
        seed: Optional[int] = None,
        compute_value: bool = True,
    ) -> None:
        self.player_id = player_id
        self.width = width
        self.height = height
        self.tactical_shield = tactical_shield
        self.frame_skip = max(1, int(frame_skip))
        self.temperature = float(temperature)
        self.compute_value = bool(compute_value)
        self._rng = np.random.default_rng(seed)
        self._tick_counter = 0
        self._idle_cooldown = 0
        self._recent_positions: deque[Tuple[int, int]] = deque(maxlen=8)
        self.model = shared_model
        self.expected_channels = expected_channels
        self.model_display_name: str = (
            PPOAgentController._shared_model_name if shared_model is not None else "BFS Fallback"
        )
        if self.model is not None:
            obs_shape = getattr(self.model, "observation_space", None)
            obs_shape = getattr(obs_shape, "shape", None) if obs_shape is not None else None
            if obs_shape and len(obs_shape) == 3:
                self.expected_channels = int(obs_shape[0])
        self.model_path = model_path
        self._last_debug: Optional[AIDebugSnapshot] = None
        self._last_debug_tick: Optional[int] = None
        if self.model is None:
            if self.model_path is not None:
                if not lazy:
                    self._load_from_path(self.model_path)
            elif PPOAgentController._model_load_attempted:
                self.model = PPOAgentController._shared_model
                self.expected_channels = PPOAgentController._shared_expected_channels
                self.model_display_name = PPOAgentController._shared_model_name
            elif not lazy:
                self._load_model_if_available()

    @staticmethod
    def _format_model_name(checkpoint_path: Path) -> str:
        stem = checkpoint_path.stem
        if stem in ("best_model", "final_model"):
            parent = checkpoint_path.parent
            if parent.name in ("best", "checkpoints") and parent.parent.name not in ("", "models"):
                return parent.parent.name
            if parent.name not in ("", "models"):
                return parent.name
        return stem

    @classmethod
    def reset_model_cache(cls) -> None:
        """Resets class-level model cache (for testing or explicit reload)."""
        thread = cls._preload_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with cls._load_lock:
            cls._shared_model = None
            cls._shared_expected_channels = 17
            cls._shared_model_name = "BFS Fallback"
            cls._model_load_attempted = False
            cls._preload_thread = None

    @staticmethod
    def _find_existing_model_path() -> Optional[Path]:
        for path in DEFAULT_MODEL_PATHS:
            p = Path(path)
            if p.is_file():
                return p
        return None

    def is_loading(self) -> bool:
        thread = PPOAgentController._preload_thread
        return thread is not None and thread.is_alive()

    @property
    def is_pure_rl(self) -> bool:
        """True only when the loaded checkpoint's explicit metadata declares pure RL."""
        meta = getattr(self.model, "bomberman_metadata", None) if self.model is not None else None
        return bool(getattr(meta, "pure_rl", False))

    @property
    def is_ego_obs(self) -> bool:
        """True when the loaded pure-RL checkpoint expects 13x13 ego-centric observations."""
        meta = getattr(self.model, "bomberman_metadata", None) if self.model is not None else None
        return bool(getattr(meta, "is_ego_obs", False))

    def is_model_ready(self) -> bool:
        if self.model is not None:
            return True
        if self.model_path is not None:
            return False
        if PPOAgentController._model_load_attempted and not self.is_loading():
            self.model = PPOAgentController._shared_model
            self.expected_channels = PPOAgentController._shared_expected_channels
            self.model_display_name = PPOAgentController._shared_model_name
            return True
        return False

    def start_background_preload(self) -> None:
        """Starts loading PyTorch and the default PPO checkpoint on a daemon thread."""
        if self.model is not None or self.model_path is not None:
            return
        with PPOAgentController._load_lock:
            if PPOAgentController._model_load_attempted:
                return
            if PPOAgentController._preload_thread is not None and PPOAgentController._preload_thread.is_alive():
                return

            def _worker() -> None:
                self._load_model_if_available()

            t = threading.Thread(target=_worker, name="ppo-model-preloader", daemon=True)
            PPOAgentController._preload_thread = t
            t.start()

    def reset(self) -> None:
        self._tick_counter = 0
        self._idle_cooldown = 0
        self._recent_positions.clear()
        self._last_debug = None
        self._last_debug_tick = None

    def ensure_model_loaded(self) -> None:
        """Ensures the PPO model load has completed when AI is actually needed."""
        if self.model is not None:
            return
        if self.model_path is not None:
            self._load_from_path(self.model_path)
            return
        thread = PPOAgentController._preload_thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._load_model_if_available()

    def _load_and_warmup_checkpoint(self, checkpoint_path: Path) -> bool:
        """Loads a PPO/MaskablePPO checkpoint on CPU and warms up its conv kernels once."""
        if not checkpoint_path.is_file():
            self.model = None
            self.model_display_name = "BFS Fallback"
            return False
        is_main = threading.current_thread() is threading.main_thread()
        try:
            if is_main and pygame.display.get_init():
                pygame.event.pump()
            import torch as th
            try:
                th.set_num_threads(1)
            except RuntimeError:
                pass
            from rl.bomberman_env import load_ppo_checkpoint_with_metadata

            self.model, meta = load_ppo_checkpoint_with_metadata(checkpoint_path, device="cpu")
            self.expected_channels = meta.n_channels
            self.model_display_name = self._format_model_name(checkpoint_path)
            if meta.pure_rl:
                self.model_display_name = f"{self.model_display_name} [pure]"
            dummy_shape = (
                tuple(int(d) for d in meta.obs_shape)
                if (meta.pure_rl and len(meta.obs_shape) == 3)
                else (self.expected_channels, self.height, self.width)
            )
            dummy_obs = np.zeros(dummy_shape, dtype=np.float32)
            if meta.pure_rl:
                self.model.predict(dummy_obs, deterministic=True)
                if is_main and pygame.display.get_init():
                    pygame.event.pump()
                return True
            dummy_mask = np.ones(6, dtype=bool)
            with th.no_grad():
                obs_tensor, _ = self.model.policy.obs_to_tensor(dummy_obs)
                try:
                    _ = self.model.policy.get_distribution(obs_tensor, action_masks=dummy_mask)
                except TypeError:
                    _ = self.model.policy.get_distribution(obs_tensor)
                _ = self.model.policy.predict_values(obs_tensor)
            if is_main and pygame.display.get_init():
                pygame.event.pump()
            return True
        except Exception as exc:
            warnings.warn(f"PPOAgentController failed to load '{checkpoint_path}': {exc}", RuntimeWarning)
            self.model = None
            self.model_display_name = "BFS Fallback"
            return False

    def _load_from_path(self, path: str) -> None:
        self._load_and_warmup_checkpoint(Path(path))

    def _load_model_if_available(self) -> None:
        if self.model is not None:
            return
        with PPOAgentController._load_lock:
            if PPOAgentController._model_load_attempted:
                self.model = PPOAgentController._shared_model
                self.expected_channels = PPOAgentController._shared_expected_channels
                self.model_display_name = PPOAgentController._shared_model_name
                return

            PPOAgentController._model_load_attempted = True
            model_path = self._find_existing_model_path()
            if model_path is None:
                self.model = None
                self.model_display_name = "BFS Fallback"
                PPOAgentController._shared_model = None
                PPOAgentController._shared_model_name = "BFS Fallback"
                return

            if self._load_and_warmup_checkpoint(model_path):
                PPOAgentController._shared_model = self.model
                PPOAgentController._shared_expected_channels = self.expected_channels
                PPOAgentController._shared_model_name = self.model_display_name
            else:
                PPOAgentController._shared_model = None
                PPOAgentController._shared_model_name = "BFS Fallback"

    def _compute_bfs_features(
        self, base_obs: np.ndarray, tstate: Dict[str, int]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        reach_map, bomb_map, _, analysis = compute_bfs_features(
            base_obs, tstate, self.width, self.height
        )
        return reach_map, bomb_map, analysis

    def _format_obs(self, base_obs: np.ndarray, reach_map: np.ndarray, bomb_map: np.ndarray) -> np.ndarray:
        return format_obs(base_obs, reach_map, bomb_map, expected_channels=self.expected_channels)

    @staticmethod
    def _get_session_tick(session: IGameSession) -> Optional[int]:
        tick = getattr(session, "tick_count", None)
        if tick is None:
            tick = getattr(session, "ticks", None)
        return int(tick) if tick is not None else None

    def compute_debug_only(self, session: IGameSession) -> Optional[AIDebugSnapshot]:
        session_tick = self._get_session_tick(session)
        if (
            self._last_debug is not None
            and session_tick is not None
            and self._last_debug_tick == session_tick
        ):
            return self._last_debug

        if self.is_pure_rl:
            # Pure RL has no BFS maps, no danger analysis, and no shield to visualize.
            self._last_debug = AIDebugSnapshot(
                action_probs=None,
                chosen_action=self._last_debug.chosen_action if self._last_debug else 0,
                value=0.0,
                reach_map=None,
                bomb_map=None,
                in_danger=False,
                shield_intervened=False,
            )
            self._last_debug_tick = session_tick
            return self._last_debug

        tstate = session.get_player_tactical_state(self.player_id)
        base_obs = session.get_rl_base_observation(self.player_id)
        reach_map, bomb_map, analysis = self._compute_bfs_features(base_obs, tstate)
        self._last_debug = AIDebugSnapshot(
            action_probs=self._last_debug.action_probs if self._last_debug else None,
            chosen_action=self._last_debug.chosen_action if self._last_debug else 0,
            value=self._last_debug.value if self._last_debug else 0.0,
            reach_map=reach_map,
            bomb_map=bomb_map,
            in_danger=bool(analysis["in_danger"]),
            shield_intervened=self._last_debug.shield_intervened if self._last_debug else False,
        )
        self._last_debug_tick = session_tick
        return self._last_debug

    def _sample_from_probs(self, probs: np.ndarray) -> int:
        if self.temperature > 0.0:
            p_temp = np.power(probs, 1.0 / max(0.01, self.temperature))
            p_sum = float(np.sum(p_temp))
            return (
                int(self._rng.choice(len(p_temp), p=p_temp / p_sum))
                if p_sum > 0.0
                else int(np.argmax(probs))
            )
        return int(np.argmax(probs))

    def _finalize_action(
        self,
        raw_action: int,
        analysis: Dict[str, object],
        mask_mode: str,
        cur_pos: Tuple[int, int],
        session: IGameSession,
        reach_map: np.ndarray,
        bomb_map: np.ndarray,
        action_probs: Optional[List[float]],
        value_est: float,
    ) -> PlayerAction:
        self._recent_positions.append(cur_pos)

        exec_action = raw_action
        shield_intervened = False
        if self.tactical_shield:
            exec_action, shield_intervened = apply_tactical_shield(
                raw_action, analysis, rng=self._rng, mode=mask_mode
            )

        if exec_action == int(PlayerAction.NONE):
            self._idle_cooldown = max(0, self.frame_skip - 1)
        else:
            self._idle_cooldown = 0

        self._last_debug = AIDebugSnapshot(
            action_probs=action_probs,
            chosen_action=exec_action,
            value=value_est,
            reach_map=reach_map,
            bomb_map=bomb_map,
            in_danger=bool(analysis["in_danger"]),
            shield_intervened=shield_intervened,
        )
        self._last_debug_tick = self._get_session_tick(session)
        return PlayerAction(exec_action)

    def _finalize_pure_action(self, action: int, cur_pos: Tuple[int, int], session: IGameSession) -> PlayerAction:
        """Pure RL: the policy's sampled action is executed verbatim (no shield, no mask)."""
        self._recent_positions.append(cur_pos)
        self._idle_cooldown = max(0, self.frame_skip - 1) if action == int(PlayerAction.NONE) else 0
        self._last_debug = AIDebugSnapshot(
            action_probs=None,
            chosen_action=int(action),
            value=0.0,
            reach_map=None,
            bomb_map=None,
            in_danger=False,
            shield_intervened=False,
        )
        self._last_debug_tick = self._get_session_tick(session)
        return PlayerAction(int(action))

    def _prepare_decision(
        self, session: IGameSession
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object], Tuple[int, int], str]]:
        tstate = session.get_player_tactical_state(self.player_id)
        if not tstate.get("is_alive", 0):
            return None

        self._tick_counter += 1
        if "cooldown" in tstate:
            if int(tstate["cooldown"]) > 1:
                return None
            if self._idle_cooldown > 0:
                self._idle_cooldown -= 1
                return None
        else:
            if ((self._tick_counter - 1) % self.frame_skip) != 0:
                return None

        self.ensure_model_loaded()
        cur_pos = (int(tstate.get("x", -1)), int(tstate.get("y", -1)))
        if self.is_pure_rl:
            obs = session.get_rl_raw_observation(self.player_id)
            if self.is_ego_obs:
                obs = to_ego_crop(obs, cur_pos[0], cur_pos[1])
            return obs, None, None, None, cur_pos, "pure"
        base_obs = session.get_rl_base_observation(self.player_id)
        reach_map, bomb_map, analysis = self._compute_bfs_features(base_obs, tstate)
        obs = self._format_obs(base_obs, reach_map, bomb_map)
        mask_mode = infer_mask_mode(self.expected_channels) if self.model is not None else "clean"
        return obs, reach_map, bomb_map, analysis, cur_pos, mask_mode

    @staticmethod
    def get_actions_batched(
        controllers: List["PPOAgentController"],
        session: IGameSession,
    ) -> Dict[int, PlayerAction]:
        """Runs a single batched PyTorch forward pass for all ready controllers sharing a model."""
        results: Dict[int, PlayerAction] = {c.player_id: PlayerAction.NONE for c in controllers}
        if not controllers:
            return results

        ready_by_model: Dict[int, List[Tuple["PPOAgentController", np.ndarray, np.ndarray, np.ndarray, Dict[str, object], Tuple[int, int], str]]] = {}
        fallback_ready: List[Tuple["PPOAgentController", np.ndarray, np.ndarray, Dict[str, object], Tuple[int, int], str]] = []

        for ctrl in controllers:
            prep = ctrl._prepare_decision(session)
            if prep is None:
                continue
            obs, reach_map, bomb_map, analysis, cur_pos, mask_mode = prep
            if ctrl.model is None:
                fallback_ready.append((ctrl, reach_map, bomb_map, analysis, cur_pos, mask_mode))
            else:
                ready_by_model.setdefault(id(ctrl.model), []).append(
                    (ctrl, obs, reach_map, bomb_map, analysis, cur_pos, mask_mode)
                )

        for ctrl, reach_map, bomb_map, analysis, cur_pos, mask_mode in fallback_ready:
            raw_action = choose_bfs_fallback_action(analysis, rng=ctrl._rng)
            results[ctrl.player_id] = ctrl._finalize_action(
                raw_action, analysis, mask_mode, cur_pos, session, reach_map, bomb_map, None, 0.0
            )

        for group in ready_by_model.values():
            model = group[0][0].model
            obs_batch = np.stack([item[1] for item in group], axis=0)
            if group[0][0].is_pure_rl:
                # Standard SB3 inference: one batched model.predict() call, no masks, no shield.
                deterministic = all(item[0].temperature == 0.0 for item in group)
                acts, _ = model.predict(obs_batch, deterministic=deterministic)
                acts = np.asarray(acts).reshape(-1)
                for i, item in enumerate(group):
                    ctrl, cur_pos = item[0], item[5]
                    results[ctrl.player_id] = ctrl._finalize_pure_action(int(acts[i]), cur_pos, session)
                continue
            mask_batch = np.stack([compute_action_mask(item[4], mode=item[6]) for item in group], axis=0)
            any_needs_value = any(item[0].compute_value for item in group)

            try:
                import torch as th
                obs_tensor = th.as_tensor(obs_batch, dtype=th.float32)
                with th.no_grad():
                    try:
                        dist = model.policy.get_distribution(obs_tensor, action_masks=mask_batch)
                    except TypeError:
                        dist = model.policy.get_distribution(obs_tensor)
                    probs_batch = dist.distribution.probs.cpu().numpy()
                    vals_batch = (
                        model.policy.predict_values(obs_tensor).cpu().numpy().reshape(-1)
                        if any_needs_value
                        else None
                    )

                for i, (ctrl, _obs, reach_map, bomb_map, analysis, cur_pos, mask_mode) in enumerate(group):
                    probs = probs_batch[i]
                    raw_action = ctrl._sample_from_probs(probs)
                    val_est = float(vals_batch[i]) if (vals_batch is not None and ctrl.compute_value) else 0.0
                    results[ctrl.player_id] = ctrl._finalize_action(
                        raw_action,
                        analysis,
                        mask_mode,
                        cur_pos,
                        session,
                        reach_map,
                        bomb_map,
                        [float(p) for p in probs],
                        val_est,
                    )
            except Exception:
                for ctrl, obs, reach_map, bomb_map, analysis, cur_pos, mask_mode in group:
                    action_mask = compute_action_mask(analysis, mode=mask_mode)
                    try:
                        pred, _ = model.predict(
                            obs, action_masks=action_mask, deterministic=(ctrl.temperature == 0.0)
                        )
                    except (TypeError, Exception):
                        pred, _ = model.predict(obs, deterministic=(ctrl.temperature == 0.0))
                    raw_action = int(pred.item() if hasattr(pred, "item") else pred)
                    results[ctrl.player_id] = ctrl._finalize_action(
                        raw_action, analysis, mask_mode, cur_pos, session, reach_map, bomb_map, None, 0.0
                    )

        return results

    def get_action(self, session: Optional[IGameSession] = None) -> PlayerAction:
        if session is None:
            return PlayerAction.NONE
        return self.get_actions_batched([self], session)[self.player_id]

    def get_command(self, session: Optional[IGameSession] = None) -> PlayerAction:
        return self.get_action(session)

    def get_debug_snapshot(self) -> Optional[AIDebugSnapshot]:
        return self._last_debug
