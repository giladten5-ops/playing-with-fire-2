from typing import Dict, List, Optional, Tuple
import pygame

from gui.assets import AssetManager
from gui.board_renderer import BoardRenderer
from gui.config import (
    BOARD_HEIGHT_TILES,
    BOARD_WIDTH_TILES,
    DEFAULT_GUI_SIM_SPEED,
    LEVEL_PRESETS,
    SIM_SPEED_PRESETS,
    TARGET_FPS,
    TICK_DURATION,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from gui.controllers import (
    IPlayerController,
    KeyboardController,
    PPOAgentController,
    Player2KeyboardController,
)
from gui.engine_adapter import CppGameSession
from gui.hud_renderer import HUDRenderer
from gui.menu_renderer import MenuRenderer
from gui.state_snapshot import AIDebugSnapshot, GameSnapshot, IGameSession, PlayerAction


class BombermanGUIApp:
    """
    Main GUI application coordinator.
    Manages the fixed-timestep game loop, multi-step pre-game wizard state machine,
    input routing, and composition of BoardRenderer, HUDRenderer, and MenuRenderer.
    """

    WINDOW_CAPTION: str = "Playing with Fire 2 — Bomberman GUI"
    MAX_FRAME_DELTA: float = 0.125
    MAX_TICKS_PER_FRAME: int = 3
    MAX_TOTAL_PLAYERS: int = 4
    MAX_HUMAN_PLAYERS: int = 2

    # Multi-stage wizard states
    MENU_HUMANS: str = "MENU_HUMANS"
    MENU_DUMB_BOTS: str = "MENU_DUMB_BOTS"
    MENU_TRAINED_AI: str = "MENU_TRAINED_AI"
    MENU_LEVEL: str = "MENU_LEVEL"
    PLAYING: str = "PLAYING"

    # Aliases for backwards compatibility
    MENU_OPPONENTS: str = MENU_DUMB_BOTS
    MENU_AI_TYPE: str = MENU_TRAINED_AI

    STORY_LINES: Tuple[str, ...] = MenuRenderer.STORY_LINES

    def __init__(
        self,
        session: Optional[IGameSession] = None,
        start_in_menu: bool = True,
        duel_mode: bool = False,
        p1_model_path: Optional[str] = None,
        p2_model_path: Optional[str] = None,
    ) -> None:
        pygame.display.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self._current_caption: str = ""
        self._set_window_caption(self.WINDOW_CAPTION)
        pygame.event.pump()
        self.clock = pygame.time.Clock()

        self.duel_mode: bool = bool(duel_mode)
        self.p1_model_path: str = p1_model_path or "models/v14_tactical_selfplay_1500k/best/best_model.zip"
        self.p2_model_path: str = p2_model_path or "models/v10_15x13_selfplay/best/best_model.zip"

        self._sorted_level_ids: List[int] = sorted(LEVEL_PRESETS.keys())
        default_level_label = LEVEL_PRESETS[self._sorted_level_ids[0]][0].upper()

        self.menu_selections: Dict[str, object] = {
            "humans": 1,
            "dumb_bots": 3,
            "trained_ai": 0,
            "opponents": 3,
            "level": default_level_label,
        }
        self.num_human: int = 1
        self.num_dumb_bots: int = 3
        self.num_trained_ai: int = 0
        self.num_bots: int = 3
        self.level_id: int = 1

        self.menu_state: str = self.MENU_HUMANS if start_in_menu else self.PLAYING
        self.menu_selected_index: int = 0
        self._menu_hitboxes: Dict[int, pygame.Rect] = {}

        self.session: IGameSession = session if session is not None else CppGameSession(
            BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES
        )

        self.assets = AssetManager()
        self.board_renderer = BoardRenderer(self.assets)
        self.hud_renderer = HUDRenderer(self.assets)
        self.menu_renderer = MenuRenderer()
        pygame.event.pump()

        self.controller = KeyboardController()
        self.human_controller = self.controller
        self.p2_controller = Player2KeyboardController()
        self.debug_mode = False
        self.accumulator = 0.0
        self.sim_speed: float = 1.0
        self.player_move_speed_scale: float = float(DEFAULT_GUI_SIM_SPEED)
        self.paused = False
        self._in_run_loop: bool = False
        self._pending_start_game: bool = False
        self._loading_frame: int = 0

        if self.duel_mode:
            self.ai_controller = PPOAgentController(
                player_id=1, model_path=self.p1_model_path, lazy=False
            )
            self.p2_ai_controller = PPOAgentController(
                player_id=2, model_path=self.p2_model_path, lazy=False
            )
            self.opponent_ai_controllers: Dict[int, PPOAgentController] = {2: self.p2_ai_controller}
            self.ai_mode = True
            self.menu_selections["humans"] = 1
            self.menu_selections["dumb_bots"] = 0
            self.menu_selections["trained_ai"] = 1
            self.menu_selections["opponents"] = 1
            self.num_human = 1
            self.num_dumb_bots = 0
            self.num_trained_ai = 1
            self.num_bots = 1
            self.menu_state = self.PLAYING
            self._set_window_caption("Playing with Fire 2 — AI DUEL Spectator")
            self.start_game()
        else:
            self.ai_controller = PPOAgentController(player_id=1, lazy=True)
            self.p2_ai_controller = None
            self.opponent_ai_controllers = {}
            self.ai_mode = False
            self.session.set_player_move_speed_scale(self.player_move_speed_scale)

    def _step_walk_speed(self, delta: int) -> None:
        presets = SIM_SPEED_PRESETS
        closest_idx = min(range(len(presets)), key=lambda i: abs(presets[i] - self.player_move_speed_scale))
        new_idx = max(0, min(len(presets) - 1, closest_idx + delta))
        self.player_move_speed_scale = float(presets[new_idx])
        self.session.set_player_move_speed_scale(self.player_move_speed_scale)
        print(f"[GUI] Player walk speed: {self.player_move_speed_scale:g}x")

    def _set_window_caption(self, caption: str) -> None:
        if caption != self._current_caption:
            pygame.display.set_caption(caption)
            self._current_caption = caption

    @property
    def state(self) -> str:
        return self.menu_state

    @state.setter
    def state(self, value: str) -> None:
        self.menu_state = value

    @property
    def in_menu(self) -> bool:
        return self.menu_state != self.PLAYING

    @in_menu.setter
    def in_menu(self, value: bool) -> None:
        if value:
            if self.menu_state == self.PLAYING:
                self.menu_state = self.MENU_HUMANS
                self.menu_selected_index = 0
        else:
            self.menu_state = self.PLAYING

    @property
    def ai_enabled(self) -> bool:
        return self.ai_mode

    @ai_enabled.setter
    def ai_enabled(self, value: bool) -> None:
        self.ai_mode = bool(value)

    @property
    def active_controller(self) -> IPlayerController:
        return self.ai_controller if self.ai_mode else self.controller

    def _reset_input_controllers(self) -> None:
        self.controller.reset_state()
        self.p2_controller.reset_state()

    def _get_trained_ai_range(self) -> Tuple[int, int]:
        humans = int(self.menu_selections.get("humans", 1))
        dumb_bots = int(self.menu_selections.get("dumb_bots", 0))
        max_ai = max(0, self.MAX_TOTAL_PLAYERS - humans - dumb_bots)
        min_ai = max(0, 2 - humans - dumb_bots)
        if min_ai > max_ai:
            min_ai = max_ai
        return min_ai, max_ai

    def _get_current_menu_options(self) -> List[str]:
        if self.menu_state == self.MENU_HUMANS:
            return ["1 PLAYER", "2 PLAYERS"]
        if self.menu_state == self.MENU_DUMB_BOTS:
            humans = int(self.menu_selections.get("humans", 1))
            max_dumb = max(0, self.MAX_TOTAL_PLAYERS - humans)
            return [f"{n} DUMB BOT" if n == 1 else f"{n} DUMB BOTS" for n in range(max_dumb + 1)]
        if self.menu_state == self.MENU_TRAINED_AI:
            min_ai, max_ai = self._get_trained_ai_range()
            return [f"{n} TRAINED AI" for n in range(min_ai, max_ai + 1)]
        if self.menu_state == self.MENU_LEVEL:
            return [LEVEL_PRESETS[lid][0].upper() for lid in self._sorted_level_ids]
        return []

    def _get_step_heading(self) -> str:
        if self.menu_state == self.MENU_HUMANS:
            return "SELECT HUMAN PLAYERS"
        if self.menu_state == self.MENU_DUMB_BOTS:
            humans = int(self.menu_selections.get("humans", 1))
            return f"SELECT DUMB BOTS (0 - {self.MAX_TOTAL_PLAYERS - humans})"
        if self.menu_state == self.MENU_TRAINED_AI:
            min_ai, max_ai = self._get_trained_ai_range()
            return f"SELECT TRAINED AI OPPONENTS ({min_ai} - {max_ai})"
        if self.menu_state == self.MENU_LEVEL:
            return "SELECT ARENA PRESET"
        return ""

    def _advance_menu_selection(self) -> None:
        options = self._get_current_menu_options()
        if not options:
            return
        idx = max(0, min(len(options) - 1, self.menu_selected_index))
        choice = options[idx]

        if self.menu_state == self.MENU_HUMANS:
            humans = 2 if choice.startswith("2") else 1
            self.menu_selections["humans"] = humans
            self.num_human = humans
            max_dumb = max(0, self.MAX_TOTAL_PLAYERS - humans)
            prev_dumb = int(self.menu_selections.get("dumb_bots", max_dumb))
            self.menu_selections["dumb_bots"] = max(0, min(max_dumb, prev_dumb))
            self.num_dumb_bots = int(self.menu_selections["dumb_bots"])
            self.menu_state = self.MENU_DUMB_BOTS
            self.menu_selected_index = 0

        elif self.menu_state == self.MENU_DUMB_BOTS:
            dumb_bots = idx
            self.menu_selections["dumb_bots"] = dumb_bots
            self.num_dumb_bots = dumb_bots
            min_ai, max_ai = self._get_trained_ai_range()
            prev_ai = int(self.menu_selections.get("trained_ai", min_ai))
            self.menu_selections["trained_ai"] = max(min_ai, min(max_ai, prev_ai))
            self.num_trained_ai = int(self.menu_selections["trained_ai"])
            self.num_bots = self.num_dumb_bots + self.num_trained_ai
            self.menu_selections["opponents"] = self.num_bots
            self.menu_state = self.MENU_TRAINED_AI
            self.menu_selected_index = 0

        elif self.menu_state == self.MENU_TRAINED_AI:
            min_ai, _ = self._get_trained_ai_range()
            trained_ai = min_ai + idx
            self.menu_selections["trained_ai"] = trained_ai
            self.num_trained_ai = trained_ai
            self.num_bots = self.num_dumb_bots + self.num_trained_ai
            self.menu_selections["opponents"] = self.num_bots
            self.menu_state = self.MENU_LEVEL
            self.menu_selected_index = (
                self._sorted_level_ids.index(self.level_id)
                if self.level_id in self._sorted_level_ids
                else 0
            )
            if self._in_run_loop and self.num_trained_ai > 0:
                self.ai_controller.start_background_preload()

        elif self.menu_state == self.MENU_LEVEL:
            self.menu_selections["level"] = choice
            self.level_id = self._sorted_level_ids[idx]
            if self._in_run_loop and self.num_trained_ai > 0 and not self.ai_controller.is_model_ready():
                self.ai_controller.start_background_preload()
                self._pending_start_game = True
                self._loading_frame = 0
            else:
                self.start_game()

    def _go_back_menu(self, allow_quit_on_root: bool = False) -> bool:
        """
        Moves one step back in the menu wizard.
        At the root menu (MENU_HUMANS), remains on MENU_HUMANS without quitting
        so pressing or holding ESC never accidentally closes the application.
        """
        if self.menu_state == self.MENU_LEVEL:
            self.menu_state = self.MENU_TRAINED_AI
            min_ai, _ = self._get_trained_ai_range()
            cur_ai = int(self.menu_selections.get("trained_ai", min_ai))
            self.menu_selected_index = max(0, cur_ai - min_ai)
            return True

        if self.menu_state == self.MENU_TRAINED_AI:
            self.menu_state = self.MENU_DUMB_BOTS
            self.menu_selected_index = int(self.menu_selections.get("dumb_bots", 0))
            return True

        if self.menu_state == self.MENU_DUMB_BOTS:
            self.menu_state = self.MENU_HUMANS
            self.menu_selected_index = 1 if int(self.menu_selections.get("humans", 1)) == 2 else 0
            return True

        return True

    def _reset_session(self) -> None:
        self._reset_input_controllers()
        self.num_human = max(0, min(self.MAX_HUMAN_PLAYERS, int(self.num_human)))
        max_opponents = max(0, self.MAX_TOTAL_PLAYERS - self.num_human)
        self.num_dumb_bots = max(0, min(max_opponents, int(self.num_dumb_bots)))
        self.num_trained_ai = max(0, min(max_opponents - self.num_dumb_bots, int(self.num_trained_ai)))
        self.num_bots = self.num_dumb_bots + self.num_trained_ai

        if self.duel_mode:
            self.ai_controller.ensure_model_loaded()
            if getattr(self, "p2_ai_controller", None) is not None:
                self.p2_ai_controller.ensure_model_loaded()
                self.opponent_ai_controllers = {2: self.p2_ai_controller}
        else:
            if self.num_trained_ai > 0 or self.ai_mode:
                self.ai_controller.ensure_model_loaded()

            self.opponent_ai_controllers.clear()
            for pid in range(self.num_human + 1, self.num_human + self.num_trained_ai + 1):
                self.opponent_ai_controllers[pid] = PPOAgentController(
                    player_id=pid,
                    shared_model=self.ai_controller.model,
                    expected_channels=self.ai_controller.expected_channels,
                    lazy=True,
                    compute_value=False,
                )

        self.session.reset(
            num_human=self.num_human,
            num_bots=self.num_bots,
            level_id=self.level_id,
            trained_ai_bots=self.num_trained_ai,
        )
        self.session.set_player_move_speed_scale(self.player_move_speed_scale)
        self.board_renderer.invalidate_board_cache()

    def start_game(self) -> None:
        if not self.duel_mode:
            self.num_human = int(self.menu_selections.get("humans", self.num_human))
            self.num_dumb_bots = int(self.menu_selections.get("dumb_bots", self.num_dumb_bots))
            self.num_trained_ai = int(self.menu_selections.get("trained_ai", self.num_trained_ai))
            self.num_bots = self.num_dumb_bots + self.num_trained_ai
            self.menu_selections["opponents"] = self.num_bots

        self._reset_session()
        self.ai_controller.reset()
        for ctrl in self.opponent_ai_controllers.values():
            ctrl.reset()
        if self.num_human == 0:
            self.ai_mode = False
        self.accumulator = 0.0
        self.paused = False
        self.menu_state = self.PLAYING
        self.clock.tick()
        lvl_name = str(
            self.menu_selections.get("level", LEVEL_PRESETS.get(self.level_id, ("CLASSIC ARENA", 65, ""))[0])
        )
        print(
            f"[GUI] Starting match — Humans: {self.num_human}, DumbBots: {self.num_dumb_bots}, "
            f"Trained AI: {self.num_trained_ai}, Level: {lvl_name}"
        )

    @staticmethod
    def _is_hotkey(
        event: pygame.event.Event,
        key_codes: tuple,
        scan_code: int,
        chars: str,
    ) -> bool:
        if getattr(event, "key", None) in key_codes:
            return True
        ev_scan = getattr(event, "scancode", None)
        if ev_scan is not None and scan_code != 0 and ev_scan == scan_code:
            return True
        uni = getattr(event, "unicode", "")
        if uni and uni in chars:
            return True
        return False

    def handle_events(self) -> bool:
        kscan_p = getattr(pygame, "KSCAN_P", 19)
        kscan_n = getattr(pygame, "KSCAN_N", 17)
        kscan_r = getattr(pygame, "KSCAN_R", 21)
        kscan_t = getattr(pygame, "KSCAN_T", 23)
        kscan_h = getattr(pygame, "KSCAN_H", 11)
        kscan_m = getattr(pygame, "KSCAN_M", 16)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if self.in_menu:
                if self._pending_start_game:
                    if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        self._pending_start_game = False
                    continue

                options = self._get_current_menu_options()
                num_opts = max(1, len(options))

                if event.type == pygame.MOUSEMOTION:
                    for idx, rect in self._menu_hitboxes.items():
                        if rect.collidepoint(event.pos):
                            self.menu_selected_index = idx
                            break
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for idx, rect in self._menu_hitboxes.items():
                        if rect.collidepoint(event.pos):
                            self.menu_selected_index = idx
                            self._advance_menu_selection()
                            break
                    continue

                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        self._go_back_menu()
                        continue
                    if event.key == pygame.K_UP:
                        self.menu_selected_index = (self.menu_selected_index - 1) % num_opts
                        continue
                    if event.key == pygame.K_DOWN:
                        self.menu_selected_index = (self.menu_selected_index + 1) % num_opts
                        continue
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                        self._advance_menu_selection()
                        continue
                    continue

            if event.type == pygame.KEYUP:
                self.controller.handle_event(event)
                if self.num_human >= 2:
                    self.p2_controller.handle_event(event)
                continue

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.menu_state = self.MENU_HUMANS
                    self.menu_selected_index = 0
                    self.paused = False
                    self.accumulator = 0.0
                    self._reset_input_controllers()
                    self.clock.tick()
                    continue

                if self._is_hotkey(event, (pygame.K_m, ord("M"), ord("\u05e6")), kscan_m, "mM\u05e6"):
                    self.menu_state = self.MENU_HUMANS
                    self.menu_selected_index = 0
                    self.paused = False
                    self.accumulator = 0.0
                    self._reset_input_controllers()
                    self.clock.tick()
                elif self._is_hotkey(event, (pygame.K_p, ord("P"), ord("\u05e4")), kscan_p, "pP\u05e4"):
                    self.paused = not self.paused
                    self.accumulator = 0.0
                    self._reset_input_controllers()
                    self.clock.tick()
                elif self._is_hotkey(event, (pygame.K_n, ord("N"), ord("\u05de")), kscan_n, "nN\u05de") and self.paused:
                    self._step_single_tick()
                elif (
                    self._is_hotkey(event, (pygame.K_r, ord("R"), ord("\u05e8")), kscan_r, "rR\u05e8")
                    or event.key == pygame.K_F5
                ):
                    self._reset_session()
                    self.ai_controller.reset()
                    for ctrl in self.opponent_ai_controllers.values():
                        ctrl.reset()
                    self.accumulator = 0.0
                    self.paused = False
                    self.clock.tick()
                    print("[GUI] Game restarted.")
                elif (
                    self._is_hotkey(event, (pygame.K_t, ord("T"), ord("\u05d0")), kscan_t, "tT\u05d0")
                    or event.key == pygame.K_F1
                ):
                    self.ai_mode = not self.ai_mode
                    if self.ai_mode:
                        self.ai_controller.ensure_model_loaded()
                    self.ai_controller.reset()
                    self._reset_input_controllers()
                    self.accumulator = 0.0
                    self.clock.tick()
                    status = "AI (PPO Agent)" if self.ai_mode else "HUMAN (Keyboard)"
                    print(f"[GUI] AI Mode toggled: {self.ai_mode} — Control: {status}")
                elif (
                    self._is_hotkey(event, (pygame.K_h, ord("H"), ord("\u05d9")), kscan_h, "hH\u05d9")
                    or event.key == pygame.K_F2
                ):
                    self.debug_mode = not self.debug_mode
                    self.clock.tick()
                    print(f"[GUI] Debug overlay: {'ON' if self.debug_mode else 'OFF'}")
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self._step_walk_speed(-1)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    self._step_walk_speed(1)
                elif event.key == pygame.K_F6:
                    self.session.cheat_add_life(1, 1)
                    print("[CHEAT] Blue (P1): +1 Life")
                elif event.key == pygame.K_F7:
                    god_on = self.session.cheat_toggle_invincibility(1)
                    print(f"[CHEAT] Blue (P1) Invincibility: {'ON' if god_on else 'OFF'}")
                elif event.key == pygame.K_F8:
                    offset = self.session.cheat_adjust_speed(1, -1)
                    print(f"[CHEAT] Blue (P1) Speed Offset: {offset:+d}")
                elif event.key == pygame.K_F9:
                    offset = self.session.cheat_adjust_speed(1, 1)
                    print(f"[CHEAT] Blue (P1) Speed Offset: {offset:+d}")
                else:
                    self.controller.handle_event(event)
                    if self.num_human >= 2:
                        self.p2_controller.handle_event(event)
        return True

    def _step_single_tick(self) -> None:
        ai_batch_controllers: List[PPOAgentController] = []
        if self.num_human > 0 and self.ai_mode:
            ai_batch_controllers.append(self.ai_controller)
        if self.opponent_ai_controllers:
            ai_batch_controllers.extend(self.opponent_ai_controllers.values())

        batched_actions = (
            PPOAgentController.get_actions_batched(ai_batch_controllers, self.session)
            if ai_batch_controllers
            else {}
        )

        if self.num_human == 0:
            action = PlayerAction.NONE
            p2_action = None
        elif self.ai_mode:
            action = batched_actions.get(self.ai_controller.player_id, PlayerAction.NONE)
            p2_action = self.p2_controller.get_command(self.session) if self.num_human >= 2 else None
        else:
            action = self.controller.get_command()
            p2_action = self.p2_controller.get_command(self.session) if self.num_human >= 2 else None

        extra_actions: Optional[Dict[int, PlayerAction]] = None
        if self.opponent_ai_controllers:
            extra_actions = {
                pid: batched_actions.get(pid, PlayerAction.NONE)
                for pid in self.opponent_ai_controllers
            }

        self.session.step_tick(action, p2_action=p2_action, extra_actions=extra_actions)

    def render_menu(self) -> None:
        options = self._get_current_menu_options()
        breadcrumb_text: Optional[str] = None
        if self.menu_state != self.MENU_HUMANS:
            h_cnt = int(self.menu_selections.get("humans", 1))
            crumbs = [f"HUMANS: {h_cnt}"]
            if self.menu_state in (self.MENU_TRAINED_AI, self.MENU_LEVEL):
                d_cnt = int(self.menu_selections.get("dumb_bots", 0))
                crumbs.append(f"DUMB BOTS: {d_cnt}")
            if self.menu_state == self.MENU_LEVEL:
                t_cnt = int(self.menu_selections.get("trained_ai", 0))
                d_cnt = int(self.menu_selections.get("dumb_bots", 0))
                crumbs.append(f"TRAINED AI: {t_cnt}")
                crumbs.append(f"TOTAL: {h_cnt + d_cnt + t_cnt}/{self.MAX_TOTAL_PLAYERS}")
            breadcrumb_text = "   |   ".join(crumbs)

        subtitle_text: Optional[str] = None
        if self.menu_state == self.MENU_LEVEL and self._sorted_level_ids:
            if self._pending_start_game:
                subtitle_text = "Initializing PyTorch & loading PPO agent weights..."
            else:
                sel_idx = max(0, min(len(self._sorted_level_ids) - 1, self.menu_selected_index))
                sel_lid = self._sorted_level_ids[sel_idx]
                _, density, desc = LEVEL_PRESETS[sel_lid]
                subtitle_text = f"{desc} ({density}% walls)"

        footer_text = (
            "UP / DOWN: SELECT     ENTER: CONFIRM     ESC / BACKSPACE: BACK"
            if self.menu_state != self.MENU_HUMANS
            else "UP / DOWN: SELECT     ENTER: CONFIRM"
        )

        loading_idx = (
            self.menu_selected_index
            if (self._pending_start_game and self.menu_state == self.MENU_LEVEL)
            else None
        )
        self._menu_hitboxes = self.menu_renderer.render(
            surface=self.screen,
            step_heading=self._get_step_heading(),
            options=options,
            selected_index=self.menu_selected_index,
            breadcrumb_text=breadcrumb_text,
            footer_text=footer_text,
            subtitle_text=subtitle_text,
            loading_index=loading_idx,
            loading_phase=self._loading_frame,
        )

    def render(self, snapshot: GameSnapshot) -> None:
        self.board_renderer.render(
            self.screen,
            snapshot,
            debug_mode=self.debug_mode,
            paused=self.paused,
        )
        self.hud_renderer.render(
            self.screen,
            snapshot,
            ai_enabled=self.ai_mode,
            debug_mode=self.debug_mode,
            fps=self.clock.get_fps(),
            sim_speed=self.player_move_speed_scale,
            ai_model_name=self.ai_controller.model_display_name,
        )
        pygame.display.flip()

    def _advance_simulation(self, dt: float) -> None:
        clamped_dt = min(max(0.0, dt), self.MAX_FRAME_DELTA)
        if self.in_menu or self.paused or self.session.is_game_over():
            self.accumulator = 0.0
            return

        self.accumulator += clamped_dt * self.sim_speed
        steps_this_frame = 0

        while self.accumulator >= TICK_DURATION and steps_this_frame < self.MAX_TICKS_PER_FRAME:
            if not self.session.is_game_over():
                self._step_single_tick()
            self.accumulator -= TICK_DURATION
            steps_this_frame += 1

        if steps_this_frame >= self.MAX_TICKS_PER_FRAME:
            self.accumulator = 0.0

    def run(self) -> None:
        self._in_run_loop = True
        running = True
        self.clock.tick()
        while running:
            raw_dt = self.clock.tick(TARGET_FPS) / 1000.0
            running = self.handle_events()
            if not running:
                break

            if self.in_menu:
                if self._pending_start_game:
                    self._loading_frame += 1
                    if self.ai_controller.is_model_ready():
                        self._pending_start_game = False
                        self.start_game()
                        continue
                self.render_menu()
                continue

            self._advance_simulation(raw_dt)

            alpha = (
                self.accumulator / TICK_DURATION
                if (not self.paused and not self.session.is_game_over())
                else 0.0
            )

            ai_debug: Optional[AIDebugSnapshot] = None
            if self.debug_mode:
                ai_debug = self.ai_controller.compute_debug_only(self.session)
            elif self.ai_mode:
                ai_debug = self.ai_controller.get_debug_snapshot()
                if ai_debug is None:
                    ai_debug = self.ai_controller.compute_debug_only(self.session)

            snapshot = self.session.get_snapshot(alpha, ai_debug=ai_debug)
            self.render(snapshot)

        pygame.quit()
