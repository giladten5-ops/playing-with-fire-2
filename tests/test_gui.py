import ast
import io
import os
import re
import tokenize
import unittest
from pathlib import Path
from typing import Dict
from unittest.mock import patch
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

from gui.assets import AssetManager
from gui.board_renderer import BoardRenderer
from gui.config import (
    BOARD_HEIGHT_TILES,
    BOARD_WIDTH_TILES,
    ENGINE_TICK_RATE,
    HUD_WIDTH,
    LEVEL_PRESETS,
    TILE_SIZE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from gui.controllers import PPOAgentController
from gui.hud_renderer import HUDRenderer
from gui.state_snapshot import (
    BombSnapshot,
    FlameSnapshot,
    GameSnapshot,
    IGameSession,
    PlayerAction,
    PlayerSnapshot,
    PowerUpSnapshot,
)


class MockGameSession(IGameSession):
    """Pure Python mock session proving the GUI runs without bomberman_engine."""

    def __init__(self) -> None:
        self.ticks = 0
        self.game_over = False
        self.last_reset_args = (1, 3, 1)
        self.sd_timer_override: int = 3600
        self.walk_speed_scale: float = 1.0
        self.cheat_lives_added: int = 0
        self.cheat_god_mode: bool = False
        self.cheat_speed_offset: int = 0

    @property
    def tick_count(self) -> int:
        return self.ticks

    def reset(
        self,
        num_human: int = 1,
        num_bots: int = 3,
        level_id: int = 1,
        trained_ai_bots: int = 0,
    ) -> None:
        self.ticks = 0
        self.game_over = False
        self.last_reset_args = (num_human, num_bots, level_id)

    def step_tick(
        self,
        action: PlayerAction,
        p2_action=None,
        extra_actions=None,
    ) -> None:
        self.ticks += 1

    def set_sudden_death_timer(self, ticks: int) -> None:
        self.sd_timer_override = int(ticks)

    def set_player_move_speed_scale(self, scale: float) -> None:
        self.walk_speed_scale = float(scale)

    def cheat_add_life(self, player_id: int = 1, delta: int = 1) -> None:
        self.cheat_lives_added += int(delta)

    def cheat_toggle_invincibility(self, player_id: int = 1) -> bool:
        self.cheat_god_mode = not self.cheat_god_mode
        return self.cheat_god_mode

    def cheat_adjust_speed(self, player_id: int = 1, delta: int = 1) -> int:
        self.cheat_speed_offset += int(delta)
        return self.cheat_speed_offset

    def is_game_over(self) -> bool:
        return self.game_over

    def get_winner_id(self) -> int:
        return 1 if self.game_over else -1

    def get_rl_base_observation(self, player_id: int = 1) -> np.ndarray:
        return np.zeros((17, BOARD_HEIGHT_TILES, BOARD_WIDTH_TILES), dtype=np.float32)

    def get_rl_raw_observation(self, player_id: int = 1) -> np.ndarray:
        return np.zeros((16, BOARD_HEIGHT_TILES, BOARD_WIDTH_TILES), dtype=np.float32)

    def get_player_tactical_state(self, player_id: int = 1) -> Dict[str, int]:
        return {
            "is_alive": 1,
            "x": 0,
            "y": 0,
            "has_ring": 1,
            "has_hammer": 1,
            "bomb_radius": 3,
            "avail_bombs": 2,
            "facing_dx": 1,
            "facing_dy": 0,
        }

    def get_snapshot(self, alpha: float, ai_debug=None) -> GameSnapshot:
        board = [[0 for _ in range(BOARD_WIDTH_TILES)] for _ in range(BOARD_HEIGHT_TILES)]
        board[1][1] = 1
        board[0][2] = 2
        players = {
            1: PlayerSnapshot(
                id=1, grid_x=0, grid_y=0, render_x=0.25, render_y=0.0,
                facing_dx=1, facing_dy=0, lives=3, max_bombs=2, avail_bombs=1,
                bomb_radius=3, speed_level=1, invincibility_timer=0,
                has_hammer=True, has_ring=True, is_bot=False, is_alive=True, is_moving=True,
            ),
            2: PlayerSnapshot(
                id=2, grid_x=12, grid_y=12, render_x=12.0, render_y=12.0,
                facing_dx=0, facing_dy=-1, lives=0, max_bombs=1, avail_bombs=0,
                bomb_radius=2, speed_level=0, invincibility_timer=0,
                has_hammer=False, has_ring=False, is_bot=True, is_alive=False, is_moving=False,
            ),
        }
        bombs = [BombSnapshot(grid_x=2, grid_y=0, render_x=1.5, render_y=0.0, timer=40, radius=2, owner_id=1, is_sliding=True)]
        flames = [FlameSnapshot(grid_x=3, grid_y=3, timer=15, owner_id=1)]
        powerups = [PowerUpSnapshot(grid_x=4, grid_y=4, type_char="H")]
        return GameSnapshot(
            board=board,
            players=players,
            bombs=bombs,
            flames=flames,
            powerups=powerups,
            sd_timer=max(0, self.sd_timer_override - self.ticks),
            sd_active=False,
            is_game_over=self.game_over,
            winner_id=1 if self.game_over else -1,
            tick_count=self.ticks,
            ai_debug=ai_debug,
        )


class TestGUIArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def test_strict_engine_import_boundary(self) -> None:
        """Only gui/engine_adapter.py may import bomberman_engine."""
        gui_dir = Path(__file__).resolve().parent.parent / "gui"
        for py_file in gui_dir.glob("*.py"):
            if py_file.name == "engine_adapter.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "bomberman_engine")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "bomberman_engine")

    def test_english_only_comments_in_gui(self) -> None:
        """All comments in gui/*.py must be strictly in English (no Hebrew chars)."""
        gui_dir = Path(__file__).resolve().parent.parent / "gui"
        hebrew_re = re.compile(r"[\u0590-\u05FF]")
        for py_file in gui_dir.glob("*.py"):
            content = py_file.read_bytes()
            tokens = tokenize.tokenize(io.BytesIO(content).readline)
            for tok_type, tok_str, start, _, _ in tokens:
                if tok_type == tokenize.COMMENT:
                    self.assertIsNone(
                        hebrew_re.search(tok_str),
                        f"Hebrew comment found in {py_file.name} at line {start[0]}: {tok_str}",
                    )

    def test_headless_rendering_with_mock_session(self) -> None:
        """BoardRenderer, HUDRenderer, and PPOAgentController work purely with MockGameSession."""
        session = MockGameSession()
        assets = AssetManager()
        board_renderer = BoardRenderer(assets)
        hud_renderer = HUDRenderer(assets)
        ai_ctrl = PPOAgentController(player_id=1)

        action = ai_ctrl.get_action(session)
        self.assertIsInstance(action, PlayerAction)
        session.step_tick(action)

        dbg = ai_ctrl.get_debug_snapshot()
        self.assertIsNotNone(dbg)

        snap = session.get_snapshot(alpha=0.5, ai_debug=dbg)
        self.assertIn(1, snap.players)
        self.assertIn(2, snap.players)
        self.assertFalse(snap.players[2].is_alive)

        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        board_renderer.render(surface, snap, debug_mode=True, paused=False)
        hud_renderer.render(surface, snap, ai_enabled=True, debug_mode=True)

        session.game_over = True
        snap_over = session.get_snapshot(alpha=0.0, ai_debug=dbg)
        board_renderer.render(surface, snap_over, debug_mode=False, paused=False)

    def test_cpp_adapter_integration(self) -> None:
        """CppGameSession correctly tracks players, timer countdown, and dead player retention."""
        from gui.engine_adapter import CppGameSession

        session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES)
        snap0 = session.get_snapshot(alpha=0.0)
        self.assertEqual(len(snap0.board), BOARD_HEIGHT_TILES)
        self.assertEqual(len(snap0.board[0]), BOARD_WIDTH_TILES)
        self.assertEqual(len(snap0.players), 4)

        initial_timer = snap0.sd_timer
        session.step_tick(PlayerAction.NONE)
        snap1 = session.get_snapshot(alpha=0.0)
        self.assertEqual(snap1.sd_timer, initial_timer - 1)

    def test_snapshot_and_debug_tick_caching_with_smooth_interpolation(self) -> None:
        """Verify per-tick caching avoids redundant C++ queries while keeping sub-tick interpolation smooth."""
        from gui.engine_adapter import CppGameSession

        session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES)
        ai_ctrl = PPOAgentController(player_id=1)

        tstate = session.get_player_tactical_state(1)
        px, py = tstate["x"], tstate["y"]
        snap_init = session.get_snapshot(alpha=0.0)
        moved = False
        for action, (dx, dy) in [
            (PlayerAction.RIGHT, (1, 0)),
            (PlayerAction.DOWN, (0, 1)),
            (PlayerAction.LEFT, (-1, 0)),
            (PlayerAction.UP, (0, -1)),
        ]:
            nx, ny = px + dx, py + dy
            if 0 <= nx < BOARD_WIDTH_TILES and 0 <= ny < BOARD_HEIGHT_TILES and snap_init.board[ny][nx] == 0:
                session.step_tick(action)
                moved = True
                break
        self.assertTrue(moved)

        dbg_a = ai_ctrl.compute_debug_only(session)
        dbg_b = ai_ctrl.compute_debug_only(session)
        self.assertIs(dbg_a, dbg_b)

        snap_a = session.get_snapshot(alpha=0.0, ai_debug=dbg_a)
        snap_b = session.get_snapshot(alpha=0.5, ai_debug=dbg_b)
        self.assertIs(snap_a.board, snap_b.board)

        p1_a = snap_a.players[1]
        p1_b = snap_b.players[1]
        self.assertTrue(p1_a.is_moving)
        self.assertNotAlmostEqual(
            abs(p1_a.render_x - p1_b.render_x) + abs(p1_a.render_y - p1_b.render_y),
            0.0,
        )

    def test_dimmed_icons_cached_in_asset_manager(self) -> None:
        """Verify dimmed player icons are pre-cached in AssetManager."""
        assets = AssetManager()
        for pid in range(1, 5):
            self.assertIsNotNone(assets.get(f"player_{pid}_dim"))

    def test_gui_freeze_protection_and_event_responsiveness(self) -> None:
        """Verify frame delta clamping, max ticks per frame cap, and responsive window closing."""
        from gui.app import BombermanGUIApp

        session = MockGameSession()
        app = BombermanGUIApp(session=session, start_in_menu=False)

        app._advance_simulation(5.0)
        self.assertLessEqual(session.ticks, BombermanGUIApp.MAX_TICKS_PER_FRAME)
        self.assertEqual(app.accumulator, 0.0)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p, scancode=19, unicode="p"))
        self.assertTrue(app.handle_events())
        self.assertTrue(app.paused)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, scancode=4, unicode="a"))
        self.assertTrue(app.handle_events())
        self.assertFalse(app.ai_mode)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t, scancode=23, unicode="t"))
        self.assertTrue(app.handle_events())
        self.assertTrue(app.ai_mode)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r, scancode=21, unicode="r"))
        self.assertTrue(app.handle_events())
        self.assertFalse(app.paused)
        self.assertEqual(session.ticks, 0)

        pygame.event.post(pygame.event.Event(pygame.QUIT))
        self.assertFalse(app.handle_events())

    def test_main_menu_pre_game_flow(self) -> None:
        """Verify multi-step wizard flow (MENU_HUMANS -> MENU_DUMB_BOTS -> MENU_TRAINED_AI -> MENU_LEVEL -> PLAYING)."""
        from gui.app import BombermanGUIApp

        session = MockGameSession()
        app = BombermanGUIApp(session=session)
        self.assertTrue(app.in_menu)
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_HUMANS)

        app._advance_simulation(0.5)
        self.assertEqual(session.ticks, 0)
        app.render_menu()

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, scancode=81, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_selections["humans"], 2)
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_DUMB_BOTS)
        self.assertEqual(app._get_current_menu_options(), ["0 DUMB BOTS", "1 DUMB BOT", "2 DUMB BOTS"])

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, scancode=81, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_selections["dumb_bots"], 1)
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_TRAINED_AI)
        self.assertEqual(app._get_current_menu_options(), ["0 TRAINED AI", "1 TRAINED AI"])

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, scancode=42, unicode="\b"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_DUMB_BOTS)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_TRAINED_AI)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, scancode=81, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_selections["trained_ai"], 1)
        self.assertEqual(app.menu_selections["opponents"], 2)
        self.assertEqual(app.menu_state, BombermanGUIApp.MENU_LEVEL)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.menu_state, BombermanGUIApp.PLAYING)
        self.assertFalse(app.in_menu)
        self.assertEqual(session.last_reset_args, (2, 2, 1))
        self.assertIn(3, app.opponent_ai_controllers)

    def test_all_three_arena_presets_selectable_and_tick_rate_synchronized(self) -> None:
        """Verify MENU_LEVEL exposes all 3 LEVEL_PRESETS and ENGINE_TICK_RATE matches C++ TICKS_PER_SECOND (30 Hz)."""
        import bomberman_engine as bme
        from gui.app import BombermanGUIApp
        from gui.engine_adapter import CppGameSession

        self.assertEqual(ENGINE_TICK_RATE, 30)
        self.assertEqual(ENGINE_TICK_RATE, bme.TICKS_PER_SECOND)

        cpp_session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES)
        app = BombermanGUIApp(session=cpp_session, start_in_menu=True)
        app.menu_state = BombermanGUIApp.MENU_LEVEL
        opts = app._get_current_menu_options()
        self.assertEqual(opts, ["CLASSIC ARENA", "OPEN BATTLEGROUND", "DENSE LABYRINTH"])

        # Select Open Battleground (index 1 -> level_id 2 -> wall_density 35)
        app.menu_selected_index = 1
        app.render_menu()
        app._advance_menu_selection()
        self.assertEqual(app.level_id, 2)
        self.assertEqual(cpp_session.wall_density, LEVEL_PRESETS[2][1])

        # Select Dense Labyrinth (index 2 -> level_id 3 -> wall_density 80)
        app.menu_state = BombermanGUIApp.MENU_LEVEL
        app.menu_selected_index = 2
        app._advance_menu_selection()
        self.assertEqual(app.level_id, 3)
        self.assertEqual(cpp_session.wall_density, LEVEL_PRESETS[3][1])

    def test_duel_ascii_renderer_uses_snapshot_entities_and_walls(self) -> None:
        """Verify scripts/duel.py render_ascii_board renders P1, P2, bombs, flames, power-ups, and walls accurately."""
        from gui.engine_adapter import CppGameSession
        from scripts.duel import render_ascii_board

        session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES, wall_density=65)
        session.seed(42)
        session.reset(num_human=1, num_bots=1, trained_ai_bots=1)
        session.step_tick(PlayerAction.PLACE_BOMB)
        p1_start = session.get_player_tactical_state(1)
        step_away = PlayerAction.LEFT if p1_start["x"] > 0 else PlayerAction.RIGHT
        session.step_tick(step_away)
        p1_info = session.get_player_tactical_state(1)
        p2_info = session.get_player_tactical_state(2)
        ascii_real = render_ascii_board(session, p1_info, p2_info, tick=2)
        self.assertIn("P1", ascii_real)
        self.assertIn("P2", ascii_real)
        self.assertIn("@@", ascii_real, "Active bomb from snapshot must appear as @@")
        self.assertIn("██", ascii_real, "Solid wall must appear as ██")
        self.assertIn("▒▒", ascii_real, "Breakable wall must appear as ▒▒")

        mock_session = MockGameSession()
        ascii_mock = render_ascii_board(
            mock_session,
            {"is_alive": 1, "x": 0, "y": 0, "avail_bombs": 1},
            {"is_alive": 0, "x": 12, "y": 12, "avail_bombs": 0},
            tick=42,
        )
        self.assertIn("**", ascii_mock, "Active flame from snapshot must appear as **")
        self.assertIn("H ", ascii_mock, "Power-up from snapshot must appear by type_char")

    def test_player2_controls_and_non_conflicting_hotkeys(self) -> None:
        """Verify Player 2 WASD + E controls move P2 and place bombs without triggering restart or AI toggle."""
        from gui.app import BombermanGUIApp
        from gui.engine_adapter import CppGameSession

        session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES)
        app = BombermanGUIApp(session=session, start_in_menu=False)
        app.menu_selections["humans"] = 2
        app.menu_selections["dumb_bots"] = 1
        app.menu_selections["trained_ai"] = 1
        app.start_game()

        snap0 = session.get_snapshot(0.0)
        p2_start = (snap0.players[2].grid_x, snap0.players[2].grid_y)
        self.assertFalse(snap0.players[2].is_bot)
        self.assertTrue(snap0.players[3].is_trained_ai)
        self.assertTrue(snap0.players[4].is_bot and not snap0.players[4].is_trained_ai)

        app._step_single_tick()
        ticks_before_e = session.tick_count
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=ord("\u05e7"), scancode=8, unicode="\u05e7"))
        app.handle_events()
        app._step_single_tick()
        pygame.event.post(pygame.event.Event(pygame.KEYUP, key=ord("\u05e7"), scancode=8, unicode="\u05e7"))
        app.handle_events()

        self.assertEqual(session.tick_count, ticks_before_e + 1)
        snap_bomb = session.get_snapshot(0.0)
        p2_bombs = [b for b in snap_bomb.bombs if b.owner_id == 2]
        self.assertEqual(len(p2_bombs), 1)

        moved = False
        for key, scancode, uni in (
            (pygame.K_w, 26, "w"),
            (pygame.K_s, 22, "s"),
            (pygame.K_a, 4, "a"),
            (pygame.K_d, 7, "d"),
        ):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, scancode=scancode, unicode=uni))
            app.handle_events()
            app._step_single_tick()
            pygame.event.post(pygame.event.Event(pygame.KEYUP, key=key, scancode=scancode, unicode=uni))
            app.handle_events()
            p2_now = session.get_snapshot(0.0).players[2]
            if (p2_now.grid_x, p2_now.grid_y) != p2_start:
                moved = True
                break
        self.assertTrue(moved)
        self.assertFalse(app.ai_mode)

    def test_esc_never_closes_application_and_navigates_cleanly(self) -> None:
        """Verify pressing or holding ESC in gameplay and root menu never closes the application."""
        from gui.app import BombermanGUIApp

        session = MockGameSession()
        app = BombermanGUIApp(session=session, start_in_menu=False)
        self.assertEqual(app.menu_state, BombermanGUIApp.PLAYING)

        for _ in range(15):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, scancode=41, unicode="\x1b"))
            self.assertTrue(app.handle_events())
            self.assertEqual(app.menu_state, BombermanGUIApp.MENU_HUMANS)

        for expected_state in (
            BombermanGUIApp.MENU_DUMB_BOTS,
            BombermanGUIApp.MENU_TRAINED_AI,
            BombermanGUIApp.MENU_LEVEL,
        ):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, scancode=40, unicode="\r"))
            self.assertTrue(app.handle_events())
            self.assertEqual(app.menu_state, expected_state)

        for expected_back_state in (
            BombermanGUIApp.MENU_TRAINED_AI,
            BombermanGUIApp.MENU_DUMB_BOTS,
            BombermanGUIApp.MENU_HUMANS,
            BombermanGUIApp.MENU_HUMANS,
        ):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, scancode=41, unicode="\x1b"))
            self.assertTrue(app.handle_events())
            self.assertEqual(app.menu_state, expected_back_state)

    def test_static_window_caption_and_lazy_model_loading(self) -> None:
        """Verify window caption remains static across frames and missing models are not repeatedly loaded."""
        from gui.app import BombermanGUIApp

        PPOAgentController.reset_model_cache()
        session = MockGameSession()
        with patch.object(PPOAgentController, "_find_existing_model_path", return_value=None) as mock_find:
            app = BombermanGUIApp(session=session, start_in_menu=True)
            self.assertEqual(mock_find.call_count, 0)

            initial_caption = pygame.display.get_caption()[0]
            self.assertEqual(initial_caption, BombermanGUIApp.WINDOW_CAPTION)

            app.render_menu()
            self.assertEqual(pygame.display.get_caption()[0], initial_caption)

            app.menu_selections["humans"] = 1
            app.menu_selections["dumb_bots"] = 1
            app.menu_selections["trained_ai"] = 2
            app.start_game()
            self.assertEqual(mock_find.call_count, 1)
            app._reset_session()
            self.assertEqual(mock_find.call_count, 1)

            snap = app.session.get_snapshot(0.0)
            app.render(snap)
            self.assertEqual(pygame.display.get_caption()[0], initial_caption)

    def test_static_board_cache_invalidation_on_wall_and_sudden_death_changes(self) -> None:
        """Verify BoardRenderer reuses cached board surface and updates immediately when walls change."""
        session = MockGameSession()
        assets = AssetManager()
        board_renderer = BoardRenderer(assets)
        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))

        snap1 = session.get_snapshot(0.0)
        self.assertEqual(snap1.board[0][2], 2)
        board_renderer.render(surface, snap1)
        cached_state_1 = board_renderer._cached_board_state
        px = HUD_WIDTH + 2 * TILE_SIZE + TILE_SIZE // 2
        py = 0 * TILE_SIZE + TILE_SIZE // 2
        color_with_barrel = surface.get_at((px, py))

        board_renderer.render(surface, snap1)
        self.assertIs(board_renderer._cached_board_state, cached_state_1)

        snap2 = session.get_snapshot(0.0)
        snap2.board[0][2] = 0
        board_renderer.render(surface, snap2)
        self.assertNotEqual(board_renderer._cached_board_state, cached_state_1)
        color_after_destroyed = surface.get_at((px, py))
        self.assertNotEqual(color_with_barrel, color_after_destroyed)

        snap3 = session.get_snapshot(0.0)
        snap3.board[0][2] = 1
        board_renderer.render(surface, snap3)
        color_after_sudden_death = surface.get_at((px, py))
        self.assertNotEqual(color_after_destroyed, color_after_sudden_death)

    def test_all_opponent_configurations_and_bounded_text_caches(self) -> None:
        """Verify all opponent setups (Humans only, DumbBots, Trained AI, Mixed) and bounded LRU text caches."""
        from gui.app import BombermanGUIApp
        from gui.engine_adapter import CppGameSession

        session = CppGameSession(BOARD_WIDTH_TILES, BOARD_HEIGHT_TILES)
        app = BombermanGUIApp(session=session, start_in_menu=True)

        configs = [
            (2, 0, 0),
            (1, 3, 0),
            (1, 0, 3),
            (1, 1, 2),
            (2, 1, 1),
        ]
        for humans, dumb_bots, trained_ai in configs:
            app.menu_selections["humans"] = humans
            app.menu_selections["dumb_bots"] = dumb_bots
            app.menu_selections["trained_ai"] = trained_ai
            app.start_game()
            self.assertEqual(len(app.opponent_ai_controllers), trained_ai)
            for _ in range(5):
                app._step_single_tick()
            snap = app.session.get_snapshot(0.5)
            app.render(snap)

        for i in range(app.hud_renderer.MAX_TEXT_CACHE_SIZE + 50):
            app.hud_renderer._render_text_cached(app.hud_renderer.font_small, f"label_{i}", (200, 200, 200))
        self.assertLessEqual(len(app.hud_renderer._text_cache), app.hud_renderer.MAX_TEXT_CACHE_SIZE)

    def test_live_speed_controls_loading_spinner_and_batched_multi_ai_inference(self) -> None:
        """Verify -/+ speed presets, animated level loading spinner, model name formatting, and single-pass batched AI inference."""
        import torch as th
        from gui.app import BombermanGUIApp
        from gui.config import DEFAULT_GUI_SIM_SPEED, SIM_SPEED_PRESETS

        # 1. Model display name formatting
        self.assertEqual(
            PPOAgentController._format_model_name(Path("models/v14_tactical_selfplay_1500k/best/best_model.zip")),
            "v14_tactical_selfplay_1500k",
        )

        # 2. Walk-speed scale presets (-/+) keep sim_speed == 1.0 and Blue cheats (F6/F7/F8/F9) route via IGameSession
        session = MockGameSession()
        app = BombermanGUIApp(session=session, start_in_menu=False)
        self.assertEqual(app.sim_speed, 1.0)
        self.assertEqual(app.player_move_speed_scale, DEFAULT_GUI_SIM_SPEED)
        self.assertEqual(session.walk_speed_scale, DEFAULT_GUI_SIM_SPEED)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS, scancode=46, unicode="+"))
        self.assertTrue(app.handle_events())
        self.assertEqual(app.player_move_speed_scale, 1.0)
        self.assertEqual(session.walk_speed_scale, 1.0)
        self.assertEqual(app.sim_speed, 1.0)

        for expected_spd in (0.8, 0.7, 0.6, SIM_SPEED_PRESETS[0]):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS, scancode=45, unicode="-"))
            self.assertTrue(app.handle_events())
            self.assertEqual(app.player_move_speed_scale, expected_spd)
            self.assertEqual(session.walk_speed_scale, expected_spd)

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F6, scancode=0, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F7, scancode=0, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F9, scancode=0, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F9, scancode=0, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F8, scancode=0, unicode=""))
        self.assertTrue(app.handle_events())
        self.assertEqual(session.cheat_lives_added, 1)
        self.assertTrue(session.cheat_god_mode)
        self.assertEqual(session.cheat_speed_offset, 1)

        # 3. Animated loading spinner on MENU_LEVEL renders cleanly and cancels on ESC
        app.menu_state = BombermanGUIApp.MENU_LEVEL
        app._pending_start_game = True
        for phase in (0, 12, 24):
            app._loading_frame = phase
            app.render_menu()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, scancode=41, unicode="\x1b"))
        self.assertTrue(app.handle_events())
        self.assertFalse(app._pending_start_game)

        # 4. Batched multi-AI inference calls policy.get_distribution ONCE for 3 AIs and skips predict_values for opponents
        class _DummyDist:
            def __init__(self, batch_size: int) -> None:
                self.distribution = type("D", (), {"probs": th.full((batch_size, 6), 1.0 / 6.0)})()

        class _DummyPolicy:
            def __init__(self) -> None:
                self.dist_calls = []
                self.val_calls = 0

            def get_distribution(self, obs_tensor, action_masks=None):
                self.dist_calls.append(tuple(obs_tensor.shape))
                return _DummyDist(obs_tensor.shape[0])

            def predict_values(self, obs_tensor):
                self.val_calls += 1
                return th.zeros((obs_tensor.shape[0], 1))

        class _DummyModel:
            def __init__(self) -> None:
                self.policy = _DummyPolicy()
                self.observation_space = type("S", (), {"shape": (17, 13, 15)})()

        dummy_model = _DummyModel()
        ctrls = [
            PPOAgentController(player_id=pid, shared_model=dummy_model, expected_channels=17, compute_value=False)
            for pid in (2, 3, 4)
        ]
        actions = PPOAgentController.get_actions_batched(ctrls, session)
        self.assertEqual(set(actions.keys()), {2, 3, 4})
        self.assertEqual(dummy_model.policy.dist_calls, [(3, 17, 13, 15)])
        self.assertEqual(dummy_model.policy.val_calls, 0)

    def test_default_duel_paths_and_missing_model_graceful_fallback(self) -> None:
        """Verify default duel model paths resolve cleanly and missing checkpoints fall back to BFS."""
        from gui.app import BombermanGUIApp
        from gui.config import DEFAULT_DUEL_P1_REL, resolve_default_duel_p2_path

        session = MockGameSession()
        app = BombermanGUIApp(session=session, start_in_menu=True)
        self.assertEqual(app.p1_model_path, DEFAULT_DUEL_P1_REL)
        self.assertIn(
            app.p2_model_path,
            (
                DEFAULT_DUEL_P1_REL,
                "models/v14_tactical_selfplay_1500k/best/best_model.zip",
            ),
        )

        # Simulate clean clone without untracked legacy PPO checkpoints
        with patch.object(Path, "is_file", return_value=False):
            self.assertEqual(resolve_default_duel_p2_path(), DEFAULT_DUEL_P1_REL)

        # Missing explicit model falls back cleanly to BFS without raising
        missing_ctrl = PPOAgentController(player_id=1, model_path="models/does_not_exist.azbin")
        self.assertIsNone(missing_ctrl.model)
        self.assertIsNone(missing_ctrl.azbin_path)
        self.assertEqual(missing_ctrl.model_display_name, "BFS Fallback")

        # Tracked AlphaZero champion is discovered and initialized cleanly
        champ_path = Path(DEFAULT_DUEL_P1_REL)
        if champ_path.is_file():
            az_ctrl = PPOAgentController(player_id=1, model_path=DEFAULT_DUEL_P1_REL)
            self.assertTrue(az_ctrl.is_alphazero)
            self.assertEqual(az_ctrl.azbin_path, DEFAULT_DUEL_P1_REL)


if __name__ == "__main__":
    unittest.main()
