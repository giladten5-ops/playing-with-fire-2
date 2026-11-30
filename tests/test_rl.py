import sys
import unittest
from pathlib import Path
import numpy as np
import bomberman_engine as bme

from rl.bomberman_env import BombermanEnv, _register_legacy_pickle_aliases
from rl.rl_utils import (
    apply_tactical_shield,
    compute_action_mask,
    compute_bfs_features,
    infer_mask_mode,
)


class TestRLPipeline(unittest.TestCase):
    """Reinforcement Learning environment, PBRS, masking, and C++/Python BFS parity tests."""

    def test_infer_mask_mode_and_root_module_hygiene(self) -> None:
        """Verify mask mode inference for 17ch vs 19ch/12ch models, legacy pickle aliases, and no stale root shadows."""
        self.assertEqual(infer_mask_mode(17), "clean")
        self.assertEqual(infer_mask_mode(19), "legacy")
        self.assertEqual(infer_mask_mode(12), "legacy")

        _register_legacy_pickle_aliases()
        self.assertIn("bomberman_env", sys.modules)
        self.assertIn("rl_utils", sys.modules)

        root_dir = Path(__file__).resolve().parent.parent
        self.assertFalse((root_dir / "bomberman_env.py").exists(), "Stale root bomberman_env.py must not exist")
        self.assertFalse((root_dir / "rl_utils.py").exists(), "Stale root rl_utils.py must not exist")

    def test_malformed_bfs_buffer_raises_value_error_without_crash(self) -> None:
        """Verify malformed NumPy shapes raise ValueError cleanly in both C++ and pure-Python compute_bfs_features."""
        p_dict = {"is_alive": 1, "x": 1, "y": 1, "has_ring": 0, "has_hammer": 0, "bomb_radius": 2, "avail_bombs": 1}
        bad_arrays = [
            np.zeros((195,), dtype=np.float32),
            np.zeros((13, 15), dtype=np.float32),
            np.zeros((4, 13, 15), dtype=np.float32),
            np.zeros((17, 0, 15), dtype=np.float32),
        ]
        for bad in bad_arrays:
            with self.assertRaises(ValueError):
                compute_bfs_features(bad, p_dict, use_cpp=True)
            with self.assertRaises(ValueError):
                compute_bfs_features(bad, p_dict, use_cpp=False)

    def test_cpp_vs_python_bfs_features_parity_and_dead_player_schema(self) -> None:
        """Verify C++ TacticalAnalyzer and pure-Python compute_bfs_features produce identical outputs across diverse states."""
        # 1. Dead / out-of-bounds player schema parity (all 23 keys present)
        obs_empty = np.zeros((17, 13, 15), dtype=np.float32)
        dead_state = {"is_alive": 0, "x": -1, "y": -1}
        r_cpp, b_cpp, phi_cpp, a_cpp = compute_bfs_features(obs_empty, dead_state, use_cpp=True)
        r_py, b_py, phi_py, a_py = compute_bfs_features(obs_empty, dead_state, use_cpp=False)
        self.assertEqual(set(a_cpp.keys()), set(a_py.keys()))
        self.assertIn("pos", a_cpp)
        self.assertIn("enemy_in_zoning_range", a_cpp)
        self.assertIn("safe_transit_moves", a_cpp)
        self.assertEqual(a_cpp, a_py)
        self.assertEqual(phi_cpp, phi_py)
        np.testing.assert_allclose(r_cpp, r_py, atol=1e-6)
        np.testing.assert_allclose(b_cpp, b_py, atol=1e-6)

        # 2. Seeded live mid-match parity across 10 varied arena snapshots (bombs, flames, Hammer, Ring, Sudden Death)
        for seed in range(1, 11):
            game = bme.Game(15, 13)
            game.seed(1000 + seed)
            game.reset(bme.ClassicLevel(4, 15, 13, 55), 1, 3)
            if seed % 2 == 0:
                game.givePlayerPowerUp(1, "H")
            if seed % 3 == 0:
                game.givePlayerPowerUp(1, "R")
                game.givePlayerPowerUp(1, "S")
            for t in range(35 + seed * 4):
                cmd = bme.Command.PLACE_BOMB if t == 32 else bme.Command.NONE
                game.step(1, cmd)
                if game.isGameOver():
                    break

            base_obs = np.asarray(game.getState(1), dtype=np.float32)
            pinfo = game.getPlayerInfo(1)
            rc, bc, phic, ac = compute_bfs_features(base_obs, pinfo, 15, 13, use_cpp=True)
            rp, bp, phip, ap = compute_bfs_features(base_obs, pinfo, 15, 13, use_cpp=False)

            np.testing.assert_allclose(rc, rp, atol=1e-5, err_msg=f"reach_map mismatch on seed {seed}")
            np.testing.assert_allclose(bc, bp, atol=1e-5, err_msg=f"bomb_map mismatch on seed {seed}")
            self.assertAlmostEqual(float(phic), float(phip), places=5, msg=f"phi mismatch on seed {seed}")
            self.assertEqual(set(ac.keys()), set(ap.keys()))
            for k in ac:
                self.assertEqual(ac[k], ap[k], f"analysis[{k!r}] mismatch on seed {seed}: C++={ac[k]} vs Py={ap[k]}")

    def test_stage1_and_stage2_engine_and_rl_mechanics_alignment(self) -> None:
        """Verify Hammer walk-into bomb push, priority over Ring, PLACE_BOMB semantics, sliding danger, Sudden Death danger, and cooldown stepping."""
        game = bme.Game(13, 13)
        game.clearBoard()
        game.addPlayer(2, 2, 1, False)
        game.addPlayer(10, 10, 2, False)
        game.givePlayerPowerUp(1, "H")
        game.givePlayerPowerUp(1, "R")
        game.givePlayerPowerUp(1, "B")
        game.addBomb(3, 2, 60, 2, 2)

        pinfo = game.getPlayerInfo(1)
        self.assertTrue(pinfo.hasHammer and pinfo.hasRing)
        base_obs = np.asarray(game.getState(1), dtype=np.float32).reshape(-1, 13, 13)
        _, _, _, analysis = compute_bfs_features(base_obs, pinfo, 13, 13)
        self.assertIn(4, analysis["push_actions"])
        self.assertIn(4, analysis["valid_moves"])

        res_place = game.step(1, bme.Command.PLACE_BOMB)
        self.assertTrue(res_place.bombPlaced)
        self.assertFalse(res_place.bombPushed)
        bombs_after_place = {(b.x, b.y): b for b in game.getBombs()}
        self.assertIn((2, 2), bombs_after_place)
        self.assertFalse(bombs_after_place[(3, 2)].isSliding)

        res_push = game.step(1, bme.Command.RIGHT)
        self.assertTrue(res_push.bombPushed)
        p_after = game.getPlayerInfo(1)
        self.assertEqual((p_after.x, p_after.y), (2, 2))

        state_sliding = np.asarray(game.getState(1), dtype=np.float32).reshape(-1, 13, 13)
        self.assertGreater(state_sliding[3, 2, 6], 0.0)
        self.assertEqual(state_sliding[2, 2, 8], 0.0)

        game.setSuddenDeathTimer(10)
        state_sd = np.asarray(game.getState(1), dtype=np.float32).reshape(-1, 13, 13)
        self.assertGreater(state_sd[3, 0, 0], 0.5)

        game_hit = bme.Game(13, 13)
        game_hit.clearBoard()
        game_hit.addPlayer(1, 1, 1, False)
        game_hit.addPlayer(5, 5, 2, False)
        game_hit.addBomb(4, 5, 1, 2, 1)
        res_hit = game_hit.step(1, bme.Command.NONE)
        self.assertEqual(res_hit.enemiesHit, 1)
        self.assertEqual(res_hit.enemiesKilled, 0)
        self.assertAlmostEqual(res_hit.reward, 6.0 - 0.003, places=3)

        env = BombermanEnv(num_bots=1, wall_density=0)
        env.reset(seed=123)
        env.game.clearBoard()
        env.game.addPlayer(1, 1, 1, False)
        env.game.addPlayer(11, 11, 2, False)
        env._cached_analysis = None

        env.step(4)
        self.assertEqual(env.ep_stats["ticks"], 6)
        env.game.givePlayerPowerUp(1, "S")
        env.game.givePlayerPowerUp(1, "S")
        env._cached_analysis = None
        env.step(4)
        self.assertEqual(env.ep_stats["ticks"], 6 + 4)

        fresh_game = bme.Game(13, 13)
        self.assertEqual(fresh_game.getSuddenDeathTimer(), 2400)
        fresh_game.clearBoard()
        self.assertEqual(fresh_game.getSuddenDeathTimer(), 2400)

        env_shield = BombermanEnv(num_bots=1, wall_density=0, tactical_shield=True)
        env_shield.reset(seed=99)
        env_shield.game.clearBoard()
        env_shield.game.setSolidWall(1, 0, True)
        env_shield.game.addPlayer(1, 1, 1, False)
        env_shield.game.addPlayer(11, 11, 2, False)
        env_shield._cached_analysis = None
        _, _, _, _, _ = env_shield.step(1)
        self.assertEqual(env_shield.ep_stats["shield_interventions"], 1)

    def test_observation_17ch_and_19ch_powerup_and_engagement_features(self) -> None:
        """Verify 17-channel C++ power-up distinction, 19-channel legacy mode, and enemy hunt priority."""
        ai_game = bme.Game(15, 13)
        ai_game.clearBoard()
        ai_game.addPlayer(1, 1, 1, False)
        ai_game.addPlayer(13, 11, 2, False)
        ai_game.addPowerUp(2, 1, "L")
        ai_game.addPowerUp(3, 1, "S")
        ai_game.addPowerUp(4, 1, "B")
        ai_game.addPowerUp(5, 1, "H")
        ai_game.addPowerUp(6, 1, "R")
        ai_game.givePlayerPowerUp(1, "L")
        ai_game.givePlayerPowerUp(1, "S")

        state17 = np.asarray(ai_game.getState(1), dtype=np.float32)
        self.assertEqual(state17.shape, (17, 13, 15))
        self.assertEqual(state17[10, 1, 2], 1.0)
        self.assertEqual(state17[11, 1, 3], 1.0)
        self.assertEqual(state17[12, 1, 4], 1.0)
        self.assertEqual(state17[13, 1, 5], 1.0)
        self.assertEqual(state17[14, 1, 6], 1.0)
        self.assertAlmostEqual(float(state17[15, 0, 0]), 0.3, places=5)
        self.assertAlmostEqual(float(state17[16, 0, 0]), 0.5, places=5)

        ai_game.clearBoard()
        ai_game.addPlayer(1, 1, 1, False)
        ai_game.addPlayer(13, 11, 2, False)
        ai_game.givePlayerPowerUp(1, "H")
        ai_game.addPowerUp(2, 1, "H")
        ai_game.addPowerUp(4, 1, "L")
        state_dup = np.asarray(ai_game.getState(1), dtype=np.float32)
        _, _, _, dup_analysis = compute_bfs_features(state_dup, ai_game.getPlayerInfo(1), 15, 13)
        self.assertEqual(dup_analysis["hunt_action"], 4)

        env = BombermanEnv(num_bots=1, wall_density=0)
        obs, _ = env.reset(seed=7)
        self.assertEqual(obs.shape, (17, 13, 15))
        self.assertEqual(env.observation_space.shape, (17, 13, 15))

        env_legacy = BombermanEnv(num_bots=1, wall_density=0, use_bfs_channels=True, mask_mode="legacy")
        obs_legacy, _ = env_legacy.reset(seed=7)
        self.assertEqual(obs_legacy.shape, (19, 13, 15))

        ai_game.clearBoard()
        ai_game.addPlayer(5, 5, 1, False)
        ai_game.addPlayer(8, 5, 2, False)
        ai_game.addBreakableWall(2, 5)
        state_agg = np.asarray(ai_game.getState(1), dtype=np.float32)
        _, _, _, agg_analysis = compute_bfs_features(state_agg, ai_game.getPlayerInfo(1), 15, 13)
        self.assertEqual(agg_analysis["hunt_action"], 4)

    def test_reward_attribution_and_worst_case_losing_bounds(self) -> None:
        """Verify exact reward attribution, unified RewardWeights accounting, and worst-case losing trajectory bounds."""
        game = bme.Game(15, 13)
        game.clearBoard()
        game.addPlayer(1, 3, 1, False)
        game.addPlayer(5, 5, 2, False)
        game.addPlayer(13, 11, 3, False)

        game.addBreakableWall(3, 1)
        game.addBomb(2, 1, 1, 2, 1)
        res_wall = game.step(1, bme.Command.NONE)
        self.assertEqual(res_wall.wallsDestroyed, 1)
        self.assertAlmostEqual(res_wall.reward, 0.20 - 0.003, places=4)
        res_after = game.step(1, bme.Command.NONE)
        self.assertEqual(res_after.wallsDestroyed, 0)
        self.assertAlmostEqual(res_after.reward, -0.003, places=4)

        for hit_idx in range(3):
            game.addBomb(4, 5, 1, 2, 1)
            res_h = game.step(1, bme.Command.NONE)
            self.assertEqual(res_h.enemiesHit, 1)
            if hit_idx < 2:
                self.assertEqual(res_h.enemiesKilled, 0)
                self.assertAlmostEqual(res_h.reward, 6.0 - 0.003, places=4)
                for _ in range(62):
                    game.step(1, bme.Command.NONE)
            else:
                self.assertEqual(res_h.enemiesKilled, 1)
                self.assertAlmostEqual(res_h.reward, 6.0 + 12.0 - 0.003, places=4)

        game.clearBoard()
        game.addPlayer(5, 5, 1, False)
        game.addPlayer(13, 11, 2, False)
        total_self_loss = 0.0
        for self_hit_idx in range(3):
            game.addBomb(6, 5, 1, 2, 2)
            res_s = game.step(1, bme.Command.NONE)
            self.assertEqual(res_s.livesLost, 1)
            total_self_loss += res_s.reward + 0.003
            if self_hit_idx < 2:
                self.assertFalse(res_s.died)
                self.assertAlmostEqual(res_s.reward, -6.0 - 0.003, places=4)
                for _ in range(62):
                    game.step(1, bme.Command.NONE)
            else:
                self.assertTrue(res_s.died)
                self.assertAlmostEqual(res_s.reward, -6.0 - 72.0 - 0.003, places=4)
        self.assertAlmostEqual(total_self_loss, -90.0, places=3)

        # Verify timeout invariance AND exact sum(step_rewards) == sum(ep_stats["rew_*"])
        for lives_to_lose in (0, 1, 2):
            env = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=140, sudden_death_ticks=5000, tactical_shield=False)
            env.reset(seed=10 + lives_to_lose)
            env.game.clearBoard()
            env.game.addPlayer(1, 1, 1, False)
            env.game.addPlayer(13, 11, 2, False)
            env._cached_analysis = None
            cum_reward = 0.0
            for _ in range(lives_to_lose):
                env.game.addBomb(2, 1, 1, 2, 2)
                _, r, _, _, _ = env.step(0)
                cum_reward += r
                while env.game.getPlayerInfo(1).invincibilityTimer > 0:
                    _, r, _, _, _ = env.step(0)
                    cum_reward += r
            term = False
            while not term:
                _, r, term, trunc, info = env.step(0)
                cum_reward += r
                self.assertFalse(trunc)
            self.assertTrue(info["match_timeout"])
            self.assertEqual(env.ep_stats["lives_lost"], lives_to_lose)
            self.assertAlmostEqual(env.ep_stats["rew_combat"] + env.ep_stats["rew_term"], -90.0, places=4)
            breakdown_sum = sum(
                env.ep_stats[k]
                for k in ("rew_term", "rew_combat", "rew_prog", "rew_tact", "rew_pbrs", "rew_time", "rew_stagnation")
            )
            self.assertAlmostEqual(cum_reward, breakdown_sum, places=9)

        def compute_loss_return(hits: int, kills: int, walls: int, pus: int, ticks: int) -> float:
            return hits * 6.0 + kills * 12.0 + walls * 0.20 + pus * 0.80 - 90.0 - 0.003 * ticks

        self.assertLess(compute_loss_return(2, 0, 25, 5, 1800), 0.0)
        self.assertLess(compute_loss_return(5, 1, 25, 5, 2400), 0.0)
        self.assertLess(compute_loss_return(8, 2, 25, 5, 3000), 0.0)

    def test_standard_pbrs_telescoping_and_terminal_invariants(self) -> None:
        """Verify exact discounted PBRS telescoping identity across ordinary paths, closed loops, enemy deaths, and terminal states."""
        gamma = 0.995
        env = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=3600, sudden_death_ticks=5000, gamma=gamma)
        env.reset(seed=7)
        env.game.clearBoard()
        env.game.addPlayer(2, 2, 1, False)
        env.game.addPlayer(10, 10, 2, False)
        base0 = np.asarray(env.game.getState(1), dtype=np.float32).reshape(-1, 13, 15)
        _, _, phi0, a0 = env._compute_bfs_features(base0)
        env._cached_potential = phi0
        env._cached_analysis = a0

        loop_actions = [4, 2, 3, 1]
        discounted_sum = 0.0
        for t, act in enumerate(loop_actions):
            _, _, term, trunc, info = env.step(act)
            self.assertFalse(term or trunc)
            discounted_sum += (gamma ** t) * info["pbrs_reward"]
        phi_end = env._cached_potential
        self.assertAlmostEqual(phi_end, phi0, places=6)
        expected_cycle = ((gamma ** len(loop_actions)) - 1.0) * phi0
        self.assertAlmostEqual(discounted_sum, expected_cycle, places=6)

        env.reset(seed=8)
        env.game.clearBoard()
        env.game.addPlayer(2, 2, 1, False)
        env.game.addPlayer(4, 2, 2, False)
        env.game.addPlayer(12, 10, 3, False)
        for _ in range(2):
            env.game.addBomb(5, 2, 1, 2, 1)
            env.game.step(1, env.action_mapping[0])
            for _ in range(62):
                env.game.step(1, env.action_mapping[0])
        base_pre = np.asarray(env.game.getState(1), dtype=np.float32).reshape(-1, 13, 15)
        _, _, phi_pre, a_pre = env._compute_bfs_features(base_pre)
        env._cached_potential = phi_pre
        env._cached_analysis = a_pre
        env.game.addBomb(5, 2, 1, 2, 1)
        _, _, term_kill, _, info_kill = env.step(0)
        self.assertFalse(term_kill)
        self.assertAlmostEqual(
            info_kill["pbrs_reward"],
            gamma * info_kill["phi_next"] - info_kill["phi_prev"],
            places=6,
        )

        env_to = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=40, sudden_death_ticks=5000, gamma=gamma)
        env_to.reset(seed=9)
        env_to.game.clearBoard()
        env_to.game.addPlayer(2, 2, 1, False)
        env_to.game.addPlayer(10, 10, 2, False)
        base_t0 = np.asarray(env_to.game.getState(1), dtype=np.float32).reshape(-1, 13, 15)
        _, _, phi_t0, a_t0 = env_to._compute_bfs_features(base_t0)
        env_to._cached_potential = phi_t0
        env_to._cached_analysis = a_t0

        disc_sum_to = 0.0
        t_idx = 0
        term = False
        while not term:
            _, _, term, trunc, info = env_to.step(0)
            disc_sum_to += (gamma ** t_idx) * info["pbrs_reward"]
            t_idx += 1
        self.assertTrue(term and not trunc)
        self.assertEqual(info["phi_next"], 0.0)
        self.assertAlmostEqual(disc_sum_to, -phi_t0, places=6)

        env_win = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=500, sudden_death_ticks=5000, gamma=gamma)
        env_win.reset(seed=10)
        env_win.game.clearBoard()
        env_win.game.addPlayer(2, 2, 1, False)
        env_win.game.addPlayer(6, 2, 2, False)
        for _ in range(2):
            env_win.game.addBomb(7, 2, 1, 2, 1)
            env_win.game.step(1, env_win.action_mapping[0])
            for _ in range(62):
                env_win.game.step(1, env_win.action_mapping[0])
        base_w0 = np.asarray(env_win.game.getState(1), dtype=np.float32).reshape(-1, 13, 15)
        _, _, phi_w0, a_w0 = env_win._compute_bfs_features(base_w0)
        env_win._cached_potential = phi_w0
        env_win._cached_analysis = a_w0
        env_win.game.addBomb(7, 2, 1, 2, 1)
        _, _, term_w, trunc_w, info_w = env_win.step(0)
        self.assertTrue(term_w and not trunc_w)
        self.assertEqual(info_w["phi_next"], 0.0)
        self.assertAlmostEqual(info_w["pbrs_reward"], -phi_w0, places=6)

    def test_hypothetical_bomb_blast_ray_and_chain_escape_timing(self) -> None:
        """Verify fuse-aware escape moves, distance-r crate targets, L-corner suicide blocking, and chained hypothetical bomb timing."""
        game = bme.Game(15, 13)
        game.clearBoard()
        for x in range(15):
            game.setSolidWall(x, 0, True)
            game.setSolidWall(x, 12, True)
        for y in range(13):
            game.setSolidWall(0, y, True)
            game.setSolidWall(14, y, True)
        game.setSolidWall(2, 2, True)
        game.addBreakableWall(3, 1)
        game.addBreakableWall(1, 3)
        game.addPlayer(1, 1, 1, False)
        game.addPlayer(13, 11, 2, False)

        st_corner = np.asarray(game.getState(1), dtype=np.float32)
        _, _, _, an_corner = compute_bfs_features(st_corner, game.getPlayerInfo(1), 15, 13)
        self.assertFalse(an_corner["safe_escape_from_here"])
        self.assertFalse(bool(compute_action_mask(an_corner, mode="clean")[5]))

        game.clearBoard()
        for x in range(15):
            game.setSolidWall(x, 0, True)
            game.setSolidWall(x, 12, True)
        for y in range(13):
            game.setSolidWall(0, y, True)
            game.setSolidWall(14, y, True)
        game.setSolidWall(2, 2, True)
        game.addBreakableWall(4, 1)
        game.addPlayer(2, 1, 1, False)
        game.addPlayer(13, 11, 2, False)
        st_r2 = np.asarray(game.getState(1), dtype=np.float32)
        _, _, _, an_r2 = compute_bfs_features(st_r2, game.getPlayerInfo(1), 15, 13)
        self.assertTrue(an_r2["safe_escape_from_here"])
        self.assertGreaterEqual(an_r2["bomb_targets_here"], 1)
        self.assertTrue(bool(compute_action_mask(an_r2, mode="clean")[5]))

        game.clearBoard()
        for x in range(3, 11):
            game.setSolidWall(x, 4, True)
            game.setSolidWall(x, 6, True)
        game.setSolidWall(9, 4, False)
        game.addPlayer(6, 5, 1, False)
        game.addPlayer(13, 11, 2, False)
        game.addBomb(4, 5, 10, 2, 2)
        st_chain = np.asarray(game.getState(1), dtype=np.float32)
        _, _, _, an_chain = compute_bfs_features(st_chain, game.getPlayerInfo(1), 15, 13)
        self.assertFalse(an_chain["safe_escape_from_here"])

        game.clearBoard()
        game.setSolidWall(5, 4, True)
        game.setSolidWall(4, 5, True)
        game.setSolidWall(6, 4, True)
        game.setSolidWall(7, 4, True)
        game.setSolidWall(6, 6, True)
        game.setSolidWall(7, 6, True)
        game.addPlayer(5, 5, 1, False)
        game.addPlayer(13, 11, 2, False)
        game.addBomb(5, 5, 12, 2, 1)
        st_esc = np.asarray(game.getState(1), dtype=np.float32)
        _, _, _, an_esc = compute_bfs_features(st_esc, game.getPlayerInfo(1), 15, 13)
        mask_esc = compute_action_mask(an_esc, mode="clean")
        self.assertIn(2, an_esc["safe_escape_moves"])
        self.assertNotIn(4, an_esc["safe_escape_moves"])
        self.assertTrue(bool(mask_esc[2]))
        self.assertFalse(bool(mask_esc[4]))

        game.step(1, bme.Command.DOWN)
        for _ in range(5):
            game.step(1, bme.Command.NONE)
        game.step(1, bme.Command.LEFT)
        for _ in range(10):
            game.step(1, bme.Command.NONE)
        p_surv = game.getPlayerInfo(1)
        self.assertTrue(p_surv.isAlive and p_surv.lives == 3)

    def test_tick_budget_clamping_and_tick_proportional_penalties(self) -> None:
        """Verify max_match_ticks exact clamping (zero overshoot), uniform tick-proportional time tax, and stagnation window."""
        totals = []
        for action_seq in ([0], [4, 3]):
            env = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=120, sudden_death_ticks=5000, tactical_shield=False)
            env.reset(seed=21)
            env.game.clearBoard()
            env.game.addPlayer(5, 5, 1, False)
            env.game.addPlayer(13, 11, 2, False)
            env._cached_analysis = None
            idx = 0
            term = False
            while not term:
                _, _, term, trunc, _ = env.step(action_seq[idx % len(action_seq)])
                idx += 1
                self.assertFalse(trunc)
            self.assertEqual(env.ep_stats["ticks"], 120)
            self.assertAlmostEqual(env.ep_stats["rew_time"], -0.003 * 120, places=5)
            totals.append(env.ep_stats["rew_stagnation"])
        self.assertLess(totals[0], 0.0)
        self.assertLess(totals[1], 0.0)

        env_def = BombermanEnv(num_bots=1, wall_density=0, max_match_ticks=200, sudden_death_ticks=5000, tactical_shield=False)
        env_def.reset(seed=22)
        env_def.game.clearBoard()
        env_def.game.addPlayer(5, 5, 1, False)
        env_def.game.addPlayer(13, 11, 2, False)
        env_def.game.addBomb(7, 5, 85, 2, 2)
        env_def._cached_analysis = None
        for _ in range(18):
            env_def.step(0)
        self.assertEqual(env_def.ep_stats["rew_stagnation"], 0.0)

    def test_opponent_skill_tiers_and_zero_self_suicide(self) -> None:
        """Verify Tier 0 DumbBot (1 HP, 12-tick enemy lookahead) avoids self-suicide and curriculum progresses cleanly."""
        game = bme.Game(15, 13)
        game.clearBoard()
        game.addPlayer(1, 1, 1, False)
        game.addPlayer(7, 6, 2, True)
        game.setPlayerLives(2, 1)
        game.setBotEnemyBombLookahead(2, 12)
        self.assertEqual(game.getPlayerInfo(2).lives, 1)

        game.addBomb(7, 6, 89, 2, 2)
        game.step(1, bme.Command.NONE)
        b_after_own = game.getPlayerInfo(2)
        self.assertNotEqual((b_after_own.x, b_after_own.y), (7, 6))

        bme.seed_rng(42)
        match = bme.Game(15, 13)
        match.reset(bme.ClassicLevel(4, 15, 13, 65), 1, 3)
        for pid in (2, 3, 4):
            match.setPlayerLives(pid, 1)
            match.setBotEnemyBombLookahead(pid, 12)
        for _ in range(240):
            match.update(bme.Command.NONE)
        alive_t0 = sum(1 for pid in (2, 3, 4) if match.getPlayerInfo(pid).isAlive)
        self.assertEqual(alive_t0, 3)

        env_s0 = BombermanEnv(curriculum_slot=0, worker_target_steps=1000)
        env_s0.reset(seed=5)
        self.assertEqual(env_s0.game.getPlayerInfo(1).lives, 3)
        self.assertEqual(env_s0.game.getPlayerInfo(2).lives, 1)

        env_s2 = BombermanEnv(curriculum_slot=2, worker_target_steps=1000)
        env_s2.reset(seed=5)
        self.assertEqual(env_s2.game.getPlayerInfo(2).lives, 2)

        env_s0._worker_steps_completed = 500
        env_s0.reset(seed=6)
        self.assertEqual(env_s0.game.getPlayerInfo(2).lives, 1)
        env_s2._worker_steps_completed = 500
        env_s2.reset(seed=6)
        self.assertEqual(env_s2.game.getPlayerInfo(2).lives, 2)

        env_s0._worker_steps_completed = 800
        env_s0.reset(seed=7)
        self.assertEqual(env_s0.game.getPlayerInfo(2).lives, 2)
        env_s2._worker_steps_completed = 800
        env_s2.reset(seed=7)
        self.assertEqual(env_s2.game.getPlayerInfo(2).lives, 3)

        env_eval = BombermanEnv(num_bots=2, wall_density=55, randomize_curriculum=False)
        env_eval.reset(seed=8)
        self.assertEqual(env_eval.game.getPlayerInfo(2).lives, 3)

    def test_clean_mask_tactical_unlocks_transit_and_zoning_bombs(self) -> None:
        """Verify fuse-safe transit across fresh blast rays, off-axis zoning bombs, and chain double-bombs while blocking imminent blasts/suicide."""
        g = bme.Game(15, 13)
        g.clearBoard()
        g.addPlayer(4, 5, 1, False)
        g.addPlayer(12, 10, 2, False)
        g.addBomb(7, 5, 80, 2, 2)
        state_fresh = np.asarray(g.getState(1), dtype=np.float32)
        _, _, _, an_fresh = compute_bfs_features(state_fresh, g.getPlayerInfo(1), 15, 13)
        mask_fresh = compute_action_mask(an_fresh, mode="clean")
        self.assertFalse(bool(an_fresh["in_danger"]))
        self.assertIn(4, an_fresh["safe_transit_moves"])
        self.assertTrue(bool(mask_fresh[4]))
        self.assertFalse(bool(mask_fresh[5]))

        g2 = bme.Game(15, 13)
        g2.clearBoard()
        g2.addPlayer(4, 5, 1, False)
        g2.addPlayer(12, 10, 2, False)
        g2.addBomb(7, 5, 10, 2, 2)
        state_imm = np.asarray(g2.getState(1), dtype=np.float32)
        _, _, _, an_imm = compute_bfs_features(state_imm, g2.getPlayerInfo(1), 15, 13)
        mask_imm = compute_action_mask(an_imm, mode="clean")
        self.assertFalse(bool(an_imm["in_danger"]))
        self.assertNotIn(4, an_imm["safe_transit_moves"])
        self.assertFalse(bool(mask_imm[4]))

        g3 = bme.Game(15, 13)
        g3.clearBoard()
        g3.addPlayer(5, 5, 1, False)
        g3.addPlayer(7, 6, 2, False)
        state_zone = np.asarray(g3.getState(1), dtype=np.float32)
        _, _, _, an_zone = compute_bfs_features(state_zone, g3.getPlayerInfo(1), 15, 13)
        mask_zone = compute_action_mask(an_zone, mode="clean")
        self.assertTrue(bool(an_zone["enemy_in_zoning_range"]))
        self.assertTrue(bool(mask_zone[5]))

        g4 = bme.Game(15, 13)
        g4.clearBoard()
        g4.addPlayer(6, 5, 1, False)
        g4.addPlayer(8, 6, 2, False)
        g4.addBomb(5, 5, 80, 2, 2)
        state_chain = np.asarray(g4.getState(1), dtype=np.float32)
        _, _, _, an_chain = compute_bfs_features(state_chain, g4.getPlayerInfo(1), 15, 13)
        mask_chain = compute_action_mask(an_chain, mode="clean")
        self.assertTrue(bool(an_chain["in_danger"]))
        self.assertTrue(bool(an_chain["safe_escape_from_here"]))
        self.assertTrue(bool(mask_chain[5]))

        g5 = bme.Game(15, 13)
        g5.clearBoard()
        g5.addPlayer(6, 5, 1, False)
        g5.addPlayer(8, 6, 2, False)
        g5.addBomb(5, 5, 12, 2, 2)
        g5.setSolidWall(6, 4, True)
        g5.setSolidWall(6, 6, True)
        g5.setSolidWall(7, 4, True)
        g5.setSolidWall(7, 6, True)
        g5.setSolidWall(8, 5, True)
        state_trap = np.asarray(g5.getState(1), dtype=np.float32)
        _, _, _, an_trap = compute_bfs_features(state_trap, g5.getPlayerInfo(1), 15, 13)
        mask_trap = compute_action_mask(an_trap, mode="clean")
        self.assertFalse(bool(mask_trap[5]))

    def test_pure_self_play_mode_zero_dumb_bots(self) -> None:
        """Verify pure_self_play=True spawns 100% AI opponents (zero DumbBots) across all 4 curriculum slots."""
        expected_opps = {0: [2], 1: [2], 2: [2, 3], 3: [2, 3, 4]}
        for slot, exp_ids in expected_opps.items():
            env = BombermanEnv(
                pure_self_play=True,
                curriculum_slot=slot,
                worker_target_steps=10000,
                self_play_model_path=None,
            )
            env.reset(seed=100 + slot)
            self.assertEqual(env._active_ai_opponent_ids, exp_ids)
            for pid in exp_ids:
                pinfo = env.game.getPlayerInfo(pid)
                self.assertTrue(pinfo.isAlive)
                self.assertEqual(pinfo.lives, 3)
            obs, _, _, _, _ = env.step(0)
            self.assertEqual(obs.shape, (17, 13, 15))


if __name__ == "__main__":
    unittest.main()
