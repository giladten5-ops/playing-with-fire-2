import json
import os
import tempfile
import unittest

import numpy as np
import torch as th

import bomberman_engine as bme
from gui.controllers import PPOAgentController
from gui.engine_adapter import CppGameSession
from gui.state_snapshot import PlayerAction
from rl.alphazero_net import AZNet, augment_batch_4x, export_azbin, save_az_checkpoint
from scripts.train_alphazero import RollingAZReplayBuffer, resolve_resume_state


class TestAlphaZero(unittest.TestCase):
    def test_game_clone_exact_bit_for_bit_rollout(self) -> None:
        g1 = bme.Game(15, 13)
        g1.seed(12345)
        level = bme.ClassicLevel(2, 15, 13, 60)
        g1.reset(level, 1, 1)
        g1.setSuddenDeathTimer(900)
        # Advance 10 ticks with a bomb placed so entities, bombs, and cooldowns are populated.
        g1.step(1, bme.Command.PLACE_BOMB, [])
        for _ in range(9):
            g1.step(1, bme.Command.RIGHT, [])

        g2 = g1.clone()
        self.assertEqual(g1.getBoardGrid(), g2.getBoardGrid())
        self.assertEqual(g1.getPlayerInfo(1).x, g2.getPlayerInfo(1).x)
        self.assertEqual(len(g1.getBombs()), len(g2.getBombs()))

        # Mutate g2 via 60 simulated steps and verify g1 is untouched, then verify determinism.
        g1_snap_x = g1.getPlayerInfo(1).x
        g1_snap_y = g1.getPlayerInfo(1).y
        g1_snap_bombs = len(g1.getBombs())
        for tick in range(60):
            cmd = bme.Command.DOWN if tick % 2 == 0 else bme.Command.NONE
            g2.step(1, cmd, [])

        self.assertEqual(g1.getPlayerInfo(1).x, g1_snap_x)
        self.assertEqual(g1.getPlayerInfo(1).y, g1_snap_y)
        self.assertEqual(len(g1.getBombs()), g1_snap_bombs)

        g3 = g1.clone()
        for tick in range(60):
            cmd = bme.Command.DOWN if tick % 2 == 0 else bme.Command.NONE
            g3.step(1, cmd, [])
        self.assertEqual(g2.getBoardGrid(), g3.getBoardGrid())
        self.assertEqual(g2.getPlayerInfo(1).x, g3.getPlayerInfo(1).x)
        self.assertEqual(g2.getPlayerInfo(1).y, g3.getPlayerInfo(1).y)
        self.assertEqual(g2.getPlayerInfo(2).lives, g3.getPlayerInfo(2).lives)

    def test_aznet_cpp_pytorch_exact_parity(self) -> None:
        th.manual_seed(7)
        net = AZNet()
        net.eval()
        rng = np.random.default_rng(7)

        with tempfile.TemporaryDirectory() as tmp:
            az_path = os.path.join(tmp, "test.azbin")
            export_azbin(net, az_path)
            eng = bme.AlphaZeroEngine(42)
            self.assertTrue(eng.load_model(az_path))
            self.assertTrue(eng.is_model_loaded())

            test_coords = [(0, 0), (14, 12), (0, 12), (14, 0), (6, 5), (1, 1), (-1, -1)]
            for px, py in test_coords:
                obs = rng.uniform(0.0, 1.0, size=(19, 13, 15)).astype(np.float32)
                scalars = rng.uniform(-1.0, 1.0, size=(20,)).astype(np.float32)

                with th.no_grad():
                    pt_logits, pt_val = net(
                        th.from_numpy(obs[None]),
                        th.from_numpy(scalars[None]),
                        th.tensor([px], dtype=th.long),
                        th.tensor([py], dtype=th.long),
                    )
                cpp_logits, cpp_val = eng.infer_raw(obs, scalars, px, py)

                max_logit_diff = float(np.max(np.abs(pt_logits[0].numpy() - cpp_logits)))
                val_diff = float(abs(float(pt_val[0].item()) - float(cpp_val)))
                self.assertLess(max_logit_diff, 1e-4, f"Logit mismatch at ({px},{py}): {max_logit_diff}")
                self.assertLess(val_diff, 1e-4, f"Value mismatch at ({px},{py}): {val_diff}")

    def test_4x_symmetry_augmentation_invariance(self) -> None:
        obs = th.zeros((1, 19, 13, 15), dtype=th.float32)
        obs[0, 6, 2, 3] = 1.0
        obs[0, 7, 10, 11] = 1.0
        scalars = th.tensor([[0.5] * 20], dtype=th.float32)
        px = th.tensor([3], dtype=th.long)
        py = th.tensor([2], dtype=th.long)
        # UP=0.1, DOWN=0.2, LEFT=0.3, RIGHT=0.4
        pi = th.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 0.0]], dtype=th.float32)
        z = th.tensor([0.75], dtype=th.float32)

        a_obs, a_sc, a_px, a_py, a_pi, a_z = augment_batch_4x(obs, scalars, px, py, pi, z)
        self.assertEqual(tuple(a_obs.shape), (4, 19, 13, 15))
        self.assertEqual(a_px.tolist(), [3, 11, 3, 11])
        self.assertEqual(a_py.tolist(), [2, 2, 10, 10])
        self.assertAlmostEqual(float(a_obs[1, 6, 2, 11]), 1.0)
        self.assertAlmostEqual(float(a_obs[2, 6, 10, 3]), 1.0)
        self.assertAlmostEqual(float(a_obs[3, 6, 10, 11]), 1.0)
        # H-flip swaps LEFT<->RIGHT (0.3 <-> 0.4)
        self.assertAlmostEqual(float(a_pi[1, 3]), 0.4)
        self.assertAlmostEqual(float(a_pi[1, 4]), 0.3)
        # V-flip swaps UP<->DOWN (0.1 <-> 0.2)
        self.assertAlmostEqual(float(a_pi[2, 1]), 0.2)
        self.assertAlmostEqual(float(a_pi[2, 2]), 0.1)
        # 180-rot swaps both
        self.assertAlmostEqual(float(a_pi[3, 1]), 0.2)
        self.assertAlmostEqual(float(a_pi[3, 3]), 0.4)
        self.assertTrue(th.allclose(a_z, th.full((4,), 0.75)))

    def test_alphazero_mcts_zero_suicide_and_trapping(self) -> None:
        game = bme.Game(15, 13)
        game.clearBoard()
        for y in range(13):
            for x in range(15):
                if x >= 5 or y >= 5 or ((x % 2 == 1) and (y % 2 == 1)):
                    game.setSolidWall(x, y, True)
        # Tight 5x5 room: P1 (3 HP) chases 1-HP immobile enemy in bottom corner.
        game.addPlayer(0, 0, 1, False)
        game.addPlayer(4, 4, 2, False)
        game.setPlayerLives(2, 1)
        game.givePlayerPowerUp(1, "B")
        game.givePlayerPowerUp(1, "L")

        eng = bme.AlphaZeroEngine(42)
        recent = []
        enemy_killed = False
        for _ in range(250):
            if game.isGameOver():
                enemy_killed = (game.getWinnerId() == 1)
                break
            p = game.getPlayerInfo(1)
            if p.cooldown <= 1:
                sr = eng.search(game, 1, 48, 1.5, 0.0, 0.0, 0.0, False, recent[-6:], 14)
                recent.append((p.x, p.y))
                act = int(sr["action"])
                cmd = [
                    bme.Command.NONE, bme.Command.UP, bme.Command.DOWN,
                    bme.Command.LEFT, bme.Command.RIGHT, bme.Command.PLACE_BOMB,
                ][act]
                res = game.step(1, cmd, [])
                if res.enemiesKilled > 0:
                    enemy_killed = True
                self.assertEqual(res.selfHits, 0, "MCTS agent should never self-hit in trivial trap room")
            else:
                game.step(1, bme.Command.NONE, [])

        self.assertTrue(enemy_killed, "AlphaZero MCTS should trap & kill the enemy quickly")
        self.assertTrue(game.getPlayerInfo(1).isAlive)

    def test_alphazero_gui_controller_and_multithreaded_selfplay(self) -> None:
        net = AZNet()
        net.eval()
        with tempfile.TemporaryDirectory() as tmp:
            az_path = os.path.join(tmp, "gui_test.azbin")
            export_azbin(net, az_path)

            session = CppGameSession(wall_density=55)
            session.seed(99)
            session.reset(num_human=1, num_bots=1, trained_ai_bots=1)
            ctrl = PPOAgentController(player_id=1, model_path=az_path, temperature=0.0)
            self.assertTrue(ctrl.is_alphazero)
            self.assertTrue(ctrl.is_model_ready())

            act = ctrl.get_action(session)
            self.assertIsInstance(act, PlayerAction)
            dbg = ctrl.get_debug_snapshot()
            self.assertIsNotNone(dbg)
            self.assertIsNotNone(dbg.action_probs)
            self.assertEqual(len(dbg.action_probs), 6)
            self.assertFalse(dbg.shield_intervened)

            batch = bme.generate_alphazero_games(
                model_path=az_path,
                num_games=4,
                simulations=16,
                nn_policy_weight=0.5,
                nn_value_weight=0.5,
                num_threads=4,
                seed=77,
            )
            self.assertEqual(int(batch["num_games"]), 4)
            n = int(batch["num_samples"])
            self.assertGreater(n, 20)
            self.assertEqual(tuple(batch["obs"].shape), (n, 19, 13, 15))
            self.assertEqual(tuple(batch["scalars"].shape), (n, 20))
            self.assertEqual(tuple(batch["pi"].shape), (n, 6))
            self.assertEqual(tuple(batch["z"].shape), (n,))
            self.assertTrue(np.all(np.isfinite(batch["scalars"])))
            self.assertTrue(np.all(np.isfinite(batch["pi"])))
            self.assertTrue(np.all(np.isfinite(batch["z"])))

    def test_replay_buffer_persistence_and_resume_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Buffer save/load round-trip & max_size trimming
            rng = np.random.default_rng(7)
            buf = RollingAZReplayBuffer(max_size=12)
            fake_batch = {
                "num_samples": 10,
                "obs": rng.integers(0, 256, size=(10, 19, 13, 15), dtype=np.uint8),
                "scalars": rng.normal(size=(10, 20)).astype(np.float32),
                "px": rng.integers(0, 15, size=(10,), dtype=np.int32),
                "py": rng.integers(0, 13, size=(10,), dtype=np.int32),
                "pi": np.full((10, 6), 1.0 / 6.0, dtype=np.float32),
                "z": rng.uniform(-1.0, 1.0, size=(10,)).astype(np.float32),
            }
            buf.add_batch(fake_batch, rng)
            buf_path = os.path.join(tmp, "replay_buffer.npz")
            buf.save(buf_path)
            self.assertTrue(os.path.isfile(buf_path))

            buf_loaded = RollingAZReplayBuffer(max_size=12)
            self.assertTrue(buf_loaded.load(buf_path, rng))
            self.assertEqual(len(buf_loaded), 10)
            self.assertTrue(np.array_equal(buf.obs, buf_loaded.obs))
            self.assertTrue(np.allclose(buf.scalars, buf_loaded.scalars))
            self.assertTrue(np.allclose(buf.z, buf_loaded.z))

            buf_trimmed = RollingAZReplayBuffer(max_size=4)
            self.assertTrue(buf_trimmed.load(buf_path, rng))
            self.assertEqual(len(buf_trimmed), 4)
            self.assertFalse(buf_trimmed.load(os.path.join(tmp, "missing.npz"), rng))

            # 2. Auto-resume vs fresh vs missing error
            with self.assertRaises(ValueError):
                resolve_resume_state(tmp, resume_flag=True, fresh_flag=False)
            with self.assertRaises(ValueError):
                resolve_resume_state(tmp, resume_flag=True, fresh_flag=True)

            should_res, start_it, _, _ = resolve_resume_state(tmp, resume_flag=False, fresh_flag=False)
            self.assertFalse(should_res)
            self.assertEqual(start_it, 1)

            net = AZNet()
            champ_pt = os.path.join(tmp, "champion.pt")
            champ_bin = os.path.join(tmp, "champion.azbin")
            save_az_checkpoint(net, champ_pt, champ_bin, {"iteration": 5})
            hist = [
                {"iteration": 4, "promoted": True, "bot_eval": {"w_12": 5, "w_ffa": 0, "l_def": 0}},
                {"iteration": 5, "promoted": True, "bot_eval": {"w_12": 6, "w_ffa": 1, "l_def": 0}},
            ]
            with open(os.path.join(tmp, "training_history.json"), "w", encoding="utf-8") as f:
                json.dump(hist, f)

            should_res, start_it, loaded_hist, last_eval = resolve_resume_state(tmp, False, False)
            self.assertTrue(should_res)
            self.assertEqual(start_it, 6)
            self.assertEqual(len(loaded_hist), 2)
            self.assertEqual(last_eval["w_12"], 6)

            should_res_fresh, start_fresh, _, _ = resolve_resume_state(tmp, False, True)
            self.assertFalse(should_res_fresh)
            self.assertEqual(start_fresh, 1)


if __name__ == "__main__":
    unittest.main()
