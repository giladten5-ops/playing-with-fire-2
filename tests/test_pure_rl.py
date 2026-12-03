"""Pure-RL pipeline tests: raw 16-channel observation, exact attribution telemetry,
event-only rewards, explicit checkpoint metadata, and mask/shield-free inference."""

import hashlib
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import bomberman_engine as bme

import rl.bomberman_env as be
from rl.bomberman_env import (
    PURE_RL_REWARD_WEIGHTS,
    BombermanEnv,
    EgoCNN,
    load_ppo_checkpoint,
    load_ppo_checkpoint_with_metadata,
    pure_benchmark_seed,
)
from rl.checkpoint_meta import (
    META_ENTRY_NAME,
    embed_metadata_in_zip,
    read_checkpoint_metadata,
    save_ppo_with_metadata,
    write_run_manifest,
)
from rl.pure_training import (
    aggregate_episode_metrics,
    build_pure_metadata,
    check_gate,
    default_pure_hyperparameters,
    pure_policy_kwargs,
    run_pure_episodes,
)
from rl.rl_utils import EGO_SIZE, RAW_STATE_CHANNELS, format_obs, to_ego_crop

ROOT = Path(__file__).resolve().parent.parent
LEGACY_V14 = ROOT / "models" / "v14_tactical_selfplay_1500k" / "best" / "best_model.zip"
GUI_DEFAULT = ROOT / "models" / "v3_best" / "best_model.zip"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _step_until(game, ticks, pid=1):
    totals = dict(selfHits=0, selfKilled=0, bombsDetonated=0, bombsSelfDamaged=0,
                  suddenDeathHits=0, suddenDeathKilled=0)
    for _ in range(ticks):
        r = game.step(pid, bme.Command.NONE)
        for k in totals:
            totals[k] += int(getattr(r, k))
        if r.isDone:
            break
    return totals


def _fresh_duel():
    g = bme.Game(15, 13)
    g.clearBoard()
    g.addPlayer(1, 1, 1)
    g.addPlayer(13, 11, 2)
    return g


class TestPureEngineContract(unittest.TestCase):
    """Phase 1: C++ raw observation and exact attribution counters."""

    def test_raw_state_layout_and_no_tactical_leakage(self) -> None:
        self.assertEqual(bme.RAW_STATE_CHANNELS, 16)
        self.assertEqual(RAW_STATE_CHANNELS, 16)
        g = _fresh_duel()
        g.addBomb(5, 5, 45, 3, 2)
        for i, pu in enumerate(("L", "S", "B", "H", "R")):
            g.addPowerUp(8 + i, 9, pu)
        obs = np.asarray(g.getRawState(1))
        self.assertEqual(obs.shape, (16, 13, 15))
        self.assertEqual(obs.dtype, np.float32)

        # Bomb: only its own tile is marked; no blast-ray projection anywhere.
        self.assertEqual(int(np.count_nonzero(obs[2])), 1)
        self.assertAlmostEqual(float(obs[2, 5, 5]), 1.0 - 45.0 / 95.0, places=5)
        self.assertEqual(int(np.count_nonzero(obs[3])), 0, "no flames yet")
        # Typed power-ups land in channels 8..12, one each.
        for ch, x in zip(range(8, 13), range(8, 13)):
            self.assertEqual(float(obs[ch, 9, x]), 1.0)
            self.assertEqual(int(np.count_nonzero(obs[ch])), 1)
        # Self / enemy planes
        self.assertEqual(float(obs[4, 1, 1]), 1.0)
        self.assertEqual(float(obs[5, 11, 13]), 1.0)
        # Broadcast planes: avail bombs 1/10, radius 2/10, speed 0, SD clock full
        self.assertTrue(np.allclose(obs[6], 0.1))
        self.assertTrue(np.allclose(obs[13], 0.2))
        self.assertTrue(np.allclose(obs[14], 0.0))
        self.assertTrue(np.allclose(obs[15], 1.0))
        g.setSuddenDeathTimer(1200)
        self.assertTrue(np.allclose(np.asarray(g.getRawState(1))[15], 0.5))

    def test_raw_bomb_fuse_is_monotonic_without_chain_propagation(self) -> None:
        g = _fresh_duel()
        # Two bombs in line: the short fuse would chain the long one; raw obs must not reveal that.
        g.addBomb(5, 5, 10, 3, 2)
        g.addBomb(7, 5, 80, 3, 2)
        obs = np.asarray(g.getRawState(1))
        self.assertAlmostEqual(float(obs[2, 5, 7]), 1.0 - 80.0 / 95.0, places=5)
        prev = -1.0
        g2 = _fresh_duel()
        g2.addBomb(5, 5, 90, 2, 2)
        for _ in range(89):
            val = float(np.asarray(g2.getRawState(1))[2, 5, 5])
            self.assertGreater(val, prev)
            prev = val
            g2.step(1, bme.Command.NONE)

    def test_self_hit_attribution_direct_and_own_chain(self) -> None:
        g = _fresh_duel()
        g.step(1, bme.Command.PLACE_BOMB)
        t = _step_until(g, 100)
        self.assertEqual((t["selfHits"], t["selfKilled"]), (1, 0))
        self.assertEqual((t["bombsDetonated"], t["bombsSelfDamaged"]), (1, 1))
        self.assertEqual(g.getPlayerInfo(1).lives, 2)

        # Own bomb A chains own bomb B, B's blast hits the owner: 2 detonations, 1 self-damaging bomb.
        g = _fresh_duel()
        g.addBomb(2, 1, 90, 2, 1)
        g.addBomb(4, 1, 2, 2, 1)
        t = _step_until(g, 80)
        self.assertEqual(t["selfHits"], 1)
        self.assertEqual((t["bombsDetonated"], t["bombsSelfDamaged"]), (2, 1))

    def test_enemy_triggered_chain_is_not_a_self_hit(self) -> None:
        g = _fresh_duel()
        g.addBomb(2, 1, 90, 2, 1)   # P1's bomb next to P1
        g.addBomb(4, 1, 2, 2, 2)    # P2's bomb triggers it early
        t = _step_until(g, 10)
        self.assertEqual(g.getPlayerInfo(1).lives, 2, "P1 is still damaged")
        self.assertEqual((t["selfHits"], t["selfKilled"]), (0, 0), "credit belongs to P2")
        self.assertEqual((t["bombsDetonated"], t["bombsSelfDamaged"]), (0, 0))

    def test_sudden_death_damage_is_attributed_separately(self) -> None:
        g = bme.Game(15, 13)
        g.clearBoard()
        g.addPlayer(0, 0, 1)
        g.addPlayer(14, 12, 2)
        g.setSuddenDeathTimer(1)
        t = _step_until(g, 3000)
        self.assertEqual(t["suddenDeathHits"], 3)
        self.assertEqual(t["suddenDeathKilled"], 1)
        self.assertEqual(t["selfHits"], 0)

    def test_bombs_self_damaged_never_exceeds_detonated(self) -> None:
        env = BombermanEnv(pure_rl=True, pure_curriculum_stage=0, max_steps=4000)
        rng = np.random.default_rng(7)
        for ep in range(6):
            env.reset(seed=1000 + ep)
            while True:
                _, _, term, trunc, info = env.step(int(rng.integers(0, 6)))
                if term or trunc:
                    m = info["episode_metrics"]
                    self.assertGreaterEqual(m["bombs_self_damaged"], 0)
                    self.assertLessEqual(m["bombs_self_damaged"], m["bombs_detonated"])
                    self.assertLessEqual(m["move_blocked"], m["move_attempts"])
                    break

    def test_move_blocked_only_counts_off_cooldown_attempts(self) -> None:
        g = _fresh_duel()
        g.setSolidWall(0, 1, True)
        r = g.step(1, bme.Command.LEFT)
        self.assertTrue(r.moveAttemptedOffCooldown)
        self.assertTrue(r.moveBlocked)
        r = g.step(1, bme.Command.RIGHT)
        self.assertTrue(r.moveAttemptedOffCooldown)
        self.assertFalse(r.moveBlocked)
        self.assertTrue(r.moved)
        r = g.step(1, bme.Command.RIGHT)  # on movement cooldown: not an attempt, not a block
        self.assertFalse(r.moveAttemptedOffCooldown)
        self.assertFalse(r.moveBlocked)


class _FakeGame:
    """Scripted engine stand-in to verify reward arithmetic tick by tick."""

    def __init__(self, total_ticks: int, outcome: str, events: dict):
        self.total_ticks = total_ticks
        self.outcome = outcome
        self.events = events
        self.tick = 0
        self.alive = True

    def step(self, pid, cmd, extra=None):
        self.tick += 1
        ev = self.events.get(self.tick, {})
        final = self.tick == self.total_ticks and self.outcome in ("win", "death")
        died = final and self.outcome == "death"
        if died:
            self.alive = False
        return SimpleNamespace(
            isDone=final, won=final and self.outcome == "win", died=died,
            moved=False, bombPlaced=False, bombPushed=False,
            wallsDestroyed=ev.get("walls", 0), enemiesHit=ev.get("hits", 0),
            enemiesKilled=ev.get("kills", 0), powerUpsCollected=ev.get("pus", 0),
            livesLost=ev.get("lives", 0),
            selfHits=0, selfKilled=0, suddenDeathHits=0, suddenDeathKilled=0,
            bombsDetonated=0, bombsSelfDamaged=0,
            moveAttemptedOffCooldown=False, moveBlocked=False,
        )

    def getPlayerInfo(self, pid):
        return SimpleNamespace(isAlive=self.alive, cooldown=0, x=1, y=1)

    def getRawState(self, pid):
        return np.zeros((16, 13, 15), dtype=np.float32)


class TestPureEnvironment(unittest.TestCase):
    """Phase 2: pure environment, rewards, and zero tactical assistance."""

    def test_pure_env_never_calls_bfs_shield_or_mask(self) -> None:
        guards = [
            mock.patch.object(be, name, side_effect=AssertionError(f"{name} called in pure RL"))
            for name in ("compute_bfs_features", "apply_tactical_shield", "compute_action_mask",
                         "choose_bfs_fallback_action")
        ]
        for g in guards:
            g.start()
        try:
            for stage in (0, 1, 2, 3):
                env = BombermanEnv(pure_rl=True, pure_curriculum_stage=stage, max_steps=4000, shaping_scale=1.0)
                self.assertFalse(env.tactical_shield)
                self.assertEqual(env.observation_space.shape, (16, EGO_SIZE, EGO_SIZE))
                obs, _ = env.reset(seed=stage)
                self.assertEqual(obs.shape, (16, EGO_SIZE, EGO_SIZE))
                self.assertTrue(np.all(env.action_masks()))
                rng = np.random.default_rng(stage)
                for _ in range(60):
                    obs, _, term, trunc, _ = env.step(int(rng.integers(0, 6)))
                    self.assertEqual(obs.shape, (16, EGO_SIZE, EGO_SIZE))
                    if term or trunc:
                        break
                self.assertEqual(env.ep_stats["rew_pbrs"], 0.0)
                self.assertEqual(env.ep_stats["rew_tact"], 0.0)
                self.assertEqual(env.ep_stats["rew_stagnation"], 0.0)
        finally:
            for g in guards:
                g.stop()

    def test_format_obs_refuses_16_channels(self) -> None:
        base = np.zeros((17, 13, 15), dtype=np.float32)
        with self.assertRaises(ValueError):
            format_obs(base, base[0], base[0], expected_channels=16)

    def test_pure_reward_weights_are_event_only(self) -> None:
        w = PURE_RL_REWARD_WEIGHTS
        for name in ("wasted_push", "shield_danger_pen", "shield_move_pen",
                     "invalid_move_unshielded", "stagnation_per_tick"):
            self.assertEqual(getattr(w, name), 0.0)
        self.assertEqual(BombermanEnv(pure_rl=True).reward_weights, w)

    def _run_script(self, total_ticks, outcome, events):
        env = BombermanEnv(pure_rl=True, max_steps=100000, max_match_ticks=3600)
        env.reset(seed=0)
        env.game = _FakeGame(total_ticks, outcome, events)
        env._active_ai_opponent_ids = []
        env._episode_max_ticks = 3600
        total = 0.0
        while True:
            _, r, term, trunc, info = env.step(0)
            total += r
            if term or trunc:
                return total, info["episode_metrics"]

    def test_reward_arithmetic_matches_plan_table(self) -> None:
        walls10 = {i: {"walls": 1} for i in range(10, 110, 10)}
        combat = {300: {"hits": 1}, 500: {"hits": 1}, 700: {"hits": 1, "kills": 1}, 150: {"pus": 1}, 160: {"pus": 1}}
        win_events = {**walls10, **combat}
        cases = [
            ("win_0hp", 900, "win", win_events, 3.235),
            ("win_2hp", 900, "win", {**win_events, 200: {"lives": 1}, 400: {"lives": 1}}, 3.035),
            ("death", 600, "death",
             {10: {"walls": 1}, 20: {"walls": 1}, 30: {"walls": 1}, 40: {"walls": 1}, 50: {"walls": 1},
              100: {"hits": 1}, 200: {"lives": 1}, 400: {"lives": 1}, 600: {"lives": 1}}, -0.37),
            ("suicide", 300, "death",
             {10: {"walls": 1}, 20: {"walls": 1}, 30: {"walls": 1},
              100: {"lives": 1}, 200: {"lives": 1}, 300: {"lives": 1}}, -0.63),
            ("timeout_0", 3600, "timeout", {}, -1.32),
            ("timeout_1", 3600, "timeout", {100: {"lives": 1}}, -1.32),
            ("timeout_2", 3600, "timeout", {100: {"lives": 1}, 900: {"lives": 1}}, -1.32),
        ]
        for name, ticks, outcome, events, expected in cases:
            with self.subTest(name):
                total, m = self._run_script(ticks, outcome, events)
                self.assertEqual(m["ticks"], ticks)
                self.assertAlmostEqual(total, expected, places=4)

    def test_benchmark_suites_are_deterministic(self) -> None:
        for suite in ("B0_DUMMY", "B0_ROOM", "B0", "B1", "B2"):
            a = BombermanEnv(pure_rl=True, pure_benchmark=suite)
            b = BombermanEnv(pure_rl=True, pure_benchmark=suite)
            oa, ia = a.reset(seed=pure_benchmark_seed(3))
            ob, ib = b.reset(seed=pure_benchmark_seed(3))
            self.assertTrue(np.array_equal(oa, ob))
            self.assertEqual(ia["num_opponents"], {"B0_DUMMY": 1, "B0_ROOM": 1, "B0": 1, "B1": 1, "B2": 3}[suite])

    def test_ego_crop_centering_and_oob_padding(self) -> None:
        raw = np.zeros((16, 13, 15), dtype=np.float32)
        raw[4, 0, 0] = 1.0  # self at corner (0, 0)
        raw[5, 0, 2] = 0.75  # enemy 2 tiles right at (2, 0)
        raw[15, :, :] = 0.5  # broadcast SD clock
        crop = to_ego_crop(raw, px=0, py=0)
        self.assertEqual(crop.shape, (16, 13, 13))
        self.assertEqual(float(crop[4, 6, 6]), 1.0, "Agent must sit at exact center (6, 6)")
        self.assertEqual(float(crop[5, 6, 8]), 0.75, "Enemy 2 tiles right must map to (6, 8)")
        self.assertEqual(float(crop[0, 5, 6]), 1.0, "Out-of-bounds must pad as solid wall (Ch 0)")
        self.assertEqual(float(crop[0, 6, 5]), 1.0, "Out-of-bounds left must pad as solid wall")
        self.assertEqual(float(crop[0, 6, 7]), 0.0, "In-bounds empty tile must not be solid")
        self.assertTrue(np.allclose(crop[15], 0.5), "Broadcast planes must remain uniform across crop")

    def test_stage0_room_geometry_and_sd_range(self) -> None:
        env = BombermanEnv(pure_rl=True, pure_curriculum_stage=0)
        spawns = set()
        sd_clocks = set()
        for seed in range(25):
            obs, _ = env.reset(seed=seed)
            sd_clocks.add(round(float(obs[15, 0, 0]), 4))
            p1 = env.game.getPlayerInfo(1)
            p2 = env.game.getPlayerInfo(2)
            self.assertTrue(p1.isAlive and p2.isAlive)
            self.assertEqual(p2.lives, 1)
            spawns.add((p1.x, p1y := p1.y))
            grid = np.asarray(env.game.getBoardGrid())
            # Find non-solid interior bounding box via free/breakable tiles + interior pillars.
            # Exactly 49 tiles belong to the 7x7 room; at least 36 are empty/breakable (49 - 9 pillars,
            # minus at most a few pillars) -> check exact non-solid tiles avoid outer border outside 7x7.
            non_solid = np.argwhere(grid != 1)
            ys, xs = non_solid[:, 0], non_solid[:, 1]
            self.assertLessEqual(int(xs.max() - xs.min()), 6)
            self.assertLessEqual(int(ys.max() - ys.min()), 6)
            # Every odd-odd coordinate must still be solid.
            for y in range(1, 13, 2):
                for x in range(1, 15, 2):
                    self.assertEqual(int(grid[y, x]), 1)
            # Neither player starts boxed in: each spawn has 2 free orthogonal neighbors inside room.
            for px, py in ((p1.x, p1y), (p2.x, p2.y)):
                free_nbrs = sum(
                    0 <= px + dx < 15 and 0 <= py + dy < 13 and int(grid[py + dy, px + dx]) == 0
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                )
                self.assertEqual(free_nbrs, 2)
        self.assertGreater(len(spawns), 3, "Stage 0 room offset/corners must randomize across seeds")
        self.assertIn(1.0, sd_clocks, "Stage 0 must include sd_ticks=2400 (Ch 15 == 1.0) matching GUI")

    def test_metric_aggregation_and_gates(self) -> None:
        eps = [
            dict(won=1.0, survived=1.0, suicided=0.0, bombs_detonated=4, bombs_self_damaged=1,
                 move_attempts=10, move_blocked=1, bombs_placed=5, kills=1),
            dict(won=0.0, survived=0.0, suicided=1.0, bombs_detonated=0, bombs_self_damaged=0,
                 move_attempts=10, move_blocked=1, bombs_placed=3, kills=0),
        ]
        m = aggregate_episode_metrics(eps)
        self.assertAlmostEqual(m["win_rate"], 0.5)
        self.assertAlmostEqual(m["suicide_rate"], 0.5)
        self.assertAlmostEqual(m["bomb_self_escape_rate"], 0.75)
        self.assertAlmostEqual(m["obstacle_block_rate"], 0.10)
        gate = check_gate("B0", m)
        failed = [c["metric"] for c in gate["checks"] if not c["passed"]]
        self.assertFalse(gate["passed"])
        self.assertEqual(failed, ["suicide_rate"], "50% suicide must fail the 25% B0 limit; all else passes")
        none_bombs = aggregate_episode_metrics([dict(bombs_detonated=0)])
        self.assertTrue(np.isnan(none_bombs["bomb_self_escape_rate"]))
        self.assertFalse(check_gate("B0", none_bombs)["passed"])


class TestPureCheckpoints(unittest.TestCase):
    """Phase 3: standard PPO training smoke, metadata round-trip, legacy compatibility, GUI inference."""

    @classmethod
    def setUpClass(cls) -> None:
        import torch as th
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv

        th.set_num_threads(1)
        cls.gui_default_sha = _sha256(GUI_DEFAULT) if GUI_DEFAULT.is_file() else None
        cls.tmp = tempfile.TemporaryDirectory()
        venv = DummyVecEnv([lambda: BombermanEnv(pure_rl=True, pure_curriculum_stage=0, max_steps=4000)])
        cls.model = PPO("CnnPolicy", venv, policy_kwargs=pure_policy_kwargs(128, share_features_extractor=False, ego_obs=True),
                        n_steps=64, batch_size=64, n_epochs=1, seed=0, device="cpu", verbose=0)
        cls.model.learn(total_timesteps=128)
        cls.run_dir = Path(cls.tmp.name) / "pure_rl" / "unit_run"
        cls.meta = build_pure_metadata(0, default_pure_hyperparameters(), "unit_run")
        write_run_manifest(cls.run_dir, cls.meta)
        cls.ckpt = save_ppo_with_metadata(cls.model, cls.run_dir / "best" / "best_model.zip", cls.meta)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_architecture_matches_plan(self) -> None:
        from stable_baselines3.common.policies import ActorCriticCnnPolicy

        self.assertIsInstance(self.model.policy, ActorCriticCnnPolicy)
        self.assertIsInstance(self.model.policy.features_extractor, EgoCNN)
        self.assertFalse(self.model.policy.share_features_extractor)
        self.assertEqual(self.model.observation_space.shape, (16, 13, 13))
        self.assertEqual(sum(p.numel() for p in self.model.policy.parameters()), 469383)

    def test_metadata_round_trip_and_standard_ppo_loading(self) -> None:
        from stable_baselines3 import PPO
        from sb3_contrib import MaskablePPO

        with zipfile.ZipFile(self.ckpt) as zf:
            self.assertIn(META_ENTRY_NAME, zf.namelist())
        model, meta = load_ppo_checkpoint_with_metadata(self.ckpt)
        self.assertTrue(meta.pure_rl)
        self.assertTrue(meta.is_ego_obs)
        self.assertEqual(meta.source, "embedded")
        self.assertEqual(meta.algorithm, "PPO")
        self.assertEqual(meta.obs_shape, [16, 13, 13])
        self.assertFalse(meta.action_masking or meta.tactical_shield or meta.pbrs)
        self.assertIsInstance(model, PPO)
        self.assertNotIsInstance(model, MaskablePPO)
        self.assertTrue(model.bomberman_metadata.pure_rl)
        self.assertEqual(load_ppo_checkpoint(self.ckpt)[1], 16)

        single, _ = model.predict(np.zeros((16, 13, 13), np.float32), deterministic=True)
        batch, _ = model.predict(np.zeros((3, 16, 13, 13), np.float32), deterministic=True)
        self.assertEqual(np.asarray(single).shape, ())
        self.assertEqual(np.asarray(batch).shape, (3,))

        # Re-embedding replaces the entry instead of duplicating it.
        embed_metadata_in_zip(self.ckpt, self.meta)
        with zipfile.ZipFile(self.ckpt) as zf:
            self.assertEqual(zf.namelist().count(META_ENTRY_NAME), 1)

    def test_run_manifest_fallback_for_unstamped_checkpoints(self) -> None:
        raw_path = self.run_dir / "checkpoints" / "raw_ckpt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(raw_path))
        meta = read_checkpoint_metadata(str(raw_path) + ".zip")
        self.assertTrue(meta.pure_rl)
        self.assertEqual(meta.source, "run_manifest")

    def test_legacy_checkpoint_loads_without_metadata(self) -> None:
        if not LEGACY_V14.is_file():
            self.skipTest("v14 checkpoint not present")
        before = _sha256(LEGACY_V14)
        model, meta = load_ppo_checkpoint_with_metadata(LEGACY_V14)
        self.assertFalse(meta.pure_rl)
        self.assertEqual(meta.source, "legacy_inferred")
        self.assertEqual(meta.algorithm, "MaskablePPO")
        self.assertTrue(meta.action_masking)
        self.assertEqual(_sha256(LEGACY_V14), before, "legacy checkpoint must be untouched")

    def test_pure_benchmark_episode_runs_with_plain_predict(self) -> None:
        eps = run_pure_episodes(self.model, 1, deterministic=True, suite="B0")
        self.assertEqual(len(eps), 1)
        self.assertIn("bomb_self_escape_rate", eps[0])

    def test_gui_controller_uses_plain_predict_on_raw_obs(self) -> None:
        import gui.controllers as gc
        from gui.controllers import PPOAgentController
        from gui.engine_adapter import CppGameSession

        guards = [
            mock.patch.object(gc, name, side_effect=AssertionError(f"{name} called for pure RL"))
            for name in ("compute_bfs_features", "apply_tactical_shield", "compute_action_mask",
                         "choose_bfs_fallback_action")
        ]
        for g in guards:
            g.start()
        try:
            lead = PPOAgentController(player_id=2, model_path=str(self.ckpt), temperature=0.0)
            self.assertTrue(lead.is_pure_rl)
            self.assertIn("[pure]", lead.model_display_name)
            followers = [
                PPOAgentController(player_id=pid, shared_model=lead.model,
                                   expected_channels=lead.expected_channels, compute_value=False,
                                   temperature=0.0)
                for pid in (3, 4)
            ]
            self.assertTrue(all(c.is_pure_rl for c in followers))
            session = CppGameSession()
            calls = []
            real_predict = lead.model.predict

            def _spy(obs, *args, **kwargs):
                self.assertNotIn("action_masks", kwargs)
                calls.append(np.asarray(obs).shape)
                return real_predict(obs, *args, **kwargs)

            with mock.patch.object(lead.model, "predict", side_effect=_spy):
                actions = PPOAgentController.get_actions_batched([lead] + followers, session)
            self.assertEqual(set(actions), {2, 3, 4})
            self.assertEqual(calls, [(3, 16, 13, 13)])
            dbg = lead.compute_debug_only(session)
            self.assertIsNone(dbg.reach_map)
            self.assertFalse(dbg.shield_intervened)
        finally:
            for g in guards:
                g.stop()

    def test_gui_duel_mode_starts_and_steps_cleanly(self) -> None:
        from gui.app import BombermanGUIApp

        app = BombermanGUIApp(duel_mode=True, p1_model_path=str(self.ckpt), p2_model_path=str(self.ckpt))
        self.assertTrue(app.ai_controller.is_pure_rl)
        self.assertTrue(app.p2_ai_controller.is_pure_rl)
        for _ in range(5):
            app._step_single_tick()
        snap = app.session.get_snapshot(alpha=0.0)
        app.render(snap)

    def test_gui_default_checkpoint_untouched(self) -> None:
        if self.gui_default_sha is None:
            self.skipTest("GUI default checkpoint not present")
        self.assertEqual(_sha256(GUI_DEFAULT), self.gui_default_sha)


if __name__ == "__main__":
    unittest.main()
