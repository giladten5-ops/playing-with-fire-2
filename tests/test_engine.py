import unittest
import numpy as np
import bomberman_engine as bme


class TestCppEngine(unittest.TestCase):
    """Pure C++17 engine & Pybind11 contract unit tests (zero Pygame dependency)."""

    def test_cpp_new_contract_bindings(self) -> None:
        """Verify C++ extension constants, defaults, getBoardGrid, updateCommands, and power-up validation."""
        self.assertEqual(bme.TICKS_PER_SECOND, 30)
        self.assertEqual(bme.STATE_CHANNELS, 17)

        game = bme.Game(13, 13)
        self.assertTrue(hasattr(game, "getBoardGrid"))
        self.assertTrue(hasattr(game, "updateCommands"))
        self.assertTrue(hasattr(game, "seed"))

        # Dead/missing player info must still expose sensible non-zero default moveCooldownMax
        dead_info = game.getPlayerInfo(99)
        self.assertFalse(dead_info.isAlive)
        self.assertEqual(dead_info.moveCooldownMax, 6)

        level = bme.ClassicLevel(2, 13, 13, 65)
        game.reset(level, 1, 1)

        grid = game.getBoardGrid()
        self.assertEqual(len(grid), 13)
        self.assertEqual(len(grid[0]), 13)

        pinfo = game.getPlayerInfo(1)
        self.assertGreaterEqual(pinfo.moveCooldownMax, 4)

        # Verify '+' alias for BombPowerUp and ValueError on unknown power-up string
        game.clearBoard()
        game.addPlayer(1, 1, 1, False)
        game.addPlayer(11, 11, 2, False)
        game.addPowerUp(2, 1, "+")
        pus = game.getPowerUps()
        self.assertEqual(len(pus), 1)
        self.assertEqual(pus[0].type, "+")
        game.givePlayerPowerUp(1, "+")
        self.assertEqual(game.getPlayerInfo(1).maxBombs, 2)

        with self.assertRaises(ValueError):
            game.addPowerUp(3, 1, "UNKNOWN_TYPE")
        with self.assertRaises(ValueError):
            game.givePlayerPowerUp(1, "UNKNOWN_TYPE")

    def test_per_game_rng_isolation_and_multi_powerup_same_tick_credit(self) -> None:
        """Verify per-Game RNG streams are isolated across simultaneous instances and multi-powerup collection sums cleanly."""
        g1 = bme.Game(15, 13)
        g2 = bme.Game(15, 13)
        noise_game = bme.Game(15, 13)

        g1.seed(202604)
        g1.reset(bme.ClassicLevel(4, 15, 13, 65), 1, 3)

        # Advance noise_game heavily in between g1 and g2 setup
        noise_game.seed(999999)
        noise_game.reset(bme.ClassicLevel(4, 15, 13, 80), 0, 4)
        for _ in range(120):
            noise_game.update(bme.Command.NONE)

        g2.seed(202604)
        g2.reset(bme.ClassicLevel(4, 15, 13, 65), 1, 3)

        self.assertEqual(g1.getBoardGrid(), g2.getBoardGrid(), "Identically seeded Game instances must generate identical boards")
        for _ in range(150):
            g1.update(bme.Command.NONE)
            noise_game.update(bme.Command.NONE)
            g2.update(bme.Command.NONE)

        for pid in (1, 2, 3, 4):
            p1 = g1.getPlayerInfo(pid)
            p2 = g2.getPlayerInfo(pid)
            self.assertEqual((p1.x, p1.y, p1.lives), (p2.x, p2.y, p2.lives))

        # Verify collecting 2 same-category powerups stacked on one tile credits both in StepResult.powerUpsCollected
        g_pu = bme.Game(13, 13)
        g_pu.clearBoard()
        g_pu.addPlayer(1, 1, 1, False)
        g_pu.addPlayer(11, 11, 2, False)
        g_pu.addPowerUp(2, 1, "L")
        g_pu.addPowerUp(2, 1, "L")
        res = g_pu.step(1, bme.Command.RIGHT)
        self.assertEqual(res.powerUpsCollected, 2)
        self.assertEqual(g_pu.getPlayerInfo(1).bombRadius, 4)

    def test_speed_levels_and_pacing_invariants(self) -> None:
        """Verify speed levels 0, 1, 2 have cooldowns 6, 5, 4 and never hit zero cooldown."""
        game = bme.Game(13, 13)
        game.clearBoard()
        game.addPlayer(1, 1, 1, False)
        game.addPlayer(11, 11, 2, False)

        # Speed Level 0: cooldown = 6
        game.step(1, bme.Command.RIGHT)
        p0 = game.getPlayerInfo(1)
        self.assertEqual((p0.x, p0.y), (2, 1))
        self.assertEqual(p0.moveCooldownMax, 6)
        self.assertEqual(p0.cooldown, 6)

        for _ in range(6):
            game.step(1, bme.Command.NONE)
        self.assertEqual(game.getPlayerInfo(1).cooldown, 0)

        # Speed Level 1: cooldown = 5
        game.givePlayerPowerUp(1, "speed")
        game.step(1, bme.Command.RIGHT)
        p1 = game.getPlayerInfo(1)
        self.assertEqual((p1.x, p1.y), (3, 1))
        self.assertEqual(p1.moveCooldownMax, 5)
        self.assertEqual(p1.cooldown, 5)

        for _ in range(5):
            game.step(1, bme.Command.NONE)

        # Speed Level 2 (Max): cooldown = 4 (never 0)
        game.givePlayerPowerUp(1, "speed")
        game.step(1, bme.Command.RIGHT)
        p2 = game.getPlayerInfo(1)
        self.assertEqual((p2.x, p2.y), (4, 1))
        self.assertEqual(p2.moveCooldownMax, 4)
        self.assertEqual(p2.cooldown, 4)

    def test_dumbbot_flame_avoidance_and_survival(self) -> None:
        """Verify DumbBot never walks onto active flames and survives early game without self-killing."""
        game = bme.Game(13, 13)
        game.clearBoard()
        game.addPlayer(5, 5, 1, False)
        game.addPlayer(2, 1, 2, True)
        game.addBomb(4, 1, 1, 1, 1)
        game.step(1, bme.Command.NONE)
        flames = [(f.x, f.y) for f in game.getFlames()]
        self.assertIn((3, 1), flames)

        for _ in range(15):
            game.step(1, bme.Command.NONE)
            bot = game.getPlayerInfo(2)
            self.assertTrue(bot.isAlive)
            self.assertEqual(bot.lives, 3, "DumbBot must not walk into active flame")

        bme.seed_rng(42)
        match = bme.Game(13, 13)
        level = bme.ClassicLevel(4, 13, 13, 65)
        match.reset(level, 1, 3)

        bombs_seen = 0
        for tick in range(240):
            match.update(bme.Command.NONE)
            if tick < 29:
                self.assertEqual(len(match.getBombs()), 0)
            bombs_seen += len(match.getBombs())

        self.assertGreater(bombs_seen, 0, "DumbBots should actively place bombs after spawn warmup")
        alive_bots = sum(1 for pid in (2, 3, 4) if match.getPlayerInfo(pid).isAlive)
        self.assertEqual(alive_bots, 3, "All 3 DumbBots should survive the opening 240 ticks")

    def test_gameplay_improvements_and_sudden_death_rework(self) -> None:
        """Verify bomb planter flame color vs pusher kill credit, pushed bombs passing through flames,
        30% configurable power-up drop rate, gradual Sudden Death damage (-1 HP + 5s/150 ticks),
        Sudden Death movement rules, and DumbBot imperfect Sudden Death caution."""
        # 1. Bomb Ownership & Flame Color vs Pusher AI Kill Credit
        game = bme.Game(13, 13)
        game.clearBoard()
        game.addPlayer(2, 2, 1, False)  # P1 (pusher)
        game.addPlayer(3, 2, 2, False)  # P2 (planter)
        game.addPlayer(5, 2, 3, False)  # P3 (victim with 1 HP left)
        game.givePlayerPowerUp(1, "H")

        game.addBomb(5, 3, 1, 1, 2)
        game.step(1, bme.Command.NONE)
        for _ in range(65):
            game.step(1, bme.Command.NONE)
        game.addBomb(5, 3, 1, 1, 2)
        game.step(1, bme.Command.NONE)
        for _ in range(65):
            game.step(1, bme.Command.NONE)
        self.assertEqual(game.getPlayerInfo(3).lives, 1)

        game.addBomb(3, 2, 12, 2, 2)
        game.updateCommands([bme.PlayerCommand(2, bme.Command.DOWN)])
        self.assertEqual((game.getPlayerInfo(2).x, game.getPlayerInfo(2).y), (3, 3))

        res_push = game.step(1, bme.Command.RIGHT)
        self.assertTrue(res_push.bombPushed)
        bombs = game.getBombs()
        self.assertEqual(len(bombs), 1)
        self.assertEqual(bombs[0].ownerId, 2)
        self.assertEqual(bombs[0].creditOwnerId, 1)

        total_kills_p1 = 0
        flames_checked = False
        for _ in range(15):
            res = game.step(1, bme.Command.NONE)
            total_kills_p1 += res.enemiesKilled
            flames = game.getFlames()
            if flames:
                flames_checked = True
                for f in flames:
                    self.assertEqual(f.ownerId, 2)
                    self.assertEqual(f.creditOwnerId, 1)
        self.assertTrue(flames_checked)
        self.assertEqual(total_kills_p1, 1)

        # 2. Pushed Bombs Travel Through Existing Flames
        game.clearBoard()
        game.addPlayer(1, 2, 1, False)
        game.addPlayer(11, 11, 2, False)
        game.givePlayerPowerUp(1, "H")
        game.addBomb(4, 1, 1, 2, 2)
        game.step(1, bme.Command.NONE)
        flame_coords = {(f.x, f.y) for f in game.getFlames()}
        self.assertIn((4, 2), flame_coords)

        game.addBomb(2, 2, 80, 2, 2)
        res_kick = game.step(1, bme.Command.RIGHT)
        self.assertTrue(res_kick.bombPushed)
        for _ in range(16):
            game.step(1, bme.Command.NONE)
        sliding_bombs = game.getBombs()
        self.assertEqual(len(sliding_bombs), 1)
        self.assertGreater(sliding_bombs[0].x, 4)

        # 3. Configurable Power-Up Drop Rate (30% default)
        self.assertEqual(bme.get_powerup_drop_chance(), 30)
        bme.seed_rng(12345)
        game.clearBoard()
        game.addPlayer(0, 0, 1, False)
        game.addPlayer(12, 12, 2, False)
        bme.set_powerup_drop_chance(0)
        game.addBreakableWall(2, 2)
        game.addBomb(2, 1, 1, 2, 1)
        game.step(1, bme.Command.NONE)
        self.assertEqual(len(game.getPowerUps()), 0)

        bme.set_powerup_drop_chance(100)
        game.addBreakableWall(3, 2)
        game.addBomb(3, 1, 1, 2, 1)
        game.step(1, bme.Command.NONE)
        self.assertEqual(len(game.getPowerUps()), 1)
        bme.set_powerup_drop_chance(30)

        # 4. Sudden Death Gradual Damage (-1 HP on contact, -1 HP every 150 ticks / 5s) & Movement Rules
        game.clearBoard()
        game.addPlayer(0, 0, 1, False)
        game.addPlayer(6, 6, 2, False)
        game.setSuddenDeathTimer(0)

        game.step(1, bme.Command.NONE)
        p1 = game.getPlayerInfo(1)
        self.assertTrue(p1.isAlive)
        self.assertEqual(p1.lives, 2)
        self.assertEqual(game.getBoardGrid()[0][0], 1)

        for t in range(149):
            cmd = bme.Command.RIGHT if t == 20 else bme.Command.NONE
            game.step(1, cmd)
            p1 = game.getPlayerInfo(1)
            if t == 20:
                self.assertEqual((p1.x, p1.y), (1, 0))
            self.assertEqual(p1.lives, 2)

        game.step(1, bme.Command.NONE)
        p1 = game.getPlayerInfo(1)
        self.assertTrue(p1.isAlive)
        self.assertEqual(p1.lives, 1)

        while game.getPlayerInfo(1).cooldown > 0:
            game.step(1, bme.Command.NONE)
        game.step(1, bme.Command.DOWN)
        p1 = game.getPlayerInfo(1)
        self.assertEqual((p1.x, p1.y), (1, 1))

        while game.getPlayerInfo(1).cooldown > 0:
            game.step(1, bme.Command.NONE)
        game.step(1, bme.Command.UP)
        p1 = game.getPlayerInfo(1)
        self.assertEqual((p1.x, p1.y), (1, 1))

        # 5. DumbBot Imperfect Sudden Death Awareness
        self.assertEqual(bme.get_bot_sd_caution_percent(), 75)
        bme.set_bot_sd_caution_percent(100)
        game.clearBoard()
        game.addPlayer(6, 6, 1, False)
        game.addPlayer(0, 0, 2, True)
        game.setSuddenDeathTimer(30)
        for _ in range(25):
            game.step(1, bme.Command.NONE)
        bot_info = game.getPlayerInfo(2)
        self.assertNotEqual((bot_info.x, bot_info.y), (0, 0))
        bme.set_bot_sd_caution_percent(75)

        # 6. Sudden Death stops at 7x5 interior on 15x13 (4 closed rings)
        sd_game = bme.Game(15, 13)
        sd_game.clearBoard()
        sd_game.addPlayer(7, 6, 1, False)
        sd_game.addPlayer(8, 6, 2, False)
        sd_game.setSuddenDeathTimer(0)
        for _ in range(2500):
            sd_game.step(1, bme.Command.NONE)
            if not sd_game.isSuddenDeathActive():
                break
        self.assertFalse(sd_game.isSuddenDeathActive())
        grid = sd_game.getBoardGrid()
        open_coords = [(x, y) for y in range(13) for x in range(15) if grid[y][x] == 0]
        xs = [x for x, _ in open_coords]
        ys = [y for _, y in open_coords]
        self.assertEqual((min(xs), max(xs)), (4, 10))
        self.assertEqual((min(ys), max(ys)), (4, 8))

    def test_sudden_death_exact_1750_tick_closure_on_15x13(self) -> None:
        """Verify Sudden Death with onset=1200 drops 160 tiles and finishes at exact tick 2950 (1200 + 1750)."""
        sd_game = bme.Game(15, 13)
        sd_game.clearBoard()
        sd_game.addPlayer(7, 6, 1, False)
        sd_game.addPlayer(8, 6, 2, False)
        sd_game.setSuddenDeathTimer(1200)

        finished_tick = -1
        for tick in range(1, 3500):
            sd_game.step(1, bme.Command.NONE)
            if tick < 1200:
                self.assertFalse(sd_game.isSuddenDeathActive())
            elif tick == 1200:
                self.assertTrue(sd_game.isSuddenDeathActive())
            elif not sd_game.isSuddenDeathActive():
                finished_tick = tick
                break

        self.assertEqual(finished_tick, 2950)
        grid = sd_game.getBoardGrid()
        closed_count = sum(1 for y in range(13) for x in range(15) if grid[y][x] == 1)
        self.assertEqual(closed_count, 160)

    def test_observation_channel_6_and_7_hp_invincibility_cooldown_encoding(self) -> None:
        """Verify Channel 6 preserves (HP, Invincibility, Cooldown) and Channel 7 preserves (HP, Invincibility)."""
        game = bme.Game(15, 13)
        game.clearBoard()
        game.addPlayer(2, 2, 1, False)
        game.addPlayer(8, 5, 2, False)

        s = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s[6, 2, 2]), 1.00, places=5)
        self.assertAlmostEqual(float(s[7, 5, 8]), 1.00, places=5)

        game.step(1, bme.Command.RIGHT)
        s_cd = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_cd[6, 2, 3]), 0.95, places=5)

        for _ in range(6):
            game.step(1, bme.Command.NONE)
        game.addBomb(4, 2, 1, 2, 2)
        game.addBomb(9, 5, 1, 2, 1)
        game.step(1, bme.Command.NONE)
        s_2inv = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_2inv[6, 2, 3]), 0.55, places=5)
        self.assertAlmostEqual(float(s_2inv[7, 5, 8]), 0.30, places=5)

        game.step(1, bme.Command.LEFT)
        s_2inv_cd = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_2inv_cd[6, 2, 2]), 0.50, places=5)

        for _ in range(62):
            game.step(1, bme.Command.NONE)
        s_2vul = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_2vul[6, 2, 2]), 0.85, places=5)
        self.assertAlmostEqual(float(s_2vul[7, 5, 8]), 0.75, places=5)

        game.addBomb(3, 2, 1, 2, 2)
        game.addBomb(9, 5, 1, 2, 1)
        game.step(1, bme.Command.NONE)
        s_1inv = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_1inv[6, 2, 2]), 0.40, places=5)
        self.assertAlmostEqual(float(s_1inv[7, 5, 8]), 0.15, places=5)

        for _ in range(62):
            game.step(1, bme.Command.NONE)
        s_1vul = np.asarray(game.getState(1), dtype=np.float32)
        self.assertAlmostEqual(float(s_1vul[6, 2, 2]), 0.70, places=5)
        self.assertAlmostEqual(float(s_1vul[7, 5, 8]), 0.50, places=5)

    def test_player_walk_speed_scale_and_blue_player_cheats(self) -> None:
        """Verify walk-speed scale affects only player movement cooldown (not bombs/SD) and Blue cheats work."""
        game = bme.Game(15, 13)
        game.clearBoard()
        game.addPlayer(2, 2, 1, False)
        game.addPlayer(10, 10, 2, False)

        # 1. Walk-speed scale 0.6x slows movement (6 -> 10 ticks) without altering bomb or SD timers
        game.setPlayerMoveSpeedScale(0.6)
        self.assertEqual(game.getPlayerInfo(1).moveCooldownMax, 10)
        self.assertEqual(game.getPlayerInfo(2).moveCooldownMax, 10)
        game.addBomb(5, 5, 50, 2, 1)
        sd_before = game.getSuddenDeathTimer()
        game.step(1, bme.Command.RIGHT)
        self.assertEqual(game.getPlayerInfo(1).cooldown, 10)
        self.assertEqual(game.getBombs()[0].timer, 49, "Bomb fuse must tick normally independent of walk speed scale")
        self.assertEqual(game.getSuddenDeathTimer(), sd_before - 1, "Sudden Death timer must tick normally")

        # 2. Blue extra life cheat (uncapped above 3)
        game.addPlayerLives(1, 2)
        self.assertEqual(game.getPlayerInfo(1).lives, 5)
        self.assertEqual(game.getPlayerInfo(2).lives, 3)

        # 3. Blue God Mode / invincibility cheat protects against both bombs and Sudden Death
        self.assertTrue(game.togglePlayerInvincibility(1))
        self.assertTrue(game.getPlayerInfo(1).cheatInvincible)
        game.addBomb(3, 2, 1, 2, 2)  # Right on P1's tile (3, 2)
        game.step(1, bme.Command.NONE)
        self.assertEqual(game.getPlayerInfo(1).lives, 5, "God Mode must block explosion damage")

        # Toggle invincibility off -> normal damage resumes
        self.assertFalse(game.togglePlayerInvincibility(1))
        self.assertFalse(game.getPlayerInfo(1).cheatInvincible)
        game.addBomb(3, 2, 1, 2, 2)
        game.step(1, bme.Command.NONE)
        self.assertEqual(game.getPlayerInfo(1).lives, 4, "Disabling God Mode must restore normal damage")

        # 4. Blue stackable speed boost UP / DOWN affects only Blue (P1), not P2
        game.setPlayerMoveSpeedScale(1.0)
        self.assertEqual(game.getPlayerInfo(1).moveCooldownMax, 6)
        game.adjustPlayerCheatSpeed(1, 1)
        self.assertEqual(game.getPlayerInfo(1).moveCooldownMax, 5)
        self.assertEqual(game.getPlayerInfo(2).moveCooldownMax, 6)
        for _ in range(5):
            game.adjustPlayerCheatSpeed(1, 1)
        self.assertEqual(game.getPlayerInfo(1).moveCooldownMax, 1, "Stacking speed boosts reaches max speed (1 tick)")
        for _ in range(6):
            game.adjustPlayerCheatSpeed(1, -1)
        self.assertEqual(game.getPlayerInfo(1).moveCooldownMax, 6, "Lowering speed boost restores normal cooldown")


if __name__ == "__main__":
    unittest.main()
