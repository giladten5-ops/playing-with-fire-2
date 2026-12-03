#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include "ai/TacticalAnalyzer.h"
#include "core/Game.h"
#include "core/World.h"
#include "entities/DumbBot.h"
#include "factories/PowerUpFactory.h"
#include "levels/ClassicLevel.h"

namespace py = pybind11;

namespace {

py::tuple compute_bfs_features_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> base_obs,
    bool is_alive,
    int px,
    int py,
    bool has_ring,
    bool has_hammer,
    int bomb_radius,
    int avail_bombs,
    int speed_level,
    int cur_cooldown = 0
) {
    auto buf = base_obs.request();
    if (buf.ndim != 3) {
        throw py::value_error("compute_bfs_features expected a 3D (C, H, W) float32 array");
    }
    const int channels = static_cast<int>(buf.shape[0]);
    const int h = static_cast<int>(buf.shape[1]);
    const int w = static_cast<int>(buf.shape[2]);
    if (channels < 8 || h <= 0 || w <= 0) {
        throw py::value_error("compute_bfs_features expected shape (C >= 8, H > 0, W > 0)");
    }

    const float* ptr = static_cast<const float*>(buf.ptr);
    TacticalAnalysisResult res = TacticalAnalyzer::analyze(
        ptr, channels, h, w, is_alive, px, py,
        has_ring, has_hammer, bomb_radius, avail_bombs, speed_level, cur_cooldown
    );

    const size_t hw = static_cast<size_t>(h * w);
    py::array_t<float> reach_arr({h, w});
    py::array_t<float> bomb_arr({h, w});
    std::memcpy(reach_arr.mutable_data(), res.reachMap.data(), hw * sizeof(float));
    std::memcpy(bomb_arr.mutable_data(), res.bombMap.data(), hw * sizeof(float));

    py::dict analysis;
    analysis["pos"] = py::make_tuple(res.px, res.py);
    analysis["safe_escape_from_here"] = res.safeEscapeFromHere;
    analysis["bomb_targets_here"] = res.bombTargetsHere;
    analysis["enemy_targets_here"] = res.enemyTargetsHere;
    analysis["enemy_in_zoning_range"] = res.enemyInZoningRange;
    analysis["enemy_space_compressed_here"] = res.enemySpaceCompressedHere;
    analysis["trap_bomb_here"] = res.trapBombHere;
    analysis["total_enemy_safe_tiles"] = res.totalEnemySafeTiles;
    analysis["trapped_enemies_count"] = res.trappedEnemiesCount;
    analysis["in_danger"] = res.inDanger;
    analysis["escape_action"] = res.escapeAction;
    analysis["safe_escape_moves"] = py::cast(res.safeEscapeMoves);
    analysis["safe_transit_moves"] = py::cast(res.safeTransitMoves);
    analysis["safe_reachable_count"] = res.safeReachableCount;
    analysis["hunt_action"] = res.huntAction;
    analysis["valid_moves"] = py::cast(res.validMoves);
    analysis["can_place_bomb"] = res.canPlaceBomb;
    analysis["can_push_bomb_now"] = res.canPushBombNow;
    analysis["push_actions"] = py::cast(res.pushActions);
    analysis["tactical_push_actions"] = py::cast(res.tacticalPushActions);
    analysis["active_bombs_count"] = res.activeBombsCount;
    analysis["local_active_bombs"] = res.localActiveBombs;
    if (res.hasClosestBombingSite) {
        const auto& s0 = res.closestBombingSite;
        analysis["closest_bombing_site"] = py::make_tuple(
            s0.dist, s0.bx, s0.by, s0.targets, s0.enemyTargets, s0.compressed, s0.trap
        );
    } else {
        analysis["closest_bombing_site"] = py::none();
    }

    return py::make_tuple(reach_arr, bomb_arr, res.phi, analysis);
}

} // namespace

PYBIND11_MODULE(bomberman_engine, m) {
    m.doc() = "C++ Bomberman Engine bound to Python";
    m.attr("TICKS_PER_SECOND") = Game::TICKS_PER_SECOND;
    m.attr("STATE_CHANNELS") = Game::STATE_CHANNELS;
    m.attr("RAW_STATE_CHANNELS") = Game::RAW_STATE_CHANNELS;

    m.def("seed_rng", [](unsigned int seed) {
        World::setGlobalSeed(static_cast<uint32_t>(seed));
    }, py::arg("seed"), "Seeds the default C++ RNG stream for newly created or unseeded Game worlds");

    m.def("set_powerup_drop_chance", &PowerUpFactory::setDropChancePercent, py::arg("percent"),
          "Sets the percentage chance (0-100) that a destroyed breakable wall drops a power-up");
    m.def("get_powerup_drop_chance", &PowerUpFactory::getDropChancePercent,
          "Gets the percentage chance (0-100) that a destroyed breakable wall drops a power-up");

    m.def("set_bot_sd_caution_percent", &DumbBot::setSuddenDeathCautionPercent, py::arg("percent"),
          "Sets the base caution probability (0-100) for DumbBot Sudden Death awareness");
    m.def("get_bot_sd_caution_percent", &DumbBot::getSuddenDeathCautionPercent,
          "Gets the base caution probability (0-100) for DumbBot Sudden Death awareness");

    m.def("compute_bfs_features", &compute_bfs_features_cpp,
          py::arg("base_obs"),
          py::arg("is_alive"),
          py::arg("px"),
          py::arg("py"),
          py::arg("has_ring"),
          py::arg("has_hammer"),
          py::arg("bomb_radius"),
          py::arg("avail_bombs"),
          py::arg("speed_level") = 0,
          py::arg("cur_cooldown") = 0,
          "Computes tactical BFS reachability map, bomb target map, PBRS potential, and analysis dict in C++17");

    py::enum_<Command>(m, "Command")
        .value("NONE", Command::NONE)
        .value("UP", Command::UP)
        .value("DOWN", Command::DOWN)
        .value("LEFT", Command::LEFT)
        .value("RIGHT", Command::RIGHT)
        .value("PLACE_BOMB", Command::PLACE_BOMB)
        .export_values();

    py::class_<PlayerCommand>(m, "PlayerCommand")
        .def(py::init<int, Command>(), py::arg("playerId"), py::arg("command"))
        .def_readwrite("playerId", &PlayerCommand::playerId)
        .def_readwrite("command", &PlayerCommand::command);

    py::class_<StepResult>(m, "StepResult")
        .def_readonly("isDone", &StepResult::isDone)
        .def_readonly("reward", &StepResult::reward)
        .def_readonly("wallsDestroyed", &StepResult::wallsDestroyed)
        .def_readonly("enemiesHit", &StepResult::enemiesHit)
        .def_readonly("enemiesKilled", &StepResult::enemiesKilled)
        .def_readonly("powerUpsCollected", &StepResult::powerUpsCollected)
        .def_readonly("livesLost", &StepResult::livesLost)
        .def_readonly("moved", &StepResult::moved)
        .def_readonly("bombPlaced", &StepResult::bombPlaced)
        .def_readonly("bombPushed", &StepResult::bombPushed)
        .def_readonly("won", &StepResult::won)
        .def_readonly("died", &StepResult::died)
        .def_readonly("selfHits", &StepResult::selfHits)
        .def_readonly("selfKilled", &StepResult::selfKilled)
        .def_readonly("suddenDeathHits", &StepResult::suddenDeathHits)
        .def_readonly("suddenDeathKilled", &StepResult::suddenDeathKilled)
        .def_readonly("bombsDetonated", &StepResult::bombsDetonated)
        .def_readonly("bombsSelfDamaged", &StepResult::bombsSelfDamaged)
        .def_readonly("moveAttemptedOffCooldown", &StepResult::moveAttemptedOffCooldown)
        .def_readonly("moveBlocked", &StepResult::moveBlocked);

    py::class_<PlayerInfo>(m, "PlayerInfo")
        .def_readonly("id", &PlayerInfo::id)
        .def_readonly("x", &PlayerInfo::x)
        .def_readonly("y", &PlayerInfo::y)
        .def_readonly("lives", &PlayerInfo::lives)
        .def_readonly("maxBombs", &PlayerInfo::maxBombs)
        .def_readonly("availBombs", &PlayerInfo::availBombs)
        .def_readonly("bombRadius", &PlayerInfo::bombRadius)
        .def_readonly("speedLevel", &PlayerInfo::speedLevel)
        .def_readonly("cooldown", &PlayerInfo::cooldown)
        .def_readonly("moveCooldownMax", &PlayerInfo::moveCooldownMax)
        .def_readonly("invincibilityTimer", &PlayerInfo::invincibilityTimer)
        .def_readonly("facingDx", &PlayerInfo::facingDx)
        .def_readonly("facingDy", &PlayerInfo::facingDy)
        .def_readonly("hasHammer", &PlayerInfo::hasHammer)
        .def_readonly("hasRing", &PlayerInfo::hasRing)
        .def_readonly("isBot", &PlayerInfo::isBot)
        .def_readonly("isAlive", &PlayerInfo::isAlive)
        .def_readonly("cheatInvincible", &PlayerInfo::cheatInvincible)
        .def_readonly("cheatSpeedOffset", &PlayerInfo::cheatSpeedOffset);

    py::class_<BombInfo>(m, "BombInfo")
        .def_readonly("x", &BombInfo::x)
        .def_readonly("y", &BombInfo::y)
        .def_readonly("timer", &BombInfo::timer)
        .def_readonly("radius", &BombInfo::radius)
        .def_readonly("ownerId", &BombInfo::ownerId)
        .def_readonly("creditOwnerId", &BombInfo::creditOwnerId)
        .def_readonly("isSliding", &BombInfo::isSliding)
        .def_readonly("slideDx", &BombInfo::slideDx)
        .def_readonly("slideDy", &BombInfo::slideDy)
        .def_readonly("slideCooldown", &BombInfo::slideCooldown)
        .def_readonly("slideCooldownMax", &BombInfo::slideCooldownMax);

    py::class_<PowerUpInfo>(m, "PowerUpInfo")
        .def_readonly("x", &PowerUpInfo::x)
        .def_readonly("y", &PowerUpInfo::y)
        .def_readonly("type", &PowerUpInfo::type);

    py::class_<FlameInfo>(m, "FlameInfo")
        .def_readonly("x", &FlameInfo::x)
        .def_readonly("y", &FlameInfo::y)
        .def_readonly("timer", &FlameInfo::timer)
        .def_readonly("ownerId", &FlameInfo::ownerId)
        .def_readonly("creditOwnerId", &FlameInfo::creditOwnerId);

    py::class_<ILevel>(m, "ILevel");
    py::class_<ClassicLevel, ILevel>(m, "ClassicLevel")
        .def(py::init<int, int, int, int>(),
             py::arg("numPlayers"),
             py::arg("boardWidth"),
             py::arg("boardHeight"),
             py::arg("wallDensityPercent") = 65);

    py::class_<Game>(m, "Game")
        .def(py::init<int, int>())
        .def("seed", &Game::seed, py::arg("seed"), "Seeds this Game instance's isolated RNG stream")
        .def("reset", &Game::reset)
        .def("step", &Game::step,
             py::arg("playerId"),
             py::arg("action"),
             py::arg("extraCommands") = std::vector<PlayerCommand>{})
        .def("update", py::overload_cast<Command>(&Game::update), py::arg("command") = Command::NONE)
        .def("updateCommands", py::overload_cast<const std::vector<PlayerCommand>&>(&Game::update), py::arg("commands"))
        .def("getState", [](const Game& self, int playerId) {
            const int width = self.getWorld().getBoard().getWidth();
            const int height = self.getWorld().getBoard().getHeight();
            constexpr int channels = Game::STATE_CHANNELS;
            const size_t total = static_cast<size_t>(channels) * static_cast<size_t>(height) * static_cast<size_t>(width);
            py::array_t<float> result({channels, height, width});
            float* ptr = static_cast<float*>(result.request().ptr);
            std::fill(ptr, ptr + total, 0.0f);
            self.fillState(playerId, ptr, total);
            return result;
        }, py::arg("playerId"))
        .def("getRawState", [](const Game& self, int playerId) {
            const int width = self.getWorld().getBoard().getWidth();
            const int height = self.getWorld().getBoard().getHeight();
            constexpr int channels = Game::RAW_STATE_CHANNELS;
            const size_t total = static_cast<size_t>(channels) * static_cast<size_t>(height) * static_cast<size_t>(width);
            py::array_t<float> result({channels, height, width});
            float* ptr = static_cast<float*>(result.request().ptr);
            self.fillRawState(playerId, ptr, total);
            return result;
        }, py::arg("playerId"),
           "Pure-RL raw 16-channel observation (player-observable state only, no BFS/danger projection)")
        .def("getBoardGrid", &Game::getBoardGrid)
        .def("getPlayerInfo", &Game::getPlayerInfo)
        .def("getBombs", &Game::getBombs)
        .def("getPowerUps", &Game::getPowerUps)
        .def("getFlames", &Game::getFlames)
        .def("clearBoard", &Game::clearBoard)
        .def("setSolidWall", &Game::setSolidWall)
        .def("addPlayer", &Game::addPlayer, py::arg("x"), py::arg("y"), py::arg("id"), py::arg("isBot") = false)
        .def("addBreakableWall", &Game::addBreakableWall)
        .def("addBomb", &Game::addBomb)
        .def("addPowerUp", &Game::addPowerUp)
        .def("givePlayerPowerUp", &Game::givePlayerPowerUp)
        .def("setPlayerLives", &Game::setPlayerLives, py::arg("playerId"), py::arg("lives"))
        .def("setBotEnemyBombLookahead", &Game::setBotEnemyBombLookahead, py::arg("playerId"), py::arg("ticks"))
        .def("setPlayerMoveSpeedScale", &Game::setPlayerMoveSpeedScale, py::arg("scale"))
        .def("getPlayerMoveSpeedScale", &Game::getPlayerMoveSpeedScale)
        .def("addPlayerLives", &Game::addPlayerLives, py::arg("playerId"), py::arg("delta") = 1)
        .def("togglePlayerInvincibility", &Game::togglePlayerInvincibility, py::arg("playerId"))
        .def("adjustPlayerCheatSpeed", &Game::adjustPlayerCheatSpeed, py::arg("playerId"), py::arg("delta") = 1)
        .def("isGameOver", &Game::isGameOver)
        .def("getWinnerId", &Game::getWinnerId)
        .def("getSuddenDeathTimer", &Game::getSuddenDeathTimer)
        .def("setSuddenDeathTimer", &Game::setSuddenDeathTimer)
        .def("isSuddenDeathActive", &Game::isSuddenDeathActive);
}
