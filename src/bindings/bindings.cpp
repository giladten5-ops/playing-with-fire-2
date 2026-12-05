#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include "ai/AlphaZeroMCTS.h"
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
        .def("clone", &Game::clone, "Returns an exact deep copy of the Game state")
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

    py::class_<AlphaZeroEngine>(m, "AlphaZeroEngine")
        .def(py::init<uint32_t>(), py::arg("seed") = 42)
        .def("load_model", &AlphaZeroEngine::loadModel, py::arg("path"))
        .def("is_model_loaded", &AlphaZeroEngine::isModelLoaded)
        .def("infer_raw", [](
            const AlphaZeroEngine& self,
            py::array_t<float, py::array::c_style | py::array::forcecast> obs,
            py::array_t<float, py::array::c_style | py::array::forcecast> scalars,
            int px,
            int py
        ) {
            auto ob = obs.request();
            auto sc = scalars.request();
            if (ob.size != AZNetInfer::IN_CH * AZNetInfer::H * AZNetInfer::W) {
                throw py::value_error("infer_raw expected obs of shape (19, 13, 15)");
            }
            if (sc.size != AZNetInfer::SCALARS) {
                throw py::value_error("infer_raw expected scalars of shape (20,)");
            }
            float logits[6]{};
            float val = 0.0f;
            self.inferRaw(static_cast<const float*>(ob.ptr), static_cast<const float*>(sc.ptr), px, py, logits, val);
            py::array_t<float> lArr({6});
            std::memcpy(lArr.mutable_data(), logits, 6 * sizeof(float));
            return py::make_tuple(lArr, val);
        }, py::arg("obs"), py::arg("scalars"), py::arg("px"), py::arg("py"))
        .def("extract_features", [](const AlphaZeroEngine&, const Game& game, int playerId) {
            AZFeatures feat;
            AlphaZeroEngine::extractFeatures(game, playerId, feat);
            py::array_t<float> obsArr({AZNetInfer::IN_CH, AZNetInfer::H, AZNetInfer::W});
            py::array_t<float> scArr({AZNetInfer::SCALARS});
            std::memcpy(obsArr.mutable_data(), feat.obs19.data(), feat.obs19.size() * sizeof(float));
            std::memcpy(scArr.mutable_data(), feat.scalars.data(), feat.scalars.size() * sizeof(float));
            py::dict d;
            d["obs"] = obsArr;
            d["scalars"] = scArr;
            d["px"] = feat.px;
            d["py"] = feat.py;
            d["voronoi_diff"] = feat.scalars[14];
            d["breach_dist"] = feat.breachDist;
            return d;
        }, py::arg("game"), py::arg("playerId") = 1)
        .def("search", [](
            AlphaZeroEngine& self,
            const Game& game,
            int playerId,
            int simulations,
            float cPuct,
            float nnPolicyWeight,
            float nnValueWeight,
            float temperature,
            bool addNoise,
            const std::vector<std::pair<int, int>>& recentPositions,
            int maxDepth
        ) {
            AZSearchResult sr;
            {
                py::gil_scoped_release release;
                sr = self.search(
                    game, playerId, simulations, cPuct, nnPolicyWeight, nnValueWeight,
                    temperature, addNoise, recentPositions, maxDepth
                );
            }
            py::array_t<float> polArr({6});
            std::memcpy(polArr.mutable_data(), sr.policy.data(), 6 * sizeof(float));
            py::array_t<float> reachArr({AZNetInfer::H, AZNetInfer::W});
            py::array_t<float> bombArr({AZNetInfer::H, AZNetInfer::W});
            std::memcpy(reachArr.mutable_data(), sr.reachMap.data(), sr.reachMap.size() * sizeof(float));
            std::memcpy(bombArr.mutable_data(), sr.bombMap.data(), sr.bombMap.size() * sizeof(float));

            py::dict d;
            d["action"] = sr.chosenAction;
            d["policy"] = polArr;
            d["value"] = sr.rootValue;
            d["in_danger"] = sr.inDanger;
            d["reach_map"] = reachArr;
            d["bomb_map"] = bombArr;
            return d;
        }, py::arg("game"),
           py::arg("playerId") = 1,
           py::arg("simulations") = 64,
           py::arg("c_puct") = 1.2f,
           py::arg("nn_policy_weight") = 0.85f,
           py::arg("nn_value_weight") = 0.70f,
           py::arg("temperature") = 0.0f,
           py::arg("add_noise") = false,
           py::arg("recent_positions") = std::vector<std::pair<int, int>>{},
           py::arg("max_depth") = 16);

    m.def("generate_alphazero_games", [](
        const std::string& modelPath,
        int numGames,
        int simulations,
        float nnPolicyWeight,
        float nnValueWeight,
        int numThreads,
        uint32_t seed
    ) {
        AZSelfPlayBatch b;
        {
            py::gil_scoped_release release;
            b = generateAlphaZeroSelfPlayBatch(
                modelPath, numGames, simulations, nnPolicyWeight, nnValueWeight, numThreads, seed
            );
        }
        const int n = b.numSamples;
        py::array_t<uint8_t> obsArr({n, AZNetInfer::IN_CH, AZNetInfer::H, AZNetInfer::W});
        py::array_t<float> scArr({n, AZNetInfer::SCALARS});
        py::array_t<int32_t> pxArr({n});
        py::array_t<int32_t> pyArr({n});
        py::array_t<float> piArr({n, 6});
        py::array_t<float> zArr({n});

        if (n > 0) {
            std::memcpy(obsArr.mutable_data(), b.obsU8.data(), b.obsU8.size() * sizeof(uint8_t));
            std::memcpy(scArr.mutable_data(), b.scalars.data(), b.scalars.size() * sizeof(float));
            std::memcpy(pxArr.mutable_data(), b.px.data(), b.px.size() * sizeof(int32_t));
            std::memcpy(pyArr.mutable_data(), b.py.data(), b.py.size() * sizeof(int32_t));
            std::memcpy(piArr.mutable_data(), b.pi.data(), b.pi.size() * sizeof(float));
            std::memcpy(zArr.mutable_data(), b.z.data(), b.z.size() * sizeof(float));
        }

        py::dict out;
        out["obs"] = obsArr;
        out["scalars"] = scArr;
        out["px"] = pxArr;
        out["py"] = pyArr;
        out["pi"] = piArr;
        out["z"] = zArr;
        out["num_samples"] = n;
        out["num_games"] = b.numGames;
        out["p1_wins"] = b.p1Wins;
        out["bot_wins"] = b.botWins;
        out["draws"] = b.draws;
        out["total_kills"] = b.totalKills;
        out["avg_ticks"] = b.avgTicks;
        return out;
    }, py::arg("model_path") = "",
       py::arg("num_games") = 100,
       py::arg("simulations") = 56,
       py::arg("nn_policy_weight") = 0.75f,
       py::arg("nn_value_weight") = 0.50f,
       py::arg("num_threads") = 8,
       py::arg("seed") = 42);

    m.def("run_alphazero_arena", [](
        const std::string& candPath,
        const std::string& champPath,
        int numGames,
        int simulations,
        float nnPolicyWeight,
        float nnValueWeight,
        int numThreads,
        uint32_t seed
    ) {
        AZArenaResult r;
        {
            py::gil_scoped_release release;
            r = runAlphaZeroArena(
                candPath, champPath, numGames, simulations, nnPolicyWeight, nnValueWeight, numThreads, seed
            );
        }
        py::dict out;
        out["cand_wins"] = r.candWins;
        out["champ_wins"] = r.champWins;
        out["draws"] = r.draws;
        out["avg_ticks"] = r.avgTicks;
        return out;
    }, py::arg("cand_path"),
       py::arg("champ_path"),
       py::arg("num_games") = 20,
       py::arg("simulations") = 64,
       py::arg("nn_policy_weight") = 0.85f,
       py::arg("nn_value_weight") = 0.70f,
       py::arg("num_threads") = 8,
       py::arg("seed") = 123);
}
