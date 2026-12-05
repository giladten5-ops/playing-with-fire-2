#pragma once
#include "ai/AZNetInfer.h"
#include "core/Game.h"
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct AZFeatures {
    std::array<float, AZNetInfer::IN_CH * AZNetInfer::H * AZNetInfer::W> obs19{};
    std::array<float, AZNetInfer::SCALARS> scalars{};
    int px = -1;
    int py = -1;
    int myLives = 0;
    int enemyLivesSum = 0;
    int enemiesAlive = 0;
    int minEnemyLives = 0;
    int breakableWalls = 0;
    int myVoronoi = 0;
    int enemyVoronoi = 0;
    int minEnemyManhattan = 30;
    int breachDist = 30;
    int escapeAction = 0;
    int huntAction = 0;
    int bombTargetsHere = 0;
    int enemyTargetsHere = 0;
    int trappedEnemiesCount = 0;
    int totalEnemySafeTiles = 0;
    int safeReachableCount = 0;
    int activeBombsCount = 0;
    bool inDanger = false;
    bool safeEscapeFromHere = false;
    bool enemyInZoningRange = false;
    bool trapBombHere = false;
    bool hasClosestSite = false;
    int closestSiteDist = 99;
    int minPowerupDist = 99;
    int minPowerupDir = 0;
    int enemyEscapeNeighborsCovered = 0;
    int activeOwnBombs = 0;
    int localActiveBombs = 0;
    int enemySpaceCompressedHere = 0;
    bool slidingAttackBomb = false;
    int exactTotalEnemySafe = 0;
    int exactMinEnemySafe = 36;
    int exactTrappedEnemies = 0;
    int enemyInDangerCount = 0;
    float maxEnemyDangerUrgency = 0.0f;
    float maxOwnEnemyCoverage = 0.0f;
    int ownTrappedEnemies = 0;
    int ownEnemyInDangerCount = 0;
    float maxOwnEnemyDangerUrgency = 0.0f;
    std::array<bool, 6> legalMask{};
    std::array<float, 6> heuristicPrior{};
};

struct AZSearchResult {
    int chosenAction = 0;
    std::array<float, 6> policy{};
    float rootValue = 0.0f;
    bool inDanger = false;
    std::vector<float> reachMap;
    std::vector<float> bombMap;
};

struct AZSelfPlayBatch {
    std::vector<uint8_t> obsU8;      // N * 19 * 13 * 15
    std::vector<float> scalars;      // N * 20
    std::vector<int32_t> px;         // N
    std::vector<int32_t> py;         // N
    std::vector<float> pi;           // N * 6
    std::vector<float> z;            // N
    int numSamples = 0;
    int numGames = 0;
    int p1Wins = 0;
    int botWins = 0;
    int draws = 0;
    int totalKills = 0;
    double avgTicks = 0.0;
};

struct AZArenaResult {
    int candWins = 0;
    int champWins = 0;
    int draws = 0;
    double avgTicks = 0.0;
};

class AlphaZeroEngine {
private:
    AZNetInfer m_net;
    std::mt19937 m_rng;

public:
    explicit AlphaZeroEngine(uint32_t seed = 42);

    bool loadModel(const std::string& path);
    bool isModelLoaded() const { return m_net.isLoaded(); }

    void inferRaw(
        const float* obs19,
        const float* scalars20,
        int px,
        int py,
        float outLogits[6],
        float& outValue
    ) const;

    static void extractFeatures(const Game& game, int playerId, AZFeatures& out);

    static float evaluateHeuristic(
        const Game& game,
        int playerId,
        const AZFeatures& feat,
        int rootMyLives,
        int rootEnemyLivesSum,
        int rootEnemiesAlive,
        int rootBreakableWalls,
        float rootOwnCoverage
    );

    AZSearchResult search(
        const Game& rootGame,
        int playerId,
        int simulations = 64,
        float cPuct = 1.5f,
        float nnPolicyWeight = 0.85f,
        float nnValueWeight = 0.70f,
        float temperature = 0.0f,
        bool addDirichletNoise = false,
        const std::vector<std::pair<int, int>>& recentPositions = {},
        int maxDepth = 16
    );
};

AZSelfPlayBatch generateAlphaZeroSelfPlayBatch(
    const std::string& modelPath,
    int numGames,
    int simulations,
    float nnPolicyWeight,
    float nnValueWeight,
    int numThreads,
    uint32_t seed
);

AZArenaResult runAlphaZeroArena(
    const std::string& candModelPath,
    const std::string& champModelPath,
    int numGames,
    int simulations,
    float nnPolicyWeight,
    float nnValueWeight,
    int numThreads,
    uint32_t seed
);
