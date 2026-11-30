#pragma once
#include <vector>

struct BombSiteInfo {
    int dist = 0;
    int bx = 0;
    int by = 0;
    int targets = 0;
    int enemyTargets = 0;
    int compressed = 0;
    bool trap = false;
};

struct TacticalAnalysisResult {
    std::vector<float> reachMap;
    std::vector<float> bombMap;
    float phi = 0.0f;

    int px = -1;
    int py = -1;
    bool safeEscapeFromHere = false;
    int bombTargetsHere = 0;
    int enemyTargetsHere = 0;
    bool enemyInZoningRange = false;
    int enemySpaceCompressedHere = 0;
    bool trapBombHere = false;
    int totalEnemySafeTiles = 0;
    int trappedEnemiesCount = 0;
    bool inDanger = false;
    int escapeAction = 0;
    std::vector<int> safeEscapeMoves;
    std::vector<int> safeTransitMoves;
    int safeReachableCount = 0;
    int huntAction = 0;
    std::vector<int> validMoves = {0};
    bool canPlaceBomb = false;
    bool canPushBombNow = false;
    std::vector<int> pushActions;
    std::vector<int> tacticalPushActions;
    int activeBombsCount = 0;
    int localActiveBombs = 0;
    bool hasClosestBombingSite = false;
    BombSiteInfo closestBombingSite{};
};

class TacticalAnalyzer {
public:
    static TacticalAnalysisResult analyze(
        const float* baseObs,
        int channels,
        int h,
        int w,
        bool isAlive,
        int px,
        int py,
        bool hasRing,
        bool hasHammer,
        int bombRadius,
        int availBombs,
        int speedLevel = 0,
        int curCooldown = 0
    );
};
