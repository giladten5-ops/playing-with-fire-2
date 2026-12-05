#pragma once
#include <cstdint>
#include <memory>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "core/Board.h"
#include "entities/Entity.h"

class Player;

class World {
private:
    static bool s_hasGlobalSeed;
    static uint32_t s_globalSeed;
    static uint64_t s_globalSeedEpoch;

    Board m_board;
    std::vector<std::unique_ptr<Entity>> m_entities;
    std::vector<std::unique_ptr<Entity>> m_spawnQueue;
    std::unordered_map<int, int> m_wallsDestroyedByOwner;
    std::unordered_map<int, int> m_enemiesKilledByOwner;
    std::unordered_map<int, int> m_enemiesHitByOwner;
    std::unordered_map<int, int> m_selfHitsByPlayer;
    std::unordered_map<int, int> m_selfKilledByPlayer;
    std::unordered_map<int, int> m_suddenDeathHitsByPlayer;
    std::unordered_map<int, int> m_suddenDeathKilledByPlayer;
    std::unordered_map<int, int> m_bombsDetonatedByOwner;
    std::unordered_map<int, int> m_bombsSelfDamagedByOwner;
    std::unordered_set<uint64_t> m_selfDamagedPlayerBombPairs;
    std::unordered_map<int, std::pair<bool, bool>> m_moveAttemptByPlayer;
    int m_nextBombUid = 0;
    std::vector<uint8_t> m_suddenDeathTiles;
    std::vector<int> m_imminentSuddenDeathTicks;

    std::mt19937 m_rng;
    uint64_t m_appliedGlobalEpoch = 0;
    bool m_hasInstanceSeed = false;
    bool m_hasPendingInstanceSeed = false;
    uint32_t m_pendingInstanceSeed = 0;
    float m_playerMoveSpeedScale = 1.0f;

    void syncGlobalSeedIfNeeded();

public:
    World(int width, int height);
    World(const World& other);
    World& operator=(const World& other);
    World(World&&) noexcept = default;
    World& operator=(World&&) noexcept = default;

    static void setGlobalSeed(uint32_t seed);
    void seedRng(uint32_t seed);
    int randInt(int bound);
    void setPlayerMoveSpeedScale(float scale);
    float getPlayerMoveSpeedScale() const;

    Board& getBoard();
    const Board& getBoard() const;

    const std::vector<std::unique_ptr<Entity>>& getEntities() const;
    const std::vector<std::unique_ptr<Entity>>& getSpawnQueue() const;
    std::vector<Entity*> getEntitiesAt(int x, int y) const;

    void addEntity(std::unique_ptr<Entity> entity);
    void sync();
    void clear();

    bool applyExplosionHit(Entity& target, int creditOwnerId, int rootBombUid = 0);

    bool isPositionValid(int x, int y) const;
    bool isTileFree(int x, int y) const;
    bool canPlayerMoveTo(int fromX, int fromY, int toX, int toY) const;
    void setSuddenDeathTile(int x, int y, bool active);
    bool isSuddenDeathTile(int x, int y) const;
    void clearImminentSuddenDeathTicks();
    void setImminentSuddenDeathTick(int x, int y, int ticksUntilDrop);
    int getSuddenDeathTicksUntilDrop(int x, int y) const;
    int countBombsForOwner(int ownerId) const;
    Player* getPlayer(int id);
    const Player* getPlayer(int id) const;
    int countBreakableWalls() const;

    void recordWallDestroyed(int ownerId);
    int popWallsDestroyed(int ownerId);

    void recordEnemyKilled(int ownerId);
    int popEnemiesKilled(int ownerId);

    void recordEnemyHit(int ownerId);
    int popEnemiesHit(int ownerId);

    void recordSelfHit(int playerId);
    int popSelfHits(int playerId);

    void recordSelfKilled(int playerId);
    int popSelfKilled(int playerId);

    void recordSuddenDeathHit(int playerId);
    int popSuddenDeathHits(int playerId);

    void recordSuddenDeathKilled(int playerId);
    int popSuddenDeathKilled(int playerId);

    void recordBombDetonated(int ownerId);
    int popBombsDetonated(int ownerId);

    void recordBombSelfDamaged(int ownerId, int rootBombUid);
    int popBombsSelfDamaged(int ownerId);

    void recordMoveAttempt(int playerId, bool blocked);
    std::pair<bool, bool> popMoveAttempt(int playerId);
};

