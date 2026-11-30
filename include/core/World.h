#pragma once
#include <cstdint>
#include <memory>
#include <random>
#include <unordered_map>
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
    std::vector<uint8_t> m_suddenDeathTiles;
    std::vector<int> m_imminentSuddenDeathTicks;

    std::mt19937 m_rng;
    uint64_t m_appliedGlobalEpoch = 0;
    bool m_hasInstanceSeed = false;
    bool m_hasPendingInstanceSeed = false;
    uint32_t m_pendingInstanceSeed = 0;

    void syncGlobalSeedIfNeeded();

public:
    World(int width, int height);

    static void setGlobalSeed(uint32_t seed);
    void seedRng(uint32_t seed);
    int randInt(int bound);

    Board& getBoard();
    const Board& getBoard() const;

    const std::vector<std::unique_ptr<Entity>>& getEntities() const;
    const std::vector<std::unique_ptr<Entity>>& getSpawnQueue() const;
    std::vector<Entity*> getEntitiesAt(int x, int y) const;

    void addEntity(std::unique_ptr<Entity> entity);
    void sync();
    void clear();

    bool applyExplosionHit(Entity& target, int creditOwnerId);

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
};

