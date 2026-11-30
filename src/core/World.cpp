#include "core/World.h"
#include "entities/Player.h"
#include "entities/Bomb.h"
#include <algorithm>
#include <atomic>

bool World::s_hasGlobalSeed = false;
uint32_t World::s_globalSeed = 0;
uint64_t World::s_globalSeedEpoch = 0;

namespace {
std::atomic<uint64_t> g_worldInstanceCounter{1};
} // namespace

World::World(int width, int height)
    : m_board(width, height),
      m_suddenDeathTiles(static_cast<size_t>(width * height), 0),
      m_imminentSuddenDeathTicks(static_cast<size_t>(width * height), 9999) {
    if (s_hasGlobalSeed) {
        m_rng.seed(s_globalSeed);
        m_appliedGlobalEpoch = s_globalSeedEpoch;
    } else {
        uint64_t seq = g_worldInstanceCounter.fetch_add(1, std::memory_order_relaxed);
        std::random_device rd;
        uint32_t autoSeed = static_cast<uint32_t>(rd() ^ (seq * 0x9E3779B9u));
        m_rng.seed(autoSeed);
    }
}

void World::setGlobalSeed(uint32_t seed) {
    s_hasGlobalSeed = true;
    s_globalSeed = seed;
    ++s_globalSeedEpoch;
}

void World::seedRng(uint32_t seed) {
    m_hasInstanceSeed = true;
    m_pendingInstanceSeed = seed;
    m_hasPendingInstanceSeed = true;
    m_rng.seed(seed);
}

void World::syncGlobalSeedIfNeeded() {
    if (!m_hasInstanceSeed && s_hasGlobalSeed && m_appliedGlobalEpoch != s_globalSeedEpoch) {
        m_rng.seed(s_globalSeed);
        m_appliedGlobalEpoch = s_globalSeedEpoch;
    }
}

int World::randInt(int bound) {
    if (bound <= 1) {
        return 0;
    }
    m_hasPendingInstanceSeed = false;
    syncGlobalSeedIfNeeded();
    return static_cast<int>(m_rng() % static_cast<uint32_t>(bound));
}

Board& World::getBoard() { return m_board; }
const Board& World::getBoard() const { return m_board; }

const std::vector<std::unique_ptr<Entity>>& World::getEntities() const {
    return m_entities;
}

const std::vector<std::unique_ptr<Entity>>& World::getSpawnQueue() const {
    return m_spawnQueue;
}

std::vector<Entity*> World::getEntitiesAt(int x, int y) const {
    std::vector<Entity*> result;
    for (const auto& entity : m_entities) {
        if (entity->isAlive() && entity->getX() == x && entity->getY() == y) {
            result.push_back(entity.get());
        }
    }
    for (const auto& entity : m_spawnQueue) {
        if (entity->isAlive() && entity->getX() == x && entity->getY() == y) {
            result.push_back(entity.get());
        }
    }
    return result;
}

void World::addEntity(std::unique_ptr<Entity> entity) {
    if (entity) {
        m_spawnQueue.push_back(std::move(entity));
    }
}

void World::sync() {
    for (auto& entity : m_spawnQueue) {
        m_entities.push_back(std::move(entity));
    }
    m_spawnQueue.clear();

    m_entities.erase(
        std::remove_if(m_entities.begin(), m_entities.end(),
            [](const std::unique_ptr<Entity>& entity) {
                return !entity->isAlive();
            }),
        m_entities.end()
    );
}

bool World::applyExplosionHit(Entity& target, int creditOwnerId) {
    if (!target.isAlive()) {
        return false;
    }
    EntityType type = target.getType();
    if (type == EntityType::FLAME) {
        return false;
    }
    if (type == EntityType::BOMB) {
        auto& bomb = static_cast<Bomb&>(target);
        if (bomb.isSliding()) {
            return false;
        }
        if (creditOwnerId > 0) {
            bomb.setCreditOwnerId(creditOwnerId);
        }
    }

    const bool isPlayer = (type == EntityType::PLAYER);
    const int victimId = isPlayer ? static_cast<Player&>(target).getId() : -1;
    const int livesBefore = isPlayer ? static_cast<Player&>(target).getLives() : 0;
    const bool blocksBlast = target.stopsExplosion();

    target.onExplosionHit(*this);

    if (isPlayer && creditOwnerId > 0 && creditOwnerId != victimId) {
        const int livesAfter = target.isAlive() ? static_cast<Player&>(target).getLives() : 0;
        if (livesAfter < livesBefore) {
            recordEnemyHit(creditOwnerId);
        }
        if (!target.isAlive()) {
            recordEnemyKilled(creditOwnerId);
        }
    }

    return blocksBlast;
}

bool World::isPositionValid(int x, int y) const {
    return x >= 0 && x < m_board.getWidth() && y >= 0 && y < m_board.getHeight();
}

bool World::isTileFree(int x, int y) const {
    if (!isPositionValid(x, y)) {
        return false;
    }

    if (m_board.getCellType(x, y) != CellType::EMPTY) {
        return false;
    }

    for (const auto& entity : m_entities) {
        if (entity->isAlive() && entity->getX() == x && entity->getY() == y && entity->isSolid()) {
            return false;
        }
    }
    for (const auto& entity : m_spawnQueue) {
        if (entity->isAlive() && entity->getX() == x && entity->getY() == y && entity->isSolid()) {
            return false;
        }
    }
    return true;
}

bool World::canPlayerMoveTo(int fromX, int fromY, int toX, int toY) const {
    if (!isPositionValid(toX, toY)) {
        return false;
    }
    if (isTileFree(toX, toY)) {
        return true;
    }
    if (isSuddenDeathTile(fromX, fromY) && isSuddenDeathTile(toX, toY)) {
        for (const auto& entity : m_entities) {
            if (entity->isAlive() && entity->getX() == toX && entity->getY() == toY && entity->isSolid()) {
                return false;
            }
        }
        for (const auto& entity : m_spawnQueue) {
            if (entity->isAlive() && entity->getX() == toX && entity->getY() == toY && entity->isSolid()) {
                return false;
            }
        }
        return true;
    }
    return false;
}

void World::setSuddenDeathTile(int x, int y, bool active) {
    if (isPositionValid(x, y)) {
        m_suddenDeathTiles[static_cast<size_t>(y * m_board.getWidth() + x)] = active ? 1 : 0;
    }
}

bool World::isSuddenDeathTile(int x, int y) const {
    if (!isPositionValid(x, y)) {
        return false;
    }
    return m_suddenDeathTiles[static_cast<size_t>(y * m_board.getWidth() + x)] != 0;
}

void World::clearImminentSuddenDeathTicks() {
    std::fill(m_imminentSuddenDeathTicks.begin(), m_imminentSuddenDeathTicks.end(), 9999);
}

void World::setImminentSuddenDeathTick(int x, int y, int ticksUntilDrop) {
    if (isPositionValid(x, y)) {
        size_t idx = static_cast<size_t>(y * m_board.getWidth() + x);
        m_imminentSuddenDeathTicks[idx] = std::min(m_imminentSuddenDeathTicks[idx], ticksUntilDrop);
    }
}

int World::getSuddenDeathTicksUntilDrop(int x, int y) const {
    if (!isPositionValid(x, y)) {
        return 9999;
    }
    return m_imminentSuddenDeathTicks[static_cast<size_t>(y * m_board.getWidth() + x)];
}

int World::countBombsForOwner(int ownerId) const {
    int count = 0;
    for (const auto& entity : m_entities) {
        if (entity->isAlive() && entity->getType() == EntityType::BOMB) {
            if (static_cast<const Bomb*>(entity.get())->getOwnerId() == ownerId) count++;
        }
    }
    for (const auto& entity : m_spawnQueue) {
        if (entity->isAlive() && entity->getType() == EntityType::BOMB) {
            if (static_cast<const Bomb*>(entity.get())->getOwnerId() == ownerId) count++;
        }
    }
    return count;
}

Player* World::getPlayer(int id) {
    for (auto& e : m_entities) {
        if (e->isAlive() && e->getType() == EntityType::PLAYER) {
            auto* p = static_cast<Player*>(e.get());
            if (p->getId() == id) return p;
        }
    }
    return nullptr;
}

const Player* World::getPlayer(int id) const {
    for (const auto& e : m_entities) {
        if (e->isAlive() && e->getType() == EntityType::PLAYER) {
            const auto* p = static_cast<const Player*>(e.get());
            if (p->getId() == id) return p;
        }
    }
    return nullptr;
}

void World::clear() {
    m_entities.clear();
    m_spawnQueue.clear();
    m_wallsDestroyedByOwner.clear();
    m_enemiesKilledByOwner.clear();
    m_enemiesHitByOwner.clear();

    if (m_hasPendingInstanceSeed) {
        m_rng.seed(m_pendingInstanceSeed);
        m_hasPendingInstanceSeed = false;
    } else {
        syncGlobalSeedIfNeeded();
    }

    int width = m_board.getWidth();
    int height = m_board.getHeight();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            m_board.setCellType(x, y, CellType::EMPTY);
        }
    }
    std::fill(m_suddenDeathTiles.begin(), m_suddenDeathTiles.end(), 0);
    std::fill(m_imminentSuddenDeathTicks.begin(), m_imminentSuddenDeathTicks.end(), 9999);
}

int World::countBreakableWalls() const {
    int count = 0;
    int width = m_board.getWidth();
    int height = m_board.getHeight();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (m_board.getCellType(x, y) == CellType::BREAKABLE_WALL) {
                count++;
            }
        }
    }
    return count;
}

void World::recordWallDestroyed(int ownerId) {
    if (ownerId > 0) {
        m_wallsDestroyedByOwner[ownerId]++;
    }
}

int World::popWallsDestroyed(int ownerId) {
    auto it = m_wallsDestroyedByOwner.find(ownerId);
    if (it == m_wallsDestroyedByOwner.end()) {
        return 0;
    }
    int count = it->second;
    it->second = 0;
    return count;
}

void World::recordEnemyKilled(int ownerId) {
    if (ownerId > 0) {
        m_enemiesKilledByOwner[ownerId]++;
    }
}

int World::popEnemiesKilled(int ownerId) {
    auto it = m_enemiesKilledByOwner.find(ownerId);
    if (it == m_enemiesKilledByOwner.end()) {
        return 0;
    }
    int count = it->second;
    it->second = 0;
    return count;
}

void World::recordEnemyHit(int ownerId) {
    if (ownerId > 0) {
        m_enemiesHitByOwner[ownerId]++;
    }
}

int World::popEnemiesHit(int ownerId) {
    auto it = m_enemiesHitByOwner.find(ownerId);
    if (it == m_enemiesHitByOwner.end()) {
        return 0;
    }
    int count = it->second;
    it->second = 0;
    return count;
}

