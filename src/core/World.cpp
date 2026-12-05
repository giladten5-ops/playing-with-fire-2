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

World::World(const World& other)
    : m_board(other.m_board),
      m_wallsDestroyedByOwner(other.m_wallsDestroyedByOwner),
      m_enemiesKilledByOwner(other.m_enemiesKilledByOwner),
      m_enemiesHitByOwner(other.m_enemiesHitByOwner),
      m_selfHitsByPlayer(other.m_selfHitsByPlayer),
      m_selfKilledByPlayer(other.m_selfKilledByPlayer),
      m_suddenDeathHitsByPlayer(other.m_suddenDeathHitsByPlayer),
      m_suddenDeathKilledByPlayer(other.m_suddenDeathKilledByPlayer),
      m_bombsDetonatedByOwner(other.m_bombsDetonatedByOwner),
      m_bombsSelfDamagedByOwner(other.m_bombsSelfDamagedByOwner),
      m_selfDamagedPlayerBombPairs(other.m_selfDamagedPlayerBombPairs),
      m_moveAttemptByPlayer(other.m_moveAttemptByPlayer),
      m_nextBombUid(other.m_nextBombUid),
      m_suddenDeathTiles(other.m_suddenDeathTiles),
      m_imminentSuddenDeathTicks(other.m_imminentSuddenDeathTicks),
      m_rng(other.m_rng),
      m_appliedGlobalEpoch(other.m_appliedGlobalEpoch),
      m_hasInstanceSeed(other.m_hasInstanceSeed),
      m_hasPendingInstanceSeed(other.m_hasPendingInstanceSeed),
      m_pendingInstanceSeed(other.m_pendingInstanceSeed),
      m_playerMoveSpeedScale(other.m_playerMoveSpeedScale) {
    m_entities.reserve(other.m_entities.size());
    for (const auto& e : other.m_entities) {
        if (e) {
            m_entities.push_back(e->clone());
        }
    }
    m_spawnQueue.reserve(other.m_spawnQueue.size());
    for (const auto& e : other.m_spawnQueue) {
        if (e) {
            m_spawnQueue.push_back(e->clone());
        }
    }
}

World& World::operator=(const World& other) {
    if (this == &other) {
        return *this;
    }
    World tmp(other);
    *this = std::move(tmp);
    return *this;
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

void World::setPlayerMoveSpeedScale(float scale) {
    m_playerMoveSpeedScale = std::clamp(scale, 0.25f, 4.0f);
    for (auto& entity : m_entities) {
        if (entity->isAlive() && entity->getType() == EntityType::PLAYER) {
            static_cast<Player*>(entity.get())->setMoveSpeedScale(m_playerMoveSpeedScale);
        }
    }
    for (auto& entity : m_spawnQueue) {
        if (entity->isAlive() && entity->getType() == EntityType::PLAYER) {
            static_cast<Player*>(entity.get())->setMoveSpeedScale(m_playerMoveSpeedScale);
        }
    }
}

float World::getPlayerMoveSpeedScale() const {
    return m_playerMoveSpeedScale;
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
        if (entity->getType() == EntityType::PLAYER) {
            static_cast<Player*>(entity.get())->setMoveSpeedScale(m_playerMoveSpeedScale);
        } else if (entity->getType() == EntityType::BOMB) {
            auto* b = static_cast<Bomb*>(entity.get());
            if (b->getBombUid() == 0) {
                const int uid = ++m_nextBombUid;
                b->setBombUid(uid);
                b->setRootBombUid(uid);
            }
        }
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

bool World::applyExplosionHit(Entity& target, int creditOwnerId, int rootBombUid) {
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
            // Chain attribution: when credit transfers to another player's blast,
            // the secondary bomb inherits the triggering bomb's root UID.
            if (creditOwnerId != bomb.getCreditOwnerId() && rootBombUid > 0) {
                bomb.setRootBombUid(rootBombUid);
            }
            bomb.setCreditOwnerId(creditOwnerId);
        }
    }

    const bool isPlayer = (type == EntityType::PLAYER);
    const int victimId = isPlayer ? static_cast<Player&>(target).getId() : -1;
    const int livesBefore = isPlayer ? static_cast<Player&>(target).getLives() : 0;
    const bool blocksBlast = target.stopsExplosion();

    target.onExplosionHit(*this);

    if (isPlayer && creditOwnerId > 0) {
        const int livesAfter = target.isAlive() ? static_cast<Player&>(target).getLives() : 0;
        const bool damaged = livesAfter < livesBefore;
        if (creditOwnerId != victimId) {
            if (damaged) {
                recordEnemyHit(creditOwnerId);
            }
            if (!target.isAlive()) {
                recordEnemyKilled(creditOwnerId);
            }
        } else {
            if (damaged) {
                recordSelfHit(victimId);
                if (rootBombUid > 0) {
                    recordBombSelfDamaged(victimId, rootBombUid);
                }
            }
            if (!target.isAlive()) {
                recordSelfKilled(victimId);
            }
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
    m_selfHitsByPlayer.clear();
    m_selfKilledByPlayer.clear();
    m_suddenDeathHitsByPlayer.clear();
    m_suddenDeathKilledByPlayer.clear();
    m_bombsDetonatedByOwner.clear();
    m_bombsSelfDamagedByOwner.clear();
    m_selfDamagedPlayerBombPairs.clear();
    m_moveAttemptByPlayer.clear();
    m_nextBombUid = 0;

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


namespace {
int popCounter(std::unordered_map<int, int>& counters, int key) {
    auto it = counters.find(key);
    if (it == counters.end()) {
        return 0;
    }
    int count = it->second;
    it->second = 0;
    return count;
}
} // namespace

void World::recordSelfHit(int playerId) {
    if (playerId > 0) m_selfHitsByPlayer[playerId]++;
}

int World::popSelfHits(int playerId) {
    return popCounter(m_selfHitsByPlayer, playerId);
}

void World::recordSelfKilled(int playerId) {
    if (playerId > 0) m_selfKilledByPlayer[playerId]++;
}

int World::popSelfKilled(int playerId) {
    return popCounter(m_selfKilledByPlayer, playerId);
}

void World::recordSuddenDeathHit(int playerId) {
    if (playerId > 0) m_suddenDeathHitsByPlayer[playerId]++;
}

int World::popSuddenDeathHits(int playerId) {
    return popCounter(m_suddenDeathHitsByPlayer, playerId);
}

void World::recordSuddenDeathKilled(int playerId) {
    if (playerId > 0) m_suddenDeathKilledByPlayer[playerId]++;
}

int World::popSuddenDeathKilled(int playerId) {
    return popCounter(m_suddenDeathKilledByPlayer, playerId);
}

void World::recordBombDetonated(int ownerId) {
    if (ownerId > 0) m_bombsDetonatedByOwner[ownerId]++;
}

int World::popBombsDetonated(int ownerId) {
    return popCounter(m_bombsDetonatedByOwner, ownerId);
}

void World::recordBombSelfDamaged(int ownerId, int rootBombUid) {
    if (ownerId <= 0 || rootBombUid <= 0) {
        return;
    }
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ownerId)) << 32) |
                         static_cast<uint64_t>(static_cast<uint32_t>(rootBombUid));
    if (m_selfDamagedPlayerBombPairs.insert(key).second) {
        m_bombsSelfDamagedByOwner[ownerId]++;
    }
}

int World::popBombsSelfDamaged(int ownerId) {
    return popCounter(m_bombsSelfDamagedByOwner, ownerId);
}

void World::recordMoveAttempt(int playerId, bool blocked) {
    if (playerId <= 0) {
        return;
    }
    auto& entry = m_moveAttemptByPlayer[playerId];
    entry.first = true;
    entry.second = entry.second || blocked;
}

std::pair<bool, bool> World::popMoveAttempt(int playerId) {
    auto it = m_moveAttemptByPlayer.find(playerId);
    if (it == m_moveAttemptByPlayer.end()) {
        return {false, false};
    }
    auto value = it->second;
    it->second = {false, false};
    return value;
}
