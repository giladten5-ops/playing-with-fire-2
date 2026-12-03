#include "interfaces/IPushable.h"
#include "entities/Player.h"
#include "core/World.h"
#include "entities/Bomb.h"
#include <algorithm>
#include <cmath>

Player::Player(int startX, int startY, int id)
    : Entity(startX, startY),
      m_id(id),
      m_bombRadius(INITIAL_BOMB_RADIUS),
      m_maxBombs(INITIAL_MAX_BOMBS),
      m_speedLevel(0),
      m_cooldown(0),
      m_lives(INITIAL_LIVES),
      m_invincibilityTimer(0) {}

int Player::getId() const { return m_id; }
int Player::getLives() const { return m_lives; }
int Player::getMaxBombs() const { return m_maxBombs; }
int Player::getBombRadius() const { return m_bombRadius; }
int Player::getSpeedLevel() const { return m_speedLevel; }
int Player::getCooldown() const { return m_cooldown; }
int Player::getMoveCooldownMax() const {
    int baseCd = BASE_MOVE_COOLDOWN - m_speedLevel;
    if (baseCd < MIN_MOVE_COOLDOWN) {
        baseCd = MIN_MOVE_COOLDOWN;
    }
    int scaledCd = static_cast<int>(std::lround(static_cast<float>(baseCd) / m_moveSpeedScale));
    int finalCd = scaledCd - m_cheatSpeedOffset;
    return std::clamp(finalCd, 1, 20);
}
int Player::getInvincibilityTimer() const { return m_invincibilityTimer; }
int Player::getFacingDx() const { return m_facingDx; }
int Player::getFacingDy() const { return m_facingDy; }
bool Player::hasHammer() const { return m_hasHammer; }
bool Player::hasRing() const { return m_hasRing; }
bool Player::isInSuddenDeath() const { return m_inSuddenDeath; }
int Player::getSuddenDeathTimer() const { return m_suddenDeathTimer; }

bool Player::isBot() const { return false; }
std::string Player::getDisplayName() const { return "P" + std::to_string(m_id); }

bool Player::isOnCooldown() const { return m_cooldown > 0; }
void Player::addCooldown(int frames) { if (frames > 0) m_cooldown += frames; }
bool Player::canPlaceBomb(const World& world) const { return world.countBombsForOwner(m_id) < m_maxBombs; }

EntityType Player::getType() const { return EntityType::PLAYER; }

char Player::getDisplayChar() const {
    if (m_invincibilityTimer > 0 && (m_invincibilityTimer % 4 < 2)) {
        return ' ';
    }
    return 'P';
}

void Player::update(World& /*world*/) {
    if (m_cooldown > 0) m_cooldown--;
    if (m_invincibilityTimer > 0) m_invincibilityTimer--;
}

void Player::onExplosionHit(World& world) {
    onExplosionHit(world, false);
}

void Player::onExplosionHit(World& /*world*/, bool bypassInvincibility) {
    if (m_cheatInvincible) return;
    if (!bypassInvincibility && m_invincibilityTimer > 0) return;
    if (m_lives > 0) {
        m_lives--;
    }
    if (m_lives > 0) {
        m_invincibilityTimer = INVINCIBILITY_FRAMES;
    } else {
        destroy();
    }
}

void Player::updateSuddenDeathStatus(World& world) {
    if (!isAlive()) return;

    if (world.isSuddenDeathTile(getX(), getY())) {
        if (!m_inSuddenDeath) {
            m_inSuddenDeath = true;
            m_suddenDeathTimer = SUDDEN_DEATH_DAMAGE_INTERVAL_TICKS;
            int livesBefore = m_lives;
            onExplosionHit(world, true);
            if (m_lives < livesBefore) {
                world.recordSuddenDeathHit(m_id);
                if (!isAlive()) {
                    world.recordSuddenDeathKilled(m_id);
                }
            }
        } else {
            if (m_suddenDeathTimer > 0) {
                m_suddenDeathTimer--;
            }
            if (m_suddenDeathTimer <= 0) {
                m_suddenDeathTimer = SUDDEN_DEATH_DAMAGE_INTERVAL_TICKS;
                int livesBefore = m_lives;
                onExplosionHit(world, true);
                if (m_lives < livesBefore) {
                    world.recordSuddenDeathHit(m_id);
                    if (!isAlive()) {
                        world.recordSuddenDeathKilled(m_id);
                    }
                }
            }
        }
    } else {
        m_inSuddenDeath = false;
        m_suddenDeathTimer = 0;
    }
}

void Player::tryPlaceOrPushBomb(World& world) {
    int cx = getX();
    int cy = getY();

    // Standing on a bomb: do nothing (do not place duplicate bomb on the same tile)
    for (auto* e : world.getEntitiesAt(cx, cy)) {
        if (e->isAlive() && e->getType() == EntityType::BOMB) {
            return;
        }
    }

    if (canPlaceBomb(world)) {
        world.addEntity(std::make_unique<Bomb>(cx, cy, DEFAULT_BOMB_TIMER, m_bombRadius, m_id));
    }
}

bool Player::tryMove(int targetX, int targetY, World& world) {
    bool canMove = world.canPlayerMoveTo(getX(), getY(), targetX, targetY);

    if (!canMove && world.isPositionValid(targetX, targetY)) {
        auto entities = world.getEntitiesAt(targetX, targetY);

        if (m_hasHammer && (m_facingDx != 0 || m_facingDy != 0)) {
            int destX = targetX + m_facingDx;
            int destY = targetY + m_facingDy;
            if (Bomb::canSlideTo(world, destX, destY)) {
                for (auto* e : entities) {
                    if (!e->isAlive()) continue;
                    if (auto* pushable = dynamic_cast<IPushable*>(e)) {
                        pushable->push(m_facingDx, m_facingDy, m_id);
                        return true;
                    }
                }
            }
        }

        bool passableCell = (world.getBoard().getCellType(targetX, targetY) == CellType::EMPTY) ||
                            (world.isSuddenDeathTile(getX(), getY()) && world.isSuddenDeathTile(targetX, targetY));
        if (m_hasRing && passableCell) {
            canMove = true;
            for (auto* e : entities) {
                if (e->isAlive() && e->isSolid() && e->getType() != EntityType::BOMB) {
                    canMove = false;
                    break;
                }
            }
        }
    }

    if (canMove) {
        setX(targetX);
        setY(targetY);
        m_cooldown = getMoveCooldownMax();
        return true;
    }
    return false;
}

void Player::handleCommand(Command command, World& world) {
    if (!isAlive()) return;

    if (command == Command::PLACE_BOMB) {
        tryPlaceOrPushBomb(world);
        return;
    }

    int newDx = 0;
    int newDy = 0;
    switch (command) {
        case Command::UP:    newDx = 0;  newDy = -1; break;
        case Command::DOWN:  newDx = 0;  newDy = 1;  break;
        case Command::LEFT:  newDx = -1; newDy = 0;  break;
        case Command::RIGHT: newDx = 1;  newDy = 0;  break;
        default: return;
    }

    int cx = getX();
    int cy = getY();
    int targetX = cx + newDx;
    int targetY = cy + newDy;

    if (isOnCooldown()) {
        return;
    }

    m_facingDx = newDx;
    m_facingDy = newDy;

    bool movedOrPushed = tryMove(targetX, targetY, world);
    if (!isBot()) {
        world.recordMoveAttempt(m_id, !movedOrPushed);
    }
}

void Player::increaseBombRadius() { m_bombRadius++; }
void Player::increaseMaxBombs() { m_maxBombs++; }
void Player::increaseSpeed() { if (m_speedLevel < MAX_SPEED_LEVEL) m_speedLevel++; }
void Player::enableHammer() { m_hasHammer = true; }
void Player::enableRing() { m_hasRing = true; }
void Player::setLives(int lives) {
    if (lives < 1) lives = 1;
    if (lives > INITIAL_LIVES) lives = INITIAL_LIVES;
    m_lives = lives;
}
void Player::addLives(int delta) {
    m_lives = std::clamp(m_lives + delta, 1, 99);
}
void Player::setMoveSpeedScale(float scale) {
    m_moveSpeedScale = std::clamp(scale, 0.25f, 4.0f);
}
float Player::getMoveSpeedScale() const { return m_moveSpeedScale; }
void Player::setCheatInvincible(bool enabled) { m_cheatInvincible = enabled; }
bool Player::isCheatInvincible() const { return m_cheatInvincible; }
void Player::adjustCheatSpeed(int delta) {
    m_cheatSpeedOffset = std::clamp(m_cheatSpeedOffset + delta, -12, 12);
}
int Player::getCheatSpeedOffset() const { return m_cheatSpeedOffset; }
