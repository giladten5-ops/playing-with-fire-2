#include "entities/Flame.h"
#include "core/World.h"

Flame::Flame(int x, int y, int timer, int ownerId, int creditOwnerId, int rootBombUid)
    : Entity(x, y),
      m_timer(timer),
      m_ownerId(ownerId),
      m_creditOwnerId(creditOwnerId > 0 ? creditOwnerId : ownerId),
      m_rootBombUid(rootBombUid) {}

int Flame::getOwnerId() const { return m_ownerId; }
int Flame::getCreditOwnerId() const { return m_creditOwnerId; }
int Flame::getRootBombUid() const { return m_rootBombUid; }
int Flame::getTimer() const { return m_timer; }

EntityType Flame::getType() const {
    return EntityType::FLAME;
}

char Flame::getDisplayChar() const { return '*'; }

void Flame::update(World& /*world*/) {
    if (!isAlive()) return;

    if (m_timer > 0) {
        m_timer--;
        if (m_timer == 0) {
            destroy();
        }
    }
}

void Flame::onExplosionHit(World& /*world*/) {
    // Flames pass through other flames without being destroyed
}

void Flame::onIntersect(Entity& other, World& world) {
    if (!isAlive() || !other.isAlive()) return;
    world.applyExplosionHit(other, m_creditOwnerId, m_rootBombUid);
}

