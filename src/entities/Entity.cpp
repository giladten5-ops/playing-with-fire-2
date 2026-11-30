#include "entities/Entity.h"

Entity::Entity(int startX, int startY) : m_x(startX), m_y(startY), m_isAlive(true) {}

void Entity::onExplosionHit(World& /*world*/) {
    destroy();
}

