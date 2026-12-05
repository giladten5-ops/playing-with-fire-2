#pragma once
#include <memory>
#include "interfaces/IInput.h"

enum class EntityType {
    PLAYER,
    BOMB,
    FLAME,
    POWER_UP
};

class World;

class Entity {
private:
    int m_x;
    int m_y;
    bool m_isAlive;

protected:
    void setX(int x) { m_x = x; }
    void setY(int y) { m_y = y; }

public:
    Entity(int startX, int startY);
    virtual ~Entity() = default;
    virtual std::unique_ptr<Entity> clone() const = 0;

    int getX() const { return m_x; }
    int getY() const { return m_y; }
    bool isAlive() const { return m_isAlive; }
    void destroy() { m_isAlive = false; }

    virtual char getDisplayChar() const = 0;
    virtual EntityType getType() const = 0;
    virtual void update(World& world) = 0;

    virtual bool isSolid() const { return false; }
    virtual bool stopsExplosion() const { return false; }
    virtual bool shouldExplode() const { return false; }

    virtual void handleCommand(Command /*cmd*/, World& /*world*/) {}
    virtual void onExplosionHit(World& world);
    virtual void onIntersect(Entity& /*other*/, World& /*world*/) {}
};
