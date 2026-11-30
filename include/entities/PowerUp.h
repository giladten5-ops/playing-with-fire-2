#pragma once
#include "entities/Entity.h"

class Player;

enum class PowerUpType {
    LIGHTNING,
    SPEED,
    EXTRA_BOMB,
    HAMMER,
    RING
};

class PowerUp : public Entity {
public:
    PowerUp(int x, int y);

    EntityType getType() const override;
    void update(World& world) override;

    bool isSolid() const override;
    bool stopsExplosion() const override;

    void onExplosionHit(World& world) override;
    void onIntersect(Entity& other, World& world) override;

    virtual PowerUpType getPowerUpType() const = 0;
    virtual void apply(Player& player) = 0;
};