#pragma once
#include "entities/Entity.h"

class Flame : public Entity {
private:
    int m_timer;
    int m_ownerId;
    int m_creditOwnerId;
    int m_rootBombUid;

public:
    Flame(int x, int y, int timer, int ownerId = -1, int creditOwnerId = -1, int rootBombUid = 0);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<Flame>(*this); }

    int getOwnerId() const;
    int getCreditOwnerId() const;
    int getRootBombUid() const;
    int getTimer() const;

    EntityType getType() const override;
    char getDisplayChar() const override;
    void update(World& world) override;

    void onExplosionHit(World& world) override;
    void onIntersect(Entity& other, World& world) override;
};
