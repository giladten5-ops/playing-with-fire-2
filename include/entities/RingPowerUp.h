#pragma once
#include "entities/PowerUp.h"

class RingPowerUp : public PowerUp {
public:
    RingPowerUp(int x, int y);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<RingPowerUp>(*this); }
    PowerUpType getPowerUpType() const override;
    char getDisplayChar() const override;
    void apply(Player& player) override;
};