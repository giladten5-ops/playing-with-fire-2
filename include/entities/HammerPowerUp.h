#pragma once
#include "entities/PowerUp.h"

class HammerPowerUp : public PowerUp {
public:
    HammerPowerUp(int x, int y);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<HammerPowerUp>(*this); }
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};
