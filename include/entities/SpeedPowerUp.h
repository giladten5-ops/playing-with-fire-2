#pragma once
#include "entities/PowerUp.h"

class SpeedPowerUp : public PowerUp {
public:
    SpeedPowerUp(int x, int y);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<SpeedPowerUp>(*this); }
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};