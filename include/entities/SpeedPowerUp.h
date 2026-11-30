#pragma once
#include "entities/PowerUp.h"

class SpeedPowerUp : public PowerUp {
public:
    SpeedPowerUp(int x, int y);
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};