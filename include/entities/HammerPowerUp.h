#pragma once
#include "entities/PowerUp.h"

class HammerPowerUp : public PowerUp {
public:
    HammerPowerUp(int x, int y);
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};
