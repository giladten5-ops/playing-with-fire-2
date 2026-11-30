#pragma once
#include "entities/PowerUp.h"

class BombPowerUp : public PowerUp {
public:
    BombPowerUp(int x, int y);
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};