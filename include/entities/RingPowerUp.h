#pragma once
#include "entities/PowerUp.h"

class RingPowerUp : public PowerUp {
public:
    RingPowerUp(int x, int y);
    PowerUpType getPowerUpType() const override;
    char getDisplayChar() const override;
    void apply(Player& player) override;
};