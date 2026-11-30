#pragma once
#include "entities/PowerUp.h"

class LightningPowerUp : public PowerUp {
public:
    LightningPowerUp(int x, int y);
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};