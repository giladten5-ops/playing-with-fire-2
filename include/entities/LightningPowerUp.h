#pragma once
#include "entities/PowerUp.h"

class LightningPowerUp : public PowerUp {
public:
    LightningPowerUp(int x, int y);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<LightningPowerUp>(*this); }
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};