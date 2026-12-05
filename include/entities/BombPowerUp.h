#pragma once
#include "entities/PowerUp.h"

class BombPowerUp : public PowerUp {
public:
    BombPowerUp(int x, int y);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<BombPowerUp>(*this); }
    PowerUpType getPowerUpType() const override;
    void apply(Player& player) override;
    char getDisplayChar() const override;
};