#include "entities/BombPowerUp.h"
#include "entities/Player.h"

BombPowerUp::BombPowerUp(int x, int y) : PowerUp(x, y) {}

PowerUpType BombPowerUp::getPowerUpType() const {
    return PowerUpType::EXTRA_BOMB;
}

void BombPowerUp::apply(Player& player) {
    player.increaseMaxBombs();
}

char BombPowerUp::getDisplayChar() const {
    return '+';
}
