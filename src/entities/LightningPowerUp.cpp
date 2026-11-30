#include "entities/LightningPowerUp.h"
#include "entities/Player.h"

LightningPowerUp::LightningPowerUp(int x, int y) : PowerUp(x, y) {}

PowerUpType LightningPowerUp::getPowerUpType() const {
    return PowerUpType::LIGHTNING;
}

void LightningPowerUp::apply(Player& player) {
    player.increaseBombRadius();
}

char LightningPowerUp::getDisplayChar() const {
    return 'L';
}
