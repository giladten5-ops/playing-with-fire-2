#include "entities/SpeedPowerUp.h"
#include "entities/Player.h"

SpeedPowerUp::SpeedPowerUp(int x, int y) : PowerUp(x, y) {}

PowerUpType SpeedPowerUp::getPowerUpType() const {
    return PowerUpType::SPEED;
}

void SpeedPowerUp::apply(Player& player) {
    player.increaseSpeed();
}

char SpeedPowerUp::getDisplayChar() const {
    return 'S';
}
