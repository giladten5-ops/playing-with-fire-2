#include "entities/HammerPowerUp.h"
#include "entities/Player.h"

HammerPowerUp::HammerPowerUp(int x, int y) : PowerUp(x, y) {}

PowerUpType HammerPowerUp::getPowerUpType() const {
    return PowerUpType::HAMMER;
}

void HammerPowerUp::apply(Player& player) {
    player.enableHammer();
}

char HammerPowerUp::getDisplayChar() const {
    return 'H';
}

