#include "entities/RingPowerUp.h"
#include "entities/Player.h"

RingPowerUp::RingPowerUp(int x, int y) : PowerUp(x, y) {}

PowerUpType RingPowerUp::getPowerUpType() const {
    return PowerUpType::RING;
}

char RingPowerUp::getDisplayChar() const {
    return 'R';
}

void RingPowerUp::apply(Player& player) {
    player.enableRing();
}
