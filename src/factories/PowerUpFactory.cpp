#include "factories/PowerUpFactory.h"
#include "core/World.h"
#include "entities/LightningPowerUp.h"
#include "entities/SpeedPowerUp.h"
#include "entities/BombPowerUp.h"
#include "entities/HammerPowerUp.h"
#include "entities/RingPowerUp.h"
#include <algorithm>
#include <memory>

int PowerUpFactory::s_dropChancePercent = PowerUpFactory::DEFAULT_DROP_CHANCE_PERCENT;

void PowerUpFactory::setDropChancePercent(int percent) {
    s_dropChancePercent = std::clamp(percent, 0, 100);
}

int PowerUpFactory::getDropChancePercent() {
    return s_dropChancePercent;
}

void PowerUpFactory::trySpawn(World& world, int x, int y) {
    int dropRoll = world.randInt(100);
    if (dropRoll >= s_dropChancePercent) {
        return;
    }

    int typeRoll = world.randInt(5);
    switch (typeRoll) {
        case 0:
            world.addEntity(std::make_unique<LightningPowerUp>(x, y));
            break;
        case 1:
            world.addEntity(std::make_unique<SpeedPowerUp>(x, y));
            break;
        case 2:
            world.addEntity(std::make_unique<BombPowerUp>(x, y));
            break;
        case 3:
            world.addEntity(std::make_unique<HammerPowerUp>(x, y));
            break;
        case 4:
        default:
            world.addEntity(std::make_unique<RingPowerUp>(x, y));
            break;
    }
}

