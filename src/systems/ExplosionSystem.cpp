#include "systems/ExplosionSystem.h"
#include "core/World.h"
#include "entities/Flame.h"
#include "entities/Bomb.h"
#include "factories/PowerUpFactory.h"

void ExplosionSystem::process(World& world) {
    bool hasExplodingBombs = true;
    int maxIterations = static_cast<int>(world.getEntities().size()) + 16;

    while (hasExplodingBombs && maxIterations-- > 0) {
        hasExplodingBombs = false;

        const auto& entities = world.getEntities();
        Bomb* bombToExplode = nullptr;

        for (const auto& entity : entities) {
            if (entity->isAlive() && entity->shouldExplode() && entity->getType() == EntityType::BOMB) {
                bombToExplode = static_cast<Bomb*>(entity.get());
                break;
            }
        }

        if (bombToExplode) {
            hasExplodingBombs = true;

            int bx = bombToExplode->getX();
            int by = bombToExplode->getY();
            int radius = bombToExplode->getRadius();
            int ownerId = bombToExplode->getOwnerId();
            int creditOwnerId = bombToExplode->getCreditOwnerId();
            int rootBombUid = bombToExplode->getRootBombUid();

            const int detCredit = (creditOwnerId > 0) ? creditOwnerId : ownerId;
            if (detCredit > 0) {
                world.recordBombDetonated(detCredit);
            }

            bombToExplode->destroy();

            explodeTile(world, bx, by, ownerId, creditOwnerId, rootBombUid);

            explodeInDirection(world, bx, by, 1, 0, radius, ownerId, creditOwnerId, rootBombUid);
            explodeInDirection(world, bx, by, -1, 0, radius, ownerId, creditOwnerId, rootBombUid);
            explodeInDirection(world, bx, by, 0, 1, radius, ownerId, creditOwnerId, rootBombUid);
            explodeInDirection(world, bx, by, 0, -1, radius, ownerId, creditOwnerId, rootBombUid);

            world.sync();
        }
    }
}

bool ExplosionSystem::explodeTile(World& world, int targetX, int targetY, int ownerId, int creditOwnerId, int rootBombUid) {
    if (creditOwnerId <= 0) {
        creditOwnerId = ownerId;
    }
    if (!world.isPositionValid(targetX, targetY)) {
        return false;
    }

    CellType cellType = world.getBoard().getCellType(targetX, targetY);
    if (cellType == CellType::SOLID_WALL) {
        return false;
    }

    bool explosionStopped = false;
    if (cellType == CellType::BREAKABLE_WALL) {
        world.getBoard().setCellType(targetX, targetY, CellType::EMPTY);
        if (creditOwnerId > 0) {
            world.recordWallDestroyed(creditOwnerId);
        }
        PowerUpFactory::trySpawn(world, targetX, targetY);
        explosionStopped = true;
    }

    auto entitiesHere = world.getEntitiesAt(targetX, targetY);
    for (auto* entity : entitiesHere) {
        if (world.applyExplosionHit(*entity, creditOwnerId, rootBombUid)) {
            explosionStopped = true;
        }
    }

    world.addEntity(std::make_unique<Flame>(targetX, targetY, 30, ownerId, creditOwnerId, rootBombUid));

    return !explosionStopped;
}

void ExplosionSystem::explodeInDirection(World& world, int startX, int startY, int dx, int dy, int radius, int ownerId, int creditOwnerId, int rootBombUid) {
    for (int i = 1; i <= radius; i++) {
        if (!explodeTile(world, startX + i * dx, startY + i * dy, ownerId, creditOwnerId, rootBombUid)) {
            break;
        }
    }
}

