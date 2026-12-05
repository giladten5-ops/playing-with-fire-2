#include "ai/AlphaZeroMCTS.h"
#include "ai/TacticalAnalyzer.h"
#include "entities/Bomb.h"
#include "entities/Entity.h"
#include "entities/Flame.h"
#include "entities/Player.h"
#include "entities/PowerUp.h"
#include "levels/ClassicLevel.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace {

constexpr int W = AZNetInfer::W;
constexpr int H = AZNetInfer::H;
constexpr int HW = W * H;
constexpr int DX[5] = {0, 0, 0, -1, 1}; // 0=NONE, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT
constexpr int DY[5] = {0, -1, 1, 0, 0};

Command actionToCmd(int a) {
    switch (a) {
        case 1: return Command::UP;
        case 2: return Command::DOWN;
        case 3: return Command::LEFT;
        case 4: return Command::RIGHT;
        case 5: return Command::PLACE_BOMB;
        default: return Command::NONE;
    }
}

void softmax6(const float in[6], const std::array<bool, 6>& mask, float out[6]) {
    float maxL = -std::numeric_limits<float>::infinity();
    bool anyLegal = false;
    for (int a = 0; a < 6; ++a) {
        if (mask[static_cast<size_t>(a)]) {
            anyLegal = true;
            if (in[a] > maxL) maxL = in[a];
        }
    }
    if (!anyLegal) {
        out[0] = 1.0f;
        for (int a = 1; a < 6; ++a) out[a] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int a = 0; a < 6; ++a) {
        if (mask[static_cast<size_t>(a)]) {
            out[a] = std::exp(std::clamp(in[a] - maxL, -20.0f, 20.0f));
            sum += out[a];
        } else {
            out[a] = 0.0f;
        }
    }
    if (sum <= 1e-8f) {
        int cnt = 0;
        for (int a = 0; a < 6; ++a) if (mask[static_cast<size_t>(a)]) ++cnt;
        const float u = 1.0f / static_cast<float>(std::max(1, cnt));
        for (int a = 0; a < 6; ++a) out[a] = mask[static_cast<size_t>(a)] ? u : 0.0f;
        return;
    }
    const float inv = 1.0f / sum;
    for (int a = 0; a < 6; ++a) out[a] *= inv;
}

// Ultra-fast zero-allocation tactical policy for opponent players during MCTS rollouts.
int fastSimOpponentAction(const Game& game, int oppId, std::mt19937& rng) {
    const World& world = game.getWorld();
    const Player* me = world.getPlayer(oppId);
    if (!me || !me->isAlive() || me->getCooldown() > 1) return 0;

    const Board& board = world.getBoard();
    const int mx = me->getX();
    const int my = me->getY();
    if (mx < 0 || mx >= W || my < 0 || my >= H) return 0;

    std::array<uint8_t, HW> danger{};
    std::array<uint8_t, HW> bombAt{};

    int tx = -1, ty = -1;
    int bestEnemyDist = 999;

    const auto& entities = world.getEntities();
    for (const auto& e : entities) {
        if (!e->isAlive()) continue;
        const EntityType et = e->getType();
        if (et == EntityType::BOMB) {
            const auto* b = static_cast<const Bomb*>(e.get());
            const int bx = b->getX();
            const int by = b->getY();
            if (bx >= 0 && bx < W && by >= 0 && by < H) {
                bombAt[static_cast<size_t>(by * W + bx)] = 1;
                danger[static_cast<size_t>(by * W + bx)] = std::max<uint8_t>(danger[static_cast<size_t>(by * W + bx)], 1);
                const int rad = b->getRadius();
                for (int d = 1; d <= 4; ++d) {
                    for (int step = 1; step <= rad; ++step) {
                        const int nx = bx + DX[d] * step;
                        const int ny = by + DY[d] * step;
                        if (nx < 0 || nx >= W || ny < 0 || ny >= H) break;
                        const CellType ct = board.getCellType(nx, ny);
                        if (ct == CellType::SOLID_WALL) break;
                        danger[static_cast<size_t>(ny * W + nx)] = std::max<uint8_t>(danger[static_cast<size_t>(ny * W + nx)], 1);
                        if (ct == CellType::BREAKABLE_WALL) break;
                    }
                }
            }
        } else if (et == EntityType::FLAME) {
            const int fx = e->getX();
            const int fy = e->getY();
            if (fx >= 0 && fx < W && fy >= 0 && fy < H) {
                danger[static_cast<size_t>(fy * W + fx)] = 2;
            }
        } else if (et == EntityType::PLAYER) {
            const auto* pl = static_cast<const Player*>(e.get());
            if (pl->getId() == oppId) continue;
            const int md = std::abs(pl->getX() - mx) + std::abs(pl->getY() - my);
            if (md < bestEnemyDist) {
                bestEnemyDist = md;
                tx = pl->getX();
                ty = pl->getY();
            }
        }
    }

    if (game.getSuddenDeathTimer() <= 45) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int ttd = world.getSuddenDeathTicksUntilDrop(x, y);
                if (ttd >= 0 && ttd <= 35) {
                    danger[static_cast<size_t>(y * W + x)] = 2;
                }
            }
        }
    }

    const int myIdx = my * W + mx;
    auto canStep = [&](int nx, int ny) -> bool {
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) return false;
        if (board.getCellType(nx, ny) != CellType::EMPTY) return false;
        return bombAt[static_cast<size_t>(ny * W + nx)] == 0;
    };

    if (danger[static_cast<size_t>(myIdx)] > 0) {
        // Immediate 1-step safe tile check
        std::array<int, 4> safe1{};
        int safe1Cnt = 0;
        for (int d = 1; d <= 4; ++d) {
            const int nx = mx + DX[d];
            const int ny = my + DY[d];
            if (canStep(nx, ny) && danger[static_cast<size_t>(ny * W + nx)] == 0) {
                safe1[static_cast<size_t>(safe1Cnt++)] = d;
            }
        }
        if (safe1Cnt > 0) {
            return safe1[static_cast<size_t>(rng() % safe1Cnt)];
        }
        // Short stack BFS to nearest danger==0 tile
        std::array<int, HW> dist{};
        std::array<uint8_t, HW> firstDir{};
        std::array<int, HW> q{};
        dist.fill(-1);
        int qh = 0, qt = 0;
        dist[static_cast<size_t>(myIdx)] = 0;
        for (int d = 1; d <= 4; ++d) {
            const int nx = mx + DX[d];
            const int ny = my + DY[d];
            if (!canStep(nx, ny)) continue;
            const int nIdx = ny * W + nx;
            if (danger[static_cast<size_t>(nIdx)] >= 2) continue;
            dist[static_cast<size_t>(nIdx)] = 1;
            firstDir[static_cast<size_t>(nIdx)] = static_cast<uint8_t>(d);
            q[qt++] = nIdx;
        }
        while (qh < qt) {
            const int cur = q[qh++];
            if (danger[static_cast<size_t>(cur)] == 0) {
                return firstDir[static_cast<size_t>(cur)];
            }
            if (dist[static_cast<size_t>(cur)] >= 5) continue;
            const int cx = cur % W;
            const int cy = cur / W;
            for (int d = 1; d <= 4; ++d) {
                const int nx = cx + DX[d];
                const int ny = cy + DY[d];
                if (!canStep(nx, ny)) continue;
                const int nIdx = ny * W + nx;
                if (danger[static_cast<size_t>(nIdx)] >= 2 || dist[static_cast<size_t>(nIdx)] >= 0) continue;
                dist[static_cast<size_t>(nIdx)] = dist[static_cast<size_t>(cur)] + 1;
                firstDir[static_cast<size_t>(nIdx)] = firstDir[static_cast<size_t>(cur)];
                q[qt++] = nIdx;
            }
        }
        // Fallback: any non-flame walkable step
        for (int d = 1; d <= 4; ++d) {
            const int nx = mx + DX[d];
            const int ny = my + DY[d];
            if (canStep(nx, ny) && danger[static_cast<size_t>(ny * W + nx)] < 2) return d;
        }
        return 0;
    }

    // Safe position: consider placing bomb if escape exists
    const int avail = std::max(0, me->getMaxBombs() - world.countBombsForOwner(oppId));
    if (avail > 0 && bombAt[static_cast<size_t>(myIdx)] == 0) {
        const int rad = me->getBombRadius();
        bool adjWall = false;
        for (int d = 1; d <= 4; ++d) {
            const int nx = mx + DX[d];
            const int ny = my + DY[d];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H && board.getCellType(nx, ny) == CellType::BREAKABLE_WALL) {
                adjWall = true;
                break;
            }
        }
        const bool enemyClose = (bestEnemyDist <= std::min(rad + 1, 4));
        if (enemyClose || (adjWall && (rng() % 100) < 50)) {
            // Verify safe escape ignoring new bomb's blast cross within 4 steps
            auto inNewBlast = [&](int x, int y) -> bool {
                if (x == mx && std::abs(y - my) <= rad) {
                    const int step = (y > my) ? 1 : -1;
                    for (int yy = my; yy != y; yy += step) {
                        if (board.getCellType(mx, yy) != CellType::EMPTY) return false;
                    }
                    return true;
                }
                if (y == my && std::abs(x - mx) <= rad) {
                    const int step = (x > mx) ? 1 : -1;
                    for (int xx = mx; xx != x; xx += step) {
                        if (board.getCellType(xx, my) != CellType::EMPTY) return false;
                    }
                    return true;
                }
                return false;
            };
            std::array<int, HW> vis{};
            std::array<int, HW> q{};
            int qh = 0, qt = 0;
            vis[static_cast<size_t>(myIdx)] = 1;
            q[qt++] = myIdx;
            bool foundEscape = false;
            while (qh < qt) {
                const int cur = q[qh++];
                const int cx = cur % W;
                const int cy = cur / W;
                if (cur != myIdx && danger[static_cast<size_t>(cur)] == 0 && !inNewBlast(cx, cy)) {
                    foundEscape = true;
                    break;
                }
                if (vis[static_cast<size_t>(cur)] >= 5) continue;
                for (int d = 1; d <= 4; ++d) {
                    const int nx = cx + DX[d];
                    const int ny = cy + DY[d];
                    if (!canStep(nx, ny)) continue;
                    const int nIdx = ny * W + nx;
                    if (vis[static_cast<size_t>(nIdx)] != 0 || danger[static_cast<size_t>(nIdx)] >= 2) continue;
                    vis[static_cast<size_t>(nIdx)] = vis[static_cast<size_t>(cur)] + 1;
                    q[qt++] = nIdx;
                }
            }
            if (foundEscape) return 5;
        }
    }

    // Move toward target / open safe tile
    std::array<int, 4> safeDirs{};
    int safeCnt = 0;
    int bestMove = 0;
    int bestScore = 9999;
    for (int d = 1; d <= 4; ++d) {
        const int nx = mx + DX[d];
        const int ny = my + DY[d];
        if (!canStep(nx, ny) || danger[static_cast<size_t>(ny * W + nx)] > 0) continue;
        safeDirs[static_cast<size_t>(safeCnt++)] = d;
        if (tx >= 0) {
            const int md = std::abs(nx - tx) + std::abs(ny - ty);
            if (md < bestScore) {
                bestScore = md;
                bestMove = d;
            }
        }
    }
    if (safeCnt == 0) return 0;
    if (bestMove != 0 && (rng() % 100) < 75) return bestMove;
    return safeDirs[static_cast<size_t>(rng() % safeCnt)];
}

void stepDecisionInternal(
    Game& game,
    int playerId,
    int action,
    std::mt19937& rng,
    bool& outWon,
    bool& outDied
) {
    outWon = false;
    outDied = false;
    const Command cmd0 = actionToCmd(action);
    const int maxTicks = (action == 5) ? 2 : (action == 0 ? 4 : 6);
    bool movedAny = false;

    for (int t = 0; t < maxTicks; ++t) {
        std::vector<PlayerCommand> extra;
        for (const auto& e : game.getWorld().getEntities()) {
            if (!e->isAlive() || e->getType() != EntityType::PLAYER) continue;
            const auto* pl = static_cast<const Player*>(e.get());
            if (pl->getId() == playerId || pl->isBot()) continue;
            if (pl->getCooldown() <= 1) {
                const int oppAct = fastSimOpponentAction(game, pl->getId(), rng);
                if (oppAct != 0) {
                    extra.push_back({pl->getId(), actionToCmd(oppAct)});
                }
            }
        }

        StepResult sr = game.step(playerId, t == 0 ? cmd0 : Command::NONE, extra);
        outWon |= sr.won;
        outDied |= sr.died;
        movedAny |= sr.moved;

        if (sr.isDone || outWon || outDied) {
            break;
        }
        PlayerInfo p = game.getPlayerInfo(playerId);
        if (!p.isAlive) {
            outDied = true;
            break;
        }
        if (t == 0 && (sr.bombPlaced || sr.bombPushed)) {
            if (p.cooldown <= 1) break;
        } else if (movedAny) {
            if (p.cooldown <= 1) break;
        } else if (t >= 3) {
            break;
        }
    }
}

struct MCTSNode {
    std::array<int, 6> visits{};
    std::array<float, 6> valueSum{};
    std::array<float, 6> prior{};
    std::array<bool, 6> legal{};
    std::array<int, 6> children{}; // -1 if unexpanded
    int totalVisits = 0;
    bool expanded = false;
    bool terminal = false;
    float terminalValue = 0.0f;

    MCTSNode() {
        children.fill(-1);
    }
};

float clampVal(float v) {
    return std::clamp(v, -1.0f, 1.0f);
}

void setupKillCage5x4(Game& game, std::mt19937& rng, bool swapSpawns) {
    game.clearBoard();
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x < 5 || x > 9 || y < 5 || y > 8) {
                game.setSolidWall(x, y, true);
            }
        }
    }
    for (int y = 5; y <= 8; ++y) {
        for (int x = 5; x <= 9; ++x) {
            const bool p1Safe = (x <= 6 && y == 5) || (x == 5 && y <= 6);
            const bool p2Safe = (x >= 8 && y == 8) || (x == 9 && y >= 7);
            if (p1Safe || p2Safe) continue;
            if ((rng() % 100) < 20) {
                game.addBreakableWall(x, y);
            }
        }
    }
    game.addPlayer(swapSpawns ? 9 : 5, swapSpawns ? 8 : 5, 1, false);
    game.addPlayer(swapSpawns ? 5 : 9, swapSpawns ? 5 : 8, 2, false);
    for (int pid = 1; pid <= 2; ++pid) {
        game.setPlayerLives(pid, 2);
        game.givePlayerPowerUp(pid, "B");
        game.givePlayerPowerUp(pid, "B");
        game.givePlayerPowerUp(pid, "L");
        game.givePlayerPowerUp(pid, "L");
        game.givePlayerPowerUp(pid, "H");
    }
    game.setSuddenDeathTimer(250);
}

} // namespace

AlphaZeroEngine::AlphaZeroEngine(uint32_t seed) : m_rng(seed) {}

bool AlphaZeroEngine::loadModel(const std::string& path) {
    return m_net.load(path);
}

void AlphaZeroEngine::inferRaw(
    const float* obs19,
    const float* scalars20,
    int px,
    int py,
    float outLogits[6],
    float& outValue
) const {
    m_net.forward(obs19, scalars20, px, py, outLogits, outValue);
}

void AlphaZeroEngine::extractFeatures(const Game& game, int playerId, AZFeatures& out) {
    std::fill(out.obs19.begin(), out.obs19.end(), 0.0f);
    std::fill(out.scalars.begin(), out.scalars.end(), 0.0f);

    PlayerInfo pinfo = game.getPlayerInfo(playerId);
    game.fillState(playerId, out.obs19.data(), static_cast<size_t>(17 * HW));

    TacticalAnalysisResult res = TacticalAnalyzer::analyze(
        out.obs19.data(), 17, H, W,
        pinfo.isAlive, pinfo.x, pinfo.y,
        pinfo.hasRing, pinfo.hasHammer, pinfo.bombRadius,
        pinfo.availBombs, pinfo.speedLevel, pinfo.cooldown
    );

    std::copy(res.reachMap.begin(), res.reachMap.end(), out.obs19.begin() + 17 * HW);
    std::copy(res.bombMap.begin(), res.bombMap.end(), out.obs19.begin() + 18 * HW);

    out.px = pinfo.x;
    out.py = pinfo.y;
    out.myLives = pinfo.isAlive ? pinfo.lives : 0;
    out.escapeAction = res.escapeAction;
    out.huntAction = res.huntAction;
    out.bombTargetsHere = res.bombTargetsHere;
    out.enemyTargetsHere = res.enemyTargetsHere;
    out.trappedEnemiesCount = res.trappedEnemiesCount;
    out.totalEnemySafeTiles = res.totalEnemySafeTiles;
    out.safeReachableCount = res.safeReachableCount;
    out.activeBombsCount = res.activeBombsCount;
    out.inDanger = res.inDanger;
    out.safeEscapeFromHere = res.safeEscapeFromHere;
    out.enemyInZoningRange = res.enemyInZoningRange;
    out.trapBombHere = res.trapBombHere;
    out.hasClosestSite = res.hasClosestBombingSite;
    out.closestSiteDist = res.hasClosestBombingSite ? res.closestBombingSite.dist : 99;
    out.activeOwnBombs = std::max(0, pinfo.maxBombs - pinfo.availBombs);
    out.localActiveBombs = res.activeBombsCount;
    out.enemySpaceCompressedHere = res.enemySpaceCompressedHere;

    // Collect enemy stats & board stats
    const World& world = game.getWorld();
    const Board& board = world.getBoard();
    out.breakableWalls = world.countBreakableWalls();

    int enemyLivesSum = 0;
    int enemiesAlive = 0;
    int minEnemyLives = 99;
    int minManh = 30;
    int nearestEnemyX = -1;
    int nearestEnemyY = -1;
    std::vector<std::pair<int, int>> enemyPositions;

    for (const auto& e : world.getEntities()) {
        if (!e->isAlive() || e->getType() != EntityType::PLAYER) continue;
        const auto* pl = static_cast<const Player*>(e.get());
        if (pl->getId() == playerId) continue;
        ++enemiesAlive;
        const int lv = pl->getLives();
        enemyLivesSum += lv;
        if (lv < minEnemyLives) minEnemyLives = lv;
        enemyPositions.emplace_back(pl->getX(), pl->getY());
        if (pinfo.isAlive) {
            const int md = std::abs(pl->getX() - pinfo.x) + std::abs(pl->getY() - pinfo.y);
            if (md < minManh) {
                minManh = md;
                nearestEnemyX = pl->getX();
                nearestEnemyY = pl->getY();
            }
        }
    }
    out.enemyLivesSum = enemyLivesSum;
    out.enemiesAlive = enemiesAlive;
    out.minEnemyLives = (enemiesAlive > 0) ? minEnemyLives : 0;
    out.minEnemyManhattan = minManh;

    // Build bomb grid & powerup grid; check sliding attack bombs
    std::array<bool, HW> hasBomb{};
    std::array<bool, HW> usefulPu{};
    bool slidingAtk = false;
    for (const auto& e : world.getEntities()) {
        if (!e->isAlive()) continue;
        const EntityType et = e->getType();
        if (et == EntityType::BOMB) {
            const auto* b = static_cast<const Bomb*>(e.get());
            const int bx = b->getX(), by = b->getY();
            if (bx >= 0 && bx < W && by >= 0 && by < H) {
                hasBomb[static_cast<size_t>(by * W + bx)] = true;
            }
            if (b->getOwnerId() == playerId && b->isSliding()) {
                for (const auto& ep : enemyPositions) {
                    if (std::abs(bx - ep.first) + std::abs(by - ep.second) <= 6) {
                        slidingAtk = true;
                        break;
                    }
                }
            }
        } else if (et == EntityType::POWER_UP) {
            const auto* pu = static_cast<const PowerUp*>(e.get());
            const PowerUpType pt = pu->getPowerUpType();
            const bool useful = (pt != PowerUpType::SPEED) || (pinfo.speedLevel < 2);
            if (useful) {
                const int ux = pu->getX(), uy = pu->getY();
                if (ux >= 0 && ux < W && uy >= 0 && uy < H) {
                    usefulPu[static_cast<size_t>(uy * W + ux)] = true;
                }
            }
        }
    }
    out.slidingAttackBomb = slidingAtk;

    // Count blocked/dangerous neighbors around nearest enemy (tight-box pressure)
    int covered = 0;
    if (nearestEnemyX >= 0 && nearestEnemyY >= 0) {
        for (int d = 1; d <= 4; ++d) {
            const int nx = nearestEnemyX + DX[d];
            const int ny = nearestEnemyY + DY[d];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) {
                ++covered;
                continue;
            }
            const int nIdx = ny * W + nx;
            if (board.getCellType(nx, ny) != CellType::EMPTY ||
                hasBomb[static_cast<size_t>(nIdx)] ||
                out.obs19[static_cast<size_t>(3 * HW + nIdx)] > 0.1f ||
                out.obs19[static_cast<size_t>(4 * HW + nIdx)] > 0.1f) {
                ++covered;
            }
        }
    }
    out.enemyEscapeNeighborsCovered = covered;

    // Stack BFS to nearest useful powerup
    out.minPowerupDist = 99;
    out.minPowerupDir = 0;
    if (pinfo.isAlive && pinfo.x >= 0 && pinfo.x < W && pinfo.y >= 0 && pinfo.y < H) {
        std::array<int, HW> pdist{};
        std::array<uint8_t, HW> firstDir{};
        std::array<int, HW> pq{};
        pdist.fill(-1);
        int qh = 0, qt = 0;
        const int sIdx = pinfo.y * W + pinfo.x;
        pdist[static_cast<size_t>(sIdx)] = 0;
        for (int d = 1; d <= 4; ++d) {
            const int nx = pinfo.x + DX[d];
            const int ny = pinfo.y + DY[d];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            if (board.getCellType(nx, ny) != CellType::EMPTY) continue;
            const int nIdx = ny * W + nx;
            if (hasBomb[static_cast<size_t>(nIdx)] || out.obs19[static_cast<size_t>(4 * HW + nIdx)] > 0.1f) continue;
            pdist[static_cast<size_t>(nIdx)] = 1;
            firstDir[static_cast<size_t>(nIdx)] = static_cast<uint8_t>(d);
            pq[qt++] = nIdx;
        }
        while (qh < qt) {
            const int cur = pq[qh++];
            if (usefulPu[static_cast<size_t>(cur)]) {
                out.minPowerupDist = pdist[static_cast<size_t>(cur)];
                out.minPowerupDir = firstDir[static_cast<size_t>(cur)];
                break;
            }
            if (pdist[static_cast<size_t>(cur)] >= 10) continue;
            const int cx = cur % W;
            const int cy = cur / W;
            for (int d = 1; d <= 4; ++d) {
                const int nx = cx + DX[d];
                const int ny = cy + DY[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                if (board.getCellType(nx, ny) != CellType::EMPTY) continue;
                const int nIdx = ny * W + nx;
                if (pdist[static_cast<size_t>(nIdx)] >= 0 ||
                    hasBomb[static_cast<size_t>(nIdx)] ||
                    out.obs19[static_cast<size_t>(4 * HW + nIdx)] > 0.1f) continue;
                pdist[static_cast<size_t>(nIdx)] = pdist[static_cast<size_t>(cur)] + 1;
                firstDir[static_cast<size_t>(nIdx)] = firstDir[static_cast<size_t>(cur)];
                pq[qt++] = nIdx;
            }
        }
    }

    // 1. Multi-source Voronoi territory over walkable empty tiles
    int myVor = 0, enVor = 0;
    if (pinfo.isAlive && !enemyPositions.empty()) {
        std::array<int, HW> dist;
        std::array<int, HW> owner; // 0=unvisited, 1=me, 2=enemy, 3=tie
        dist.fill(999);
        owner.fill(0);
        std::deque<int> q;

        const int myIdx = pinfo.y * W + pinfo.x;
        if (myIdx >= 0 && myIdx < HW) {
            dist[static_cast<size_t>(myIdx)] = 0;
            owner[static_cast<size_t>(myIdx)] = 1;
            q.push_back(myIdx);
        }
        for (const auto& ep : enemyPositions) {
            const int eIdx = ep.second * W + ep.first;
            if (eIdx >= 0 && eIdx < HW && owner[static_cast<size_t>(eIdx)] == 0) {
                dist[static_cast<size_t>(eIdx)] = 0;
                owner[static_cast<size_t>(eIdx)] = 2;
                q.push_back(eIdx);
            }
        }
        while (!q.empty()) {
            const int cur = q.front();
            q.pop_front();
            const int cx = cur % W;
            const int cy = cur / W;
            const int nd = dist[static_cast<size_t>(cur)] + 1;
            const int co = owner[static_cast<size_t>(cur)];
            for (int d = 1; d <= 4; ++d) {
                const int nx = cx + DX[d];
                const int ny = cy + DY[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                const int nIdx = ny * W + nx;
                if (board.getCellType(nx, ny) != CellType::EMPTY) continue;
                if (hasBomb[static_cast<size_t>(nIdx)]) continue;
                if (dist[static_cast<size_t>(nIdx)] > nd) {
                    dist[static_cast<size_t>(nIdx)] = nd;
                    owner[static_cast<size_t>(nIdx)] = co;
                    q.push_back(nIdx);
                } else if (dist[static_cast<size_t>(nIdx)] == nd && owner[static_cast<size_t>(nIdx)] != co) {
                    owner[static_cast<size_t>(nIdx)] = 3;
                }
            }
        }
        for (int i = 0; i < HW; ++i) {
            if (owner[static_cast<size_t>(i)] == 1) ++myVor;
            else if (owner[static_cast<size_t>(i)] == 2) ++enVor;
        }
    }
    out.myVoronoi = myVor;
    out.enemyVoronoi = enVor;

    // 2. Breach distance to nearest enemy (empty=1, breakable/bomb=3, solid=blocked)
    int bestBreach = 30;
    if (pinfo.isAlive && !enemyPositions.empty()) {
        std::array<int, HW> bdist;
        bdist.fill(999);
        // Simple 0-1-like multi-bucket Dijkstra using deque/priority
        struct QN { int d, idx; };
        std::vector<QN> heap;
        heap.reserve(64);
        const int sIdx = pinfo.y * W + pinfo.x;
        bdist[static_cast<size_t>(sIdx)] = 0;
        heap.push_back({0, sIdx});

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), [](const QN& a, const QN& b) { return a.d > b.d; });
            const QN cur = heap.back();
            heap.pop_back();
            if (cur.d > bdist[static_cast<size_t>(cur.idx)]) continue;
            const int cx = cur.idx % W;
            const int cy = cur.idx / W;
            for (int d = 1; d <= 4; ++d) {
                const int nx = cx + DX[d];
                const int ny = cy + DY[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                const CellType ct = board.getCellType(nx, ny);
                if (ct == CellType::SOLID_WALL) continue;
                const int nIdx = ny * W + nx;
                const int stepCost = (ct == CellType::BREAKABLE_WALL || hasBomb[static_cast<size_t>(nIdx)]) ? 3 : 1;
                const int nd = cur.d + stepCost;
                if (nd < bdist[static_cast<size_t>(nIdx)]) {
                    bdist[static_cast<size_t>(nIdx)] = nd;
                    heap.push_back({nd, nIdx});
                    std::push_heap(heap.begin(), heap.end(), [](const QN& a, const QN& b) { return a.d > b.d; });
                }
            }
        }
        for (const auto& ep : enemyPositions) {
            const int eIdx = ep.second * W + ep.first;
            bestBreach = std::min(bestBreach, bdist[static_cast<size_t>(eIdx)]);
        }
    }
    out.breachDist = bestBreach;

    // Populate Own-Bomb Space Coverage & Exact Fuse-Time-Aware Enemy Escape Solver
    std::array<int, HW> bombMinTimer;
    bombMinTimer.fill(9999);
    struct SimBomb {
        int x, y, radius, timer;
        bool fromMe;
    };
    std::vector<SimBomb> simBombs;
    simBombs.reserve(16);
    std::array<int, HW> tileTTE;
    tileTTE.fill(9999);
    std::array<bool, HW> ownBlast{};

    for (const auto& e : world.getEntities()) {
        if (!e->isAlive()) continue;
        const EntityType et = e->getType();
        if (et == EntityType::FLAME) {
            const auto* fl = static_cast<const Flame*>(e.get());
            const int fx = fl->getX(), fy = fl->getY();
            if (fx >= 0 && fx < W && fy >= 0 && fy < H) {
                const size_t fIdx = static_cast<size_t>(fy * W + fx);
                tileTTE[fIdx] = 0;
                if (fl->getOwnerId() == playerId || fl->getCreditOwnerId() == playerId) {
                    ownBlast[fIdx] = true;
                }
            }
        } else if (et == EntityType::BOMB) {
            const auto* b = static_cast<const Bomb*>(e.get());
            const int bx = b->getX(), by = b->getY();
            const int bTimer = std::max(1, b->getTimer());
            const bool isMine = (b->getOwnerId() == playerId || b->getCreditOwnerId() == playerId);
            if (bx >= 0 && bx < W && by >= 0 && by < H) {
                const size_t bIdx = static_cast<size_t>(by * W + bx);
                bombMinTimer[bIdx] = std::min(bombMinTimer[bIdx], bTimer);
            }
            simBombs.push_back({bx, by, b->getRadius(), bTimer, isMine});
            if (b->isSliding()) {
                int sx = bx, sy = by;
                const int sdx = b->getSlideDx(), sdy = b->getSlideDy();
                if (sdx != 0 || sdy != 0) {
                    for (int s = 1; s <= 5; ++s) {
                        sx += sdx;
                        sy += sdy;
                        if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;
                        if (board.getCellType(sx, sy) != CellType::EMPTY) break;
                        if (hasBomb[static_cast<size_t>(sy * W + sx)]) break;
                        simBombs.push_back({sx, sy, b->getRadius(), bTimer, isMine});
                    }
                }
            }
        }
    }

    if (game.getSuddenDeathTimer() <= 60) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int ttd = world.getSuddenDeathTicksUntilDrop(x, y);
                if (ttd >= 0 && ttd <= 45) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    tileTTE[idx] = std::min(tileTTE[idx], ttd);
                }
            }
        }
    }

    if (!simBombs.empty()) {
        auto clearRay = [&](int x0, int y0, int x1, int y1) -> bool {
            const int dx = (x1 > x0) ? 1 : ((x1 < x0) ? -1 : 0);
            const int dy = (y1 > y0) ? 1 : ((y1 < y0) ? -1 : 0);
            int cx = x0 + dx, cy = y0 + dy;
            while (cx != x1 || cy != y1) {
                if (board.getCellType(cx, cy) != CellType::EMPTY) return false;
                cx += dx;
                cy += dy;
            }
            return true;
        };
        bool changed = true;
        int maxIter = static_cast<int>(simBombs.size()) + 1;
        while (changed && maxIter-- > 0) {
            changed = false;
            for (size_t i = 0; i < simBombs.size(); ++i) {
                for (size_t j = 0; j < simBombs.size(); ++j) {
                    if (i == j) continue;
                    const bool alX = (simBombs[i].x == simBombs[j].x && std::abs(simBombs[i].y - simBombs[j].y) <= simBombs[i].radius);
                    const bool alY = (simBombs[i].y == simBombs[j].y && std::abs(simBombs[i].x - simBombs[j].x) <= simBombs[i].radius);
                    if (!(alX || alY) || !clearRay(simBombs[i].x, simBombs[i].y, simBombs[j].x, simBombs[j].y)) continue;
                    if (simBombs[i].timer < simBombs[j].timer) {
                        simBombs[j].timer = simBombs[i].timer;
                        changed = true;
                    }
                    if (simBombs[i].fromMe && !simBombs[j].fromMe) {
                        simBombs[j].fromMe = true;
                        changed = true;
                    }
                }
            }
        }
        for (const auto& sb : simBombs) {
            if (sb.x >= 0 && sb.x < W && sb.y >= 0 && sb.y < H) {
                const size_t sIdx = static_cast<size_t>(sb.y * W + sb.x);
                tileTTE[sIdx] = std::min(tileTTE[sIdx], sb.timer);
                if (sb.fromMe) ownBlast[sIdx] = true;
            }
            for (int d = 1; d <= 4; ++d) {
                for (int r = 1; r <= sb.radius; ++r) {
                    const int nx = sb.x + DX[d] * r;
                    const int ny = sb.y + DY[d] * r;
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) break;
                    const CellType ct = board.getCellType(nx, ny);
                    if (ct == CellType::SOLID_WALL) break;
                    const size_t nIdx = static_cast<size_t>(ny * W + nx);
                    tileTTE[nIdx] = std::min(tileTTE[nIdx], sb.timer);
                    if (sb.fromMe) ownBlast[nIdx] = true;
                    if (ct == CellType::BREAKABLE_WALL) break;
                }
            }
        }
    }

    int exactTotalSafe = 0;
    int exactMinSafe = (enemiesAlive > 0) ? 99 : 0;
    int exactTrapped = 0;
    int enDangerCnt = 0;
    float maxEnUrgency = 0.0f;
    float maxOwnCov = 0.0f;
    int ownTrapped = 0;
    int ownDangerCnt = 0;
    float maxOwnUrgency = 0.0f;

    for (const auto& e : world.getEntities()) {
        if (!e->isAlive() || e->getType() != EntityType::PLAYER) continue;
        const auto* pl = static_cast<const Player*>(e.get());
        if (pl->getId() == playerId) continue;
        const int ex = pl->getX(), ey = pl->getY();
        if (ex < 0 || ex >= W || ey < 0 || ey >= H) continue;
        const size_t eIdx = static_cast<size_t>(ey * W + ex);

        if (tileTTE[eIdx] < 9999) {
            ++enDangerCnt;
            const float urg = 1.0f - std::clamp(static_cast<float>(tileTTE[eIdx]) / 90.0f, 0.0f, 1.0f);
            if (urg > maxEnUrgency) maxEnUrgency = urg;
            if (ownBlast[eIdx]) {
                ++ownDangerCnt;
                if (urg > maxOwnUrgency) maxOwnUrgency = urg;
            }
        }

        // BFS 1: Unbombed walkable space around enemy & fraction covered by ownBlast
        int baseCount = 0;
        int coveredByOwn = 0;
        {
            std::array<int, HW> uDist;
            uDist.fill(-1);
            std::array<int, HW> uQ{};
            int uqh = 0, uqt = 0;
            uDist[eIdx] = 0;
            uQ[uqt++] = static_cast<int>(eIdx);
            ++baseCount;
            if (ownBlast[eIdx]) ++coveredByOwn;
            while (uqh < uqt) {
                const int cur = uQ[uqh++];
                const int cd = uDist[static_cast<size_t>(cur)];
                if (cd >= 8) continue;
                const int cx = cur % W;
                const int cy = cur / W;
                for (int d = 1; d <= 4; ++d) {
                    const int nx = cx + DX[d];
                    const int ny = cy + DY[d];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    const size_t nIdx = static_cast<size_t>(ny * W + nx);
                    if (uDist[nIdx] >= 0) continue;
                    if (board.getCellType(nx, ny) != CellType::EMPTY) continue;
                    uDist[nIdx] = cd + 1;
                    ++baseCount;
                    if (ownBlast[nIdx]) ++coveredByOwn;
                    uQ[uqt++] = static_cast<int>(nIdx);
                }
            }
        }
        const float ownCov = static_cast<float>(coveredByOwn) / static_cast<float>(std::max(1, baseCount));
        if (ownCov > maxOwnCov) maxOwnCov = ownCov;

        // BFS 2: Exact fuse-timed escape using tileTTE (maxSteps = 8)
        const int moveCd = std::max(2, pl->getMoveCooldownMax());
        const int initCd = std::max(0, pl->getCooldown());
        const bool ringPass = pl->hasRing() && !pl->hasHammer();

        int safeTiles = 0;
        if (tileTTE[eIdx] > initCd) {
            std::array<int, HW> bfsDist;
            bfsDist.fill(-1);
            std::array<int, HW> bfsQ{};
            int qh = 0, qt = 0;
            bfsDist[eIdx] = 0;
            bfsQ[qt++] = static_cast<int>(eIdx);
            if (tileTTE[eIdx] == 9999) {
                ++safeTiles;
            }
            while (qh < qt) {
                const int cur = bfsQ[qh++];
                const int cd = bfsDist[static_cast<size_t>(cur)];
                if (cd >= 8) continue;
                const int cx = cur % W;
                const int cy = cur / W;
                const int nextDist = cd + 1;
                const int arrivalNeed = initCd + nextDist * moveCd + 2;
                for (int d = 1; d <= 4; ++d) {
                    const int nx = cx + DX[d];
                    const int ny = cy + DY[d];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    const size_t nIdx = static_cast<size_t>(ny * W + nx);
                    if (bfsDist[nIdx] >= 0) continue;
                    if (board.getCellType(nx, ny) != CellType::EMPTY) continue;
                    if (hasBomb[nIdx] && !(ringPass && bombMinTimer[nIdx] > 20)) continue;
                    if (tileTTE[nIdx] <= arrivalNeed) continue;
                    bfsDist[nIdx] = nextDist;
                    if (tileTTE[nIdx] == 9999) ++safeTiles;
                    bfsQ[qt++] = static_cast<int>(nIdx);
                }
            }
        }
        exactTotalSafe += safeTiles;
        if (safeTiles < exactMinSafe) exactMinSafe = safeTiles;
        if (safeTiles == 0) ++exactTrapped;
        if (safeTiles == 0 && coveredByOwn > 0) ++ownTrapped;
    }

    out.exactTotalEnemySafe = exactTotalSafe;
    out.exactMinEnemySafe = (enemiesAlive > 0) ? exactMinSafe : 0;
    out.exactTrappedEnemies = exactTrapped;
    out.enemyInDangerCount = enDangerCnt;
    out.maxEnemyDangerUrgency = maxEnUrgency;
    out.maxOwnEnemyCoverage = maxOwnCov;
    out.ownTrappedEnemies = ownTrapped;
    out.ownEnemyInDangerCount = ownDangerCnt;
    out.maxOwnEnemyDangerUrgency = maxOwnUrgency;

    // Populate the 20 normalized flip/rotation-invariant scalars
    const float vorDenom = static_cast<float>(std::max(1, myVor + enVor));
    const float vorDiff = static_cast<float>(myVor - enVor) / vorDenom;
    const float sdUrgency = 1.0f - std::clamp(static_cast<float>(game.getSuddenDeathTimer()) / 1200.0f, 0.0f, 1.0f);

    out.scalars[0] = std::clamp(static_cast<float>(out.myLives) / 3.0f, 0.0f, 1.0f);
    out.scalars[1] = std::clamp(static_cast<float>(out.minEnemyLives) / 3.0f, 0.0f, 1.0f);
    out.scalars[2] = std::clamp(static_cast<float>(enemiesAlive) / 3.0f, 0.0f, 1.0f);
    out.scalars[3] = std::clamp(static_cast<float>(pinfo.availBombs) / 4.0f, 0.0f, 1.0f);
    out.scalars[4] = std::clamp(static_cast<float>(pinfo.maxBombs) / 4.0f, 0.0f, 1.0f);
    out.scalars[5] = std::clamp(static_cast<float>(pinfo.bombRadius) / 5.0f, 0.0f, 1.0f);
    out.scalars[6] = std::clamp(static_cast<float>(pinfo.speedLevel) / 2.0f, 0.0f, 1.0f);
    out.scalars[7] = pinfo.hasHammer ? 1.0f : 0.0f;
    out.scalars[8] = pinfo.hasRing ? 1.0f : 0.0f;
    out.scalars[9] = res.inDanger ? 1.0f : 0.0f;
    out.scalars[10] = res.safeEscapeFromHere ? 1.0f : 0.0f;
    out.scalars[11] = std::clamp(static_cast<float>(res.safeReachableCount) / 60.0f, 0.0f, 1.0f);
    out.scalars[12] = std::clamp(static_cast<float>(out.exactTotalEnemySafe) / 60.0f, 0.0f, 1.0f);
    out.scalars[13] = std::clamp(static_cast<float>(out.exactTrappedEnemies) / 3.0f, 0.0f, 1.0f);
    out.scalars[14] = std::clamp(vorDiff, -1.0f, 1.0f);
    out.scalars[15] = std::clamp(static_cast<float>(minManh) / 28.0f, 0.0f, 1.0f);
    out.scalars[16] = std::clamp(static_cast<float>(bestBreach) / 30.0f, 0.0f, 1.0f);
    out.scalars[17] = std::clamp(static_cast<float>(res.enemySpaceCompressedHere) / 10.0f, 0.0f, 1.0f);
    out.scalars[18] = res.trapBombHere ? 1.0f : 0.0f;
    out.scalars[19] = sdUrgency;

    // Compute clean legal/safe action mask (unchained multi-bomb pincer support)
    out.legalMask.fill(false);
    const bool safeBombOk = res.canPlaceBomb && res.safeEscapeFromHere;

    if (!pinfo.isAlive) {
        out.legalMask[0] = true;
        out.heuristicPrior[0] = 1.0f;
        return;
    }

    if (res.inDanger) {
        for (int m : res.safeEscapeMoves) {
            if (m >= 1 && m <= 4) out.legalMask[static_cast<size_t>(m)] = true;
        }
        for (int m : res.tacticalPushActions) {
            if (m >= 1 && m <= 4) out.legalMask[static_cast<size_t>(m)] = true;
        }
        if (res.escapeAction >= 1 && res.escapeAction <= 4) {
            out.legalMask[static_cast<size_t>(res.escapeAction)] = true;
        }
        if (safeBombOk && (res.enemyTargetsHere > 0 || res.enemySpaceCompressedHere > 0 ||
                           res.trapBombHere || (out.minEnemyManhattan <= 5 && out.activeOwnBombs < 3))) {
            out.legalMask[5] = true;
        }
        bool anyDir = out.legalMask[1] || out.legalMask[2] || out.legalMask[3] || out.legalMask[4];
        if (!anyDir) {
            for (int m : res.validMoves) {
                if (m >= 1 && m <= 4) {
                    out.legalMask[static_cast<size_t>(m)] = true;
                    anyDir = true;
                }
            }
        }
        if (!anyDir && !out.legalMask[5]) out.legalMask[0] = true;
    } else {
        for (int m : res.validMoves) {
            if (m >= 1 && m <= 4) out.legalMask[static_cast<size_t>(m)] = true;
        }
        for (int m : res.safeTransitMoves) {
            if (m >= 1 && m <= 4) out.legalMask[static_cast<size_t>(m)] = true;
        }
        for (int m : res.tacticalPushActions) {
            if (m >= 1 && m <= 4) out.legalMask[static_cast<size_t>(m)] = true;
        }
        if (safeBombOk && (res.bombTargetsHere > 0 || res.enemyTargetsHere > 0 ||
                           res.enemySpaceCompressedHere > 0 || res.trapBombHere ||
                           res.enemyInZoningRange ||
                           (out.minEnemyManhattan <= 6 && out.breakableWalls <= 8))) {
            out.legalMask[5] = true;
        }
        bool anyAct = out.legalMask[1] || out.legalMask[2] || out.legalMask[3] ||
                      out.legalMask[4] || out.legalMask[5];
        if (!anyAct || (out.localActiveBombs > 0 && out.minEnemyManhattan <= 4)) {
            out.legalMask[0] = true;
        }
    }

    // Sudden Death Crush Immunity: prevent stepping onto active/imminent SD drop tiles & prioritize evacuation
    bool sdEvacuate = false;
    int curEffTTD = 9999;
    if (game.getSuddenDeathTimer() <= 60 && pinfo.x >= 0 && pinfo.y >= 0) {
        const bool onSD = world.isSuddenDeathTile(pinfo.x, pinfo.y);
        const int rawTTD = world.getSuddenDeathTicksUntilDrop(pinfo.x, pinfo.y);
        curEffTTD = (rawTTD < 0) ? 9999 : (onSD ? 0 : rawTTD);
        sdEvacuate = onSD || (rawTTD >= 0 && rawTTD <= 36);

        bool hasSafeNonSD = false;
        for (int m = 1; m <= 4; ++m) {
            if (!out.legalMask[static_cast<size_t>(m)]) continue;
            const int nx = pinfo.x + DX[m];
            const int ny = pinfo.y + DY[m];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            const int ttdN = world.getSuddenDeathTicksUntilDrop(nx, ny);
            if (!world.isSuddenDeathTile(nx, ny) && (ttdN < 0 || ttdN > 20)) {
                hasSafeNonSD = true;
                break;
            }
        }
        if (hasSafeNonSD) {
            for (int m = 1; m <= 4; ++m) {
                if (!out.legalMask[static_cast<size_t>(m)]) continue;
                const int nx = pinfo.x + DX[m];
                const int ny = pinfo.y + DY[m];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                const int ttdN = world.getSuddenDeathTicksUntilDrop(nx, ny);
                if (world.isSuddenDeathTile(nx, ny) || (ttdN >= 0 && ttdN <= 20)) {
                    out.legalMask[static_cast<size_t>(m)] = false;
                }
            }
        }
        if (sdEvacuate && (out.legalMask[1] || out.legalMask[2] || out.legalMask[3] || out.legalMask[4])) {
            out.legalMask[0] = false;
        }
    }

    // Tactical prior logits -> softmax over legal actions
    std::array<float, 6> pLogits{-2.2f, 0.0f, 0.0f, 0.0f, 0.0f, -0.4f};
    if (res.inDanger) {
        pLogits[0] = -4.0f;
        if (res.escapeAction >= 1 && res.escapeAction <= 4) {
            pLogits[static_cast<size_t>(res.escapeAction)] += 2.4f;
        }
        for (int m : res.safeEscapeMoves) {
            if (m >= 1 && m <= 4) pLogits[static_cast<size_t>(m)] += 1.0f;
        }
        for (int tp : res.tacticalPushActions) {
            if (tp >= 1 && tp <= 4) pLogits[static_cast<size_t>(tp)] += (pinfo.hasHammer ? 3.5f : 1.6f);
        }
        if (out.legalMask[5]) {
            pLogits[5] += (res.trapBombHere || res.enemyTargetsHere > 0) ? 1.8f : 1.0f;
        }
    } else {
        if (res.huntAction >= 1 && res.huntAction <= 4) {
            pLogits[static_cast<size_t>(res.huntAction)] += 1.5f;
        }
        if (out.minPowerupDir >= 1 && out.minPowerupDir <= 4 && out.minPowerupDist <= 8) {
            pLogits[static_cast<size_t>(out.minPowerupDir)] += 1.1f;
        }
        if (out.legalMask[5]) {
            if (res.trapBombHere || res.enemyTargetsHere > 0) pLogits[5] += 2.8f;
            else if (res.enemyInZoningRange && res.enemySpaceCompressedHere > 0) pLogits[5] += 1.9f;
            else if (res.bombTargetsHere > 0) pLogits[5] += 1.1f;
        }
        for (int tp : res.tacticalPushActions) {
            if (tp >= 1 && tp <= 4) pLogits[static_cast<size_t>(tp)] += (pinfo.hasHammer ? 3.5f : 2.2f);
        }
    }
    if (sdEvacuate) {
        const float cx = (W - 1) * 0.5f;
        const float cy = (H - 1) * 0.5f;
        const float curCenterDist = std::abs(pinfo.x - cx) + std::abs(pinfo.y - cy);
        for (int m = 1; m <= 4; ++m) {
            if (!out.legalMask[static_cast<size_t>(m)]) continue;
            const int nx = pinfo.x + DX[m];
            const int ny = pinfo.y + DY[m];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            const int rawN = world.getSuddenDeathTicksUntilDrop(nx, ny);
            const int effN = (rawN < 0) ? 9999 : (world.isSuddenDeathTile(nx, ny) ? 0 : rawN);
            const float nCenterDist = std::abs(nx - cx) + std::abs(ny - cy);
            if (effN > curEffTTD || (rawN < 0 && curEffTTD < 9999) || nCenterDist < curCenterDist) {
                pLogits[static_cast<size_t>(m)] += 3.0f;
            }
        }
    }
    softmax6(pLogits.data(), out.legalMask, out.heuristicPrior.data());
}

float AlphaZeroEngine::evaluateHeuristic(
    const Game& game,
    int playerId,
    const AZFeatures& feat,
    int rootMyLives,
    int rootEnemyLivesSum,
    int rootEnemiesAlive,
    int rootBreakableWalls,
    float rootOwnCoverage
) {
    if (game.isGameOver()) {
        const int wId = game.getWinnerId();
        if (wId == playerId) return 1.0f;
        if (feat.myLives <= 0) return -1.0f;
        return -0.95f;
    }
    if (feat.myLives <= 0) {
        return -1.0f;
    }

    // Imminent unavoidable self-trap check
    if (feat.inDanger && feat.escapeAction == 0 && feat.safeReachableCount <= 1) {
        return -0.90f;
    }

    float score = 0.0f;

    // 1. Combat deltas since MCTS root
    const int myHpLost = std::max(0, rootMyLives - feat.myLives);
    const int enHpLost = std::max(0, rootEnemyLivesSum - feat.enemyLivesSum);
    const int enKilled = std::max(0, rootEnemiesAlive - feat.enemiesAlive);
    const int wallsBroken = std::max(0, rootBreakableWalls - feat.breakableWalls);

    score -= 0.75f * static_cast<float>(myHpLost);
    score += 0.75f * static_cast<float>(enHpLost);
    score += 0.90f * static_cast<float>(enKilled);
    score += 0.035f * static_cast<float>(std::min(wallsBroken, 6));

    // 2. Pure Own-Bomb Space Coverage Checkmate Ladder (ZERO far-side false signal!)
    if (feat.ownTrappedEnemies > 0) {
        score += 0.95f * static_cast<float>(std::min(feat.ownTrappedEnemies, 2));
    }
    if (feat.enemiesAlive > 0) {
        score += 0.65f * feat.maxOwnEnemyCoverage;
        score += 0.45f * std::clamp(feat.maxOwnEnemyCoverage - rootOwnCoverage, -0.5f, 0.8f);
    }
    if (feat.ownEnemyInDangerCount > 0) {
        score += 0.16f + 0.32f * feat.maxOwnEnemyDangerUrgency;
    }
    if (feat.slidingAttackBomb) {
        score += 0.30f;
    }

    // 3. Dominant Far-Field Breach Rush (peaks at dist 2..3), Asymmetric Space Herding, Material & Power-Ups
    const int effBreach = (feat.breachDist < 2) ? (4 - feat.breachDist) : feat.breachDist;
    const float breachNorm = std::min(1.0f, static_cast<float>(effBreach) / 26.0f);
    score += 0.42f * (1.0f - breachNorm);
    if (feat.enemiesAlive > 0 && feat.minEnemyManhattan <= 7) {
        const float spaceAdv = std::clamp(static_cast<float>(feat.safeReachableCount - feat.exactMinEnemySafe) / 20.0f, -0.5f, 0.5f);
        score += 0.22f * spaceAdv;
    }
    score += 0.08f * feat.scalars[14]; // Voronoi

    const float avgEnLives = (feat.enemiesAlive > 0)
        ? (static_cast<float>(feat.enemyLivesSum) / static_cast<float>(feat.enemiesAlive))
        : 0.0f;
    score += 0.24f * (static_cast<float>(feat.myLives) - avgEnLives);

    PlayerInfo pinfo = game.getPlayerInfo(playerId);
    score += 0.10f * static_cast<float>(std::min(std::max(0, pinfo.maxBombs - 1), 3));
    score += 0.08f * static_cast<float>(std::min(std::max(0, pinfo.bombRadius - 2), 3));
    score += 0.07f * static_cast<float>(pinfo.speedLevel);
    if (pinfo.hasHammer) score += 0.18f;
    if (pinfo.hasRing) score += 0.06f;
    if (feat.minPowerupDist <= 8) {
        score += 0.12f * (1.0f - static_cast<float>(feat.minPowerupDist) / 9.0f);
    }

    // 4. Sudden Death center control, inner-core migration & crush avoidance
    if (game.getSuddenDeathTimer() <= 350 && feat.px >= 0 && feat.py >= 0) {
        const int dxOut = (feat.px < 4) ? (4 - feat.px) : ((feat.px > 10) ? (feat.px - 10) : 0);
        const int dyOut = (feat.py < 3) ? (3 - feat.py) : ((feat.py > 8) ? (feat.py - 8) : 0);
        const int outDist = dxOut + dyOut;
        if (outDist > 0) score -= 0.16f * static_cast<float>(outDist);
    }
    if (game.getSuddenDeathTimer() <= 60 && feat.px >= 0 && feat.py >= 0) {
        const World& sdW = game.getWorld();
        const int ttd = sdW.getSuddenDeathTicksUntilDrop(feat.px, feat.py);
        if (sdW.isSuddenDeathTile(feat.px, feat.py) || (ttd >= 0 && ttd <= 36)) {
            score -= 0.55f;
        }
    }
    if (game.getSuddenDeathTimer() < 500 && feat.px >= 0 && feat.py >= 0) {
        const float cx = (W - 1) * 0.5f;
        const float cy = (H - 1) * 0.5f;
        const float distC = (std::abs(feat.px - cx) + std::abs(feat.py - cy)) / 13.0f;
        score += 0.14f * (1.0f - std::min(1.0f, distC));
    }

    return std::clamp(std::tanh(score), -0.95f, 0.95f);
}

AZSearchResult AlphaZeroEngine::search(
    const Game& rootGame,
    int playerId,
    int simulations,
    float cPuct,
    float nnPolicyWeight,
    float nnValueWeight,
    float temperature,
    bool addDirichletNoise,
    const std::vector<std::pair<int, int>>& recentPositions,
    int maxDepth
) {
    AZSearchResult out;
    AZFeatures rootFeat;
    extractFeatures(rootGame, playerId, rootFeat);
    out.inDanger = rootFeat.inDanger;
    out.reachMap.assign(rootFeat.obs19.begin() + 17 * HW, rootFeat.obs19.begin() + 18 * HW);
    out.bombMap.assign(rootFeat.obs19.begin() + 18 * HW, rootFeat.obs19.begin() + 19 * HW);

    const int rootMyLives = rootFeat.myLives;
    const int rootEnemyLivesSum = rootFeat.enemyLivesSum;
    const int rootEnemiesAlive = rootFeat.enemiesAlive;
    const int rootBreakableWalls = rootFeat.breakableWalls;
    const float rootOwnCoverage = rootFeat.maxOwnEnemyCoverage;

    if (rootGame.isGameOver() || rootMyLives <= 0) {
        out.chosenAction = 0;
        out.policy = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        out.rootValue = rootGame.getWinnerId() == playerId ? 1.0f : -1.0f;
        return out;
    }

    // Count legal moves; short-circuit forced single moves instantly
    int legalCount = 0;
    int soleLegal = 0;
    for (int a = 0; a < 6; ++a) {
        if (rootFeat.legalMask[static_cast<size_t>(a)]) {
            ++legalCount;
            soleLegal = a;
        }
    }
    if (legalCount <= 1) {
        out.chosenAction = soleLegal;
        out.policy.fill(0.0f);
        out.policy[static_cast<size_t>(soleLegal)] = 1.0f;
        out.rootValue = evaluateHeuristic(rootGame, playerId, rootFeat, rootMyLives, rootEnemyLivesSum, rootEnemiesAlive, rootBreakableWalls, rootOwnCoverage);
        return out;
    }

    auto evaluateLeaf = [&](const Game& g, const AZFeatures& f, std::array<float, 6>& outPrior, float& outVal) {
        const float hVal = evaluateHeuristic(g, playerId, f, rootMyLives, rootEnemyLivesSum, rootEnemiesAlive, rootBreakableWalls, rootOwnCoverage);
        if (m_net.isLoaded()) {
            float logits[6]{};
            float nnVal = 0.0f;
            m_net.forward(f.obs19.data(), f.scalars.data(), f.px, f.py, logits, nnVal);
            std::array<float, 6> nnProbs{};
            softmax6(logits, f.legalMask, nnProbs.data());
            const float wp = std::clamp(nnPolicyWeight, 0.0f, 1.0f);
            float pSum = 0.0f;
            for (int a = 0; a < 6; ++a) {
                if (f.legalMask[static_cast<size_t>(a)]) {
                    outPrior[static_cast<size_t>(a)] = wp * nnProbs[static_cast<size_t>(a)] + (1.0f - wp) * f.heuristicPrior[static_cast<size_t>(a)];
                    pSum += outPrior[static_cast<size_t>(a)];
                } else {
                    outPrior[static_cast<size_t>(a)] = 0.0f;
                }
            }
            if (pSum > 1e-8f) {
                for (float& p : outPrior) p /= pSum;
            } else {
                outPrior = f.heuristicPrior;
            }
            const float wv = std::clamp(nnValueWeight, 0.0f, 1.0f);
            outVal = clampVal(wv * nnVal + (1.0f - wv) * hVal);
        } else {
            outPrior = f.heuristicPrior;
            outVal = hVal;
        }
    };

    std::vector<MCTSNode> tree;
    tree.reserve(static_cast<size_t>(std::max(16, simulations + 2)));
    tree.emplace_back();
    {
        float rootV = 0.0f;
        tree[0].legal = rootFeat.legalMask;
        evaluateLeaf(rootGame, rootFeat, tree[0].prior, rootV);
        tree[0].expanded = true;

        if (addDirichletNoise) {
            std::gamma_distribution<float> gammaDist(0.35f, 1.0f);
            std::array<float, 6> noise{};
            float nSum = 0.0f;
            for (int a = 0; a < 6; ++a) {
                if (tree[0].legal[static_cast<size_t>(a)]) {
                    noise[static_cast<size_t>(a)] = std::max(1e-4f, gammaDist(m_rng));
                    nSum += noise[static_cast<size_t>(a)];
                }
            }
            if (nSum > 0.0f) {
                for (int a = 0; a < 6; ++a) {
                    if (tree[0].legal[static_cast<size_t>(a)]) {
                        tree[0].prior[static_cast<size_t>(a)] =
                            0.75f * tree[0].prior[static_cast<size_t>(a)] +
                            0.25f * (noise[static_cast<size_t>(a)] / nSum);
                    }
                }
            }
        }
    }

    // Anti-oscillation bonus penalty on moves stepping back onto last 4 recent tiles when safe & no active own bomb
    std::array<float, 6> rootOscPenalty{};
    if (!rootFeat.inDanger && rootFeat.activeOwnBombs == 0 && !recentPositions.empty() && rootFeat.px >= 0 && rootFeat.py >= 0) {
        const int sz = static_cast<int>(recentPositions.size());
        const int startIdx = std::max(0, sz - 4);
        for (int a = 1; a <= 4; ++a) {
            if (!rootFeat.legalMask[static_cast<size_t>(a)]) continue;
            const int nx = rootFeat.px + DX[a];
            const int ny = rootFeat.py + DY[a];
            for (int rIdx = startIdx; rIdx < sz; ++rIdx) {
                if (nx == recentPositions[static_cast<size_t>(rIdx)].first &&
                    ny == recentPositions[static_cast<size_t>(rIdx)].second) {
                    const float pen = (rIdx == sz - 1) ? 0.10f : 0.06f;
                    rootOscPenalty[static_cast<size_t>(a)] = std::max(rootOscPenalty[static_cast<size_t>(a)], pen);
                }
            }
        }
    }

    const int nSims = std::max(1, simulations);
    for (int sim = 0; sim < nSims; ++sim) {
        Game simGame = rootGame.clone();
        std::vector<std::pair<int, int>> path;
        path.reserve(static_cast<size_t>(maxDepth + 1));

        int nodeIdx = 0;
        bool leafDone = false;
        float leafValue = 0.0f;

        for (int depth = 0; depth < maxDepth; ++depth) {
            MCTSNode& node = tree[static_cast<size_t>(nodeIdx)];
            if (node.terminal) {
                leafValue = node.terminalValue;
                leafDone = true;
                break;
            }

            // Select child via PUCT
            const float sqrtN = std::sqrt(static_cast<float>(std::max(1, node.totalVisits)));
            float bestScore = -std::numeric_limits<float>::infinity();
            int bestAct = 0;
            for (int a = 0; a < 6; ++a) {
                if (!node.legal[static_cast<size_t>(a)]) continue;
                const int nChild = node.visits[static_cast<size_t>(a)];
                const float q = (nChild > 0) ? (node.valueSum[static_cast<size_t>(a)] / static_cast<float>(nChild)) : 0.0f;
                const float u = cPuct * node.prior[static_cast<size_t>(a)] * sqrtN / (1.0f + static_cast<float>(nChild));
                float sc = q + u;
                if (nodeIdx == 0) {
                    sc -= rootOscPenalty[static_cast<size_t>(a)];
                }
                if (sc > bestScore) {
                    bestScore = sc;
                    bestAct = a;
                }
            }

            path.emplace_back(nodeIdx, bestAct);
            bool won = false, died = false;
            stepDecisionInternal(simGame, playerId, bestAct, m_rng, won, died);

            int childIdx = node.children[static_cast<size_t>(bestAct)];
            if (childIdx < 0) {
                childIdx = static_cast<int>(tree.size());
                tree[static_cast<size_t>(nodeIdx)].children[static_cast<size_t>(bestAct)] = childIdx;
                tree.emplace_back();
                MCTSNode& child = tree.back();

                if (won || died || simGame.isGameOver()) {
                    const int wId = simGame.getWinnerId();
                    leafValue = (won || wId == playerId) ? 1.0f : -1.0f;
                    child.terminal = true;
                    child.terminalValue = leafValue;
                    child.expanded = true;
                } else {
                    AZFeatures leafFeat;
                    extractFeatures(simGame, playerId, leafFeat);
                    child.legal = leafFeat.legalMask;
                    evaluateLeaf(simGame, leafFeat, child.prior, leafValue);
                    child.expanded = true;
                }
                leafDone = true;
                break;
            }
            nodeIdx = childIdx;
        }

        if (!leafDone) {
            if (simGame.isGameOver()) {
                leafValue = (simGame.getWinnerId() == playerId) ? 1.0f : -1.0f;
            } else {
                AZFeatures leafFeat;
                extractFeatures(simGame, playerId, leafFeat);
                std::array<float, 6> dummyPrior{};
                evaluateLeaf(simGame, leafFeat, dummyPrior, leafValue);
            }
        }

        for (const auto& step : path) {
            MCTSNode& n = tree[static_cast<size_t>(step.first)];
            n.totalVisits += 1;
            n.visits[static_cast<size_t>(step.second)] += 1;
            n.valueSum[static_cast<size_t>(step.second)] += leafValue;
        }
    }

    const MCTSNode& root = tree[0];
    int visitSum = 0;
    int bestVisits = -1;
    int bestAct = soleLegal;
    for (int a = 0; a < 6; ++a) {
        if (!root.legal[static_cast<size_t>(a)]) continue;
        const int v = root.visits[static_cast<size_t>(a)];
        visitSum += v;
        if (v > bestVisits) {
            bestVisits = v;
            bestAct = a;
        }
    }

    if (visitSum > 0) {
        for (int a = 0; a < 6; ++a) {
            out.policy[static_cast<size_t>(a)] =
                root.legal[static_cast<size_t>(a)]
                    ? (static_cast<float>(root.visits[static_cast<size_t>(a)]) / static_cast<float>(visitSum))
                    : 0.0f;
        }
        const int bestN = root.visits[static_cast<size_t>(bestAct)];
        out.rootValue = (bestN > 0) ? (root.valueSum[static_cast<size_t>(bestAct)] / static_cast<float>(bestN)) : 0.0f;
    } else {
        out.policy = root.prior;
        out.rootValue = 0.0f;
    }

    if (temperature > 0.05f && visitSum > 0) {
        std::array<float, 6> pPow{};
        float sum = 0.0f;
        const float invT = 1.0f / temperature;
        for (int a = 0; a < 6; ++a) {
            if (root.legal[static_cast<size_t>(a)] && out.policy[static_cast<size_t>(a)] > 0.0f) {
                pPow[static_cast<size_t>(a)] = std::pow(out.policy[static_cast<size_t>(a)], invT);
                sum += pPow[static_cast<size_t>(a)];
            }
        }
        if (sum > 0.0f) {
            std::uniform_real_distribution<float> uni(0.0f, sum);
            float r = uni(m_rng);
            for (int a = 0; a < 6; ++a) {
                if (pPow[static_cast<size_t>(a)] <= 0.0f) continue;
                r -= pPow[static_cast<size_t>(a)];
                if (r <= 0.0f) {
                    bestAct = a;
                    break;
                }
            }
        }
    }

    out.chosenAction = bestAct;
    return out;
}

AZSelfPlayBatch generateAlphaZeroSelfPlayBatch(
    const std::string& modelPath,
    int numGames,
    int simulations,
    float nnPolicyWeight,
    float nnValueWeight,
    int numThreads,
    uint32_t seed
) {
    AZSelfPlayBatch batch;
    if (numGames <= 0) return batch;

    const bool hasModel = !modelPath.empty();
    const int threads = std::clamp(numThreads, 1, std::max(1, numGames));

    struct Sample {
        std::array<uint8_t, AZNetInfer::IN_CH * HW> obs;
        std::array<float, AZNetInfer::SCALARS> scalars;
        int32_t px;
        int32_t py;
        std::array<float, 6> pi;
        float z;
    };

    struct ThreadOut {
        std::vector<Sample> samples;
        int p1Wins = 0;
        int botWins = 0;
        int draws = 0;
        int kills = 0;
        long long ticks = 0;
        int games = 0;
    };

    std::vector<ThreadOut> threadOuts(static_cast<size_t>(threads));
    std::atomic<int> nextGame{0};

    auto worker = [&](int tid) {
        ThreadOut& out = threadOuts[static_cast<size_t>(tid)];
        AlphaZeroEngine engine(seed + static_cast<uint32_t>(tid * 7919 + 1));
        if (hasModel) {
            engine.loadModel(modelPath);
        }
        std::mt19937 rng(seed ^ static_cast<uint32_t>(tid * 2654435761u + 17));
        const int densities[4] = {35, 50, 65, 75};
        const int sdFfa[2] = {750, 900};
        const int sdBot[3] = {750, 900, 1050};

        while (true) {
            const int gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= numGames) break;
            ++out.games;

            // Decisive 55/25/20 League + Asymmetric Self-Play Curriculum:
            //   55% Tactical League (slot < 11: 70% 1v1 w/ la={6,8,12} 2HP, 30% 1v3 FFA w/ la={6,8,10} 1-2HP)
            //   25% Asymmetric Noisy Self-Play (slot < 16: 1v1 1-HP sd=450, weakPid uses sims/3 & temp=0.65)
            //   20% Full-Strength Defense (slot < 20: 50% 3-HP AZ-vs-AZ 1v1/1v3, 50% default 9999 DumbBot)
            const int slot = gIdx % 20;
            int totalPlayers = 2;
            int azSeats = 2;
            int dumbBots = 0;
            int maxTicks = 2400;
            int weakPid = 0;
            Game game(W, H);
            game.seed(seed + static_cast<uint32_t>(gIdx * 1009 + 13));

            if (slot < 8) {
                totalPlayers = 2;
                azSeats = 1;
                dumbBots = 1;
                const int density = densities[static_cast<size_t>(gIdx % 4)];
                ClassicLevel level(2, W, H, density);
                game.reset(level, 1, 1);
                game.setSuddenDeathTimer((gIdx % 2 == 0) ? 750 : 900);
                const int la[3] = {6, 8, 12};
                game.setBotEnemyBombLookahead(2, la[static_cast<size_t>(gIdx % 3)]);
                game.setPlayerLives(2, 2);
                maxTicks = 2700;
            } else if (slot < 11) {
                totalPlayers = 4;
                azSeats = 1;
                dumbBots = 3;
                const int density = densities[static_cast<size_t>(gIdx % 4)];
                ClassicLevel level(4, W, H, density);
                game.reset(level, 1, 3);
                game.setSuddenDeathTimer(750);
                const int laFfa[3] = {6, 8, 10};
                const int botLa = laFfa[static_cast<size_t>(gIdx % 3)];
                const int botHp = (gIdx % 2 == 0) ? 1 : 2;
                for (int botPid = 2; botPid <= 4; ++botPid) {
                    game.setBotEnemyBombLookahead(botPid, botLa);
                    game.setPlayerLives(botPid, botHp);
                }
                maxTicks = 2400;
            } else if (slot < 16) {
                const int density = densities[static_cast<size_t>(gIdx % 4)];
                ClassicLevel level(2, W, H, density);
                game.reset(level, 2, 0);
                for (int pid = 1; pid <= 2; ++pid) {
                    game.setPlayerLives(pid, 1);
                    if (gIdx % 2 == 0) {
                        game.givePlayerPowerUp(pid, "B");
                        game.givePlayerPowerUp(pid, "L");
                        game.givePlayerPowerUp(pid, "H");
                    }
                }
                game.setSuddenDeathTimer(450);
                maxTicks = 1800;
                totalPlayers = 2;
                azSeats = 2;
                dumbBots = 0;
                weakPid = (gIdx % 2 == 0) ? 2 : 1;
            } else if (slot < 18) {
                const bool ffa = (gIdx % 2 == 1);
                totalPlayers = ffa ? 4 : 2;
                azSeats = totalPlayers;
                dumbBots = 0;
                const int density = densities[static_cast<size_t>(gIdx % 4)];
                ClassicLevel level(totalPlayers, W, H, density);
                game.reset(level, azSeats, 0);
                if (!ffa) {
                    for (int pid = 1; pid <= 2; ++pid) {
                        game.givePlayerPowerUp(pid, "B");
                        game.givePlayerPowerUp(pid, "L");
                    }
                }
                game.setSuddenDeathTimer(sdFfa[static_cast<size_t>(gIdx % 2)]);
                maxTicks = 2400;
            } else {
                const bool ffa = (gIdx % 2 == 1);
                totalPlayers = ffa ? 4 : 2;
                azSeats = 1;
                dumbBots = totalPlayers - 1;
                const int density = densities[static_cast<size_t>(gIdx % 4)];
                ClassicLevel level(totalPlayers, W, H, density);
                game.reset(level, azSeats, dumbBots);
                game.setSuddenDeathTimer(1050);
                maxTicks = 2400;
            }

            struct PendingSample {
                int pid;
                std::array<uint8_t, AZNetInfer::IN_CH * HW> obs;
                std::array<float, AZNetInfer::SCALARS> scalars;
                int32_t px;
                int32_t py;
                std::array<float, 6> pi;
                float rootQ;
            };
            std::vector<PendingSample> pending;
            pending.reserve(300);

            std::array<int, 5> idleCd{};
            std::array<std::vector<std::pair<int, int>>, 5> recent;
            int tick = 0;
            std::array<int, 5> killsByPid{};

            while (tick < maxTicks && !game.isGameOver()) {
                std::vector<PlayerCommand> cmds;
                for (int pid = 1; pid <= azSeats; ++pid) {
                    PlayerInfo p = game.getPlayerInfo(pid);
                    if (!p.isAlive || p.cooldown > 1) continue;
                    if (idleCd[static_cast<size_t>(pid)] > 0) {
                        --idleCd[static_cast<size_t>(pid)];
                        continue;
                    }

                    const int pidSims = (pid == weakPid) ? std::max(12, simulations / 3) : simulations;
                    const float pidTemp = (pid == weakPid) ? 0.65f : ((tick < 90) ? 0.8f : 0.15f);
                    AZSearchResult sr = engine.search(
                        game, pid, pidSims, 1.2f, nnPolicyWeight, nnValueWeight,
                        pidTemp, true, recent[static_cast<size_t>(pid)], 16
                    );

                    auto& rec = recent[static_cast<size_t>(pid)];
                    rec.emplace_back(p.x, p.y);
                    if (rec.size() > 6) rec.erase(rec.begin());

                    // Record sample for training (only sharp strong-seat decisions in asymmetric noisy self-play)
                    if (pid != weakPid) {
                        AZFeatures feat;
                        AlphaZeroEngine::extractFeatures(game, pid, feat);
                        PendingSample ps{};
                        ps.pid = pid;
                        for (size_t i = 0; i < feat.obs19.size(); ++i) {
                            const float v = std::clamp(feat.obs19[i], 0.0f, 1.0f);
                            ps.obs[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
                        }
                        ps.scalars = feat.scalars;
                        ps.px = feat.px;
                        ps.py = feat.py;
                        ps.pi = sr.policy;
                        ps.rootQ = sr.rootValue;
                        pending.push_back(std::move(ps));
                    }

                    if (sr.chosenAction == 0) {
                        idleCd[static_cast<size_t>(pid)] = 3;
                    } else {
                        idleCd[static_cast<size_t>(pid)] = 0;
                        cmds.push_back({pid, actionToCmd(sr.chosenAction)});
                    }
                }
                game.update(cmds);
                for (int pid = 1; pid <= azSeats; ++pid) {
                    killsByPid[static_cast<size_t>(pid)] += game.getWorld().popEnemiesKilled(pid);
                }
                ++tick;
            }

            const bool finished = game.isGameOver();
            const int winnerId = finished ? game.getWinnerId() : -1;
            out.ticks += tick;
            out.kills += killsByPid[1];

            if (winnerId == 1) ++out.p1Wins;
            else if (winnerId > 1) ++out.botWins;
            else ++out.draws;

            for (const auto& ps : pending) {
                float outcome = -0.35f;
                if (finished && winnerId > 0) {
                    outcome = (winnerId == ps.pid) ? 1.0f : -1.0f;
                } else {
                    const PlayerInfo myEnd = game.getPlayerInfo(ps.pid);
                    if (!myEnd.isAlive) {
                        outcome = -1.0f;
                    } else {
                        int oppSum = 0, oppCnt = 0;
                        for (int opid = 1; opid <= totalPlayers; ++opid) {
                            if (opid == ps.pid) continue;
                            const PlayerInfo oi = game.getPlayerInfo(opid);
                            if (oi.isAlive) {
                                oppSum += oi.lives;
                                ++oppCnt;
                            }
                        }
                        const float avgOpp = (oppCnt > 0) ? (static_cast<float>(oppSum) / static_cast<float>(oppCnt)) : 0.0f;
                        outcome = std::clamp(-0.20f + 0.25f * (static_cast<float>(myEnd.lives) - avgOpp), -0.60f, 0.35f);
                    }
                }
                const float zTarget = std::clamp(0.85f * outcome + 0.15f * ps.rootQ, -1.0f, 1.0f);
                out.samples.push_back({ps.obs, ps.scalars, ps.px, ps.py, ps.pi, zTarget});
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back(worker, t);
    }
    for (auto& th : pool) {
        th.join();
    }

    size_t totalSamples = 0;
    long long totalTicks = 0;
    for (const auto& to : threadOuts) {
        totalSamples += to.samples.size();
        batch.p1Wins += to.p1Wins;
        batch.botWins += to.botWins;
        batch.draws += to.draws;
        batch.totalKills += to.kills;
        totalTicks += to.ticks;
        batch.numGames += to.games;
    }

    batch.numSamples = static_cast<int>(totalSamples);
    batch.avgTicks = (batch.numGames > 0) ? (static_cast<double>(totalTicks) / static_cast<double>(batch.numGames)) : 0.0;
    batch.obsU8.resize(totalSamples * static_cast<size_t>(AZNetInfer::IN_CH * HW));
    batch.scalars.resize(totalSamples * static_cast<size_t>(AZNetInfer::SCALARS));
    batch.px.resize(totalSamples);
    batch.py.resize(totalSamples);
    batch.pi.resize(totalSamples * 6);
    batch.z.resize(totalSamples);

    size_t idx = 0;
    for (const auto& to : threadOuts) {
        for (const auto& s : to.samples) {
            std::copy(s.obs.begin(), s.obs.end(), batch.obsU8.begin() + idx * static_cast<size_t>(AZNetInfer::IN_CH * HW));
            std::copy(s.scalars.begin(), s.scalars.end(), batch.scalars.begin() + idx * static_cast<size_t>(AZNetInfer::SCALARS));
            batch.px[idx] = s.px;
            batch.py[idx] = s.py;
            std::copy(s.pi.begin(), s.pi.end(), batch.pi.begin() + idx * 6);
            batch.z[idx] = s.z;
            ++idx;
        }
    }

    return batch;
}

AZArenaResult runAlphaZeroArena(
    const std::string& candModelPath,
    const std::string& champModelPath,
    int numGames,
    int simulations,
    float nnPolicyWeight,
    float nnValueWeight,
    int numThreads,
    uint32_t seed
) {
    AZArenaResult res;
    if (numGames <= 0) return res;

    const int threads = std::clamp(numThreads, 1, std::max(1, numGames));
    std::atomic<int> nextGame{0};
    struct TStats {
        int candWins = 0, champWins = 0, draws = 0;
        long long ticks = 0;
    };
    std::vector<TStats> tStats(static_cast<size_t>(threads));

    auto worker = [&](int tid) {
        AlphaZeroEngine candEng(seed + static_cast<uint32_t>(tid * 131 + 1));
        AlphaZeroEngine champEng(seed + static_cast<uint32_t>(tid * 131 + 2));
        if (!candModelPath.empty()) candEng.loadModel(candModelPath);
        if (!champModelPath.empty()) champEng.loadModel(champModelPath);

        const int half = std::max(1, numGames / 2);
        const int densities[4] = {45, 55, 65, 75};
        TStats& st = tStats[static_cast<size_t>(tid)];

        while (true) {
            const int gIdx = nextGame.fetch_add(1, std::memory_order_relaxed);
            if (gIdx >= numGames) break;

            const bool swapped = (gIdx >= half);
            const int pairIdx = swapped ? (gIdx - half) : gIdx;
            const int density = densities[static_cast<size_t>(pairIdx % 4)];

            Game game(W, H);
            const uint32_t matchSeed = seed + static_cast<uint32_t>(pairIdx * 977 + 5);
            game.seed(matchSeed);
            int maxTicks = 2700;
            if (pairIdx % 2 == 0) {
                std::mt19937 cageRng(matchSeed);
                setupKillCage5x4(game, cageRng, false);
                game.setPlayerLives(1, 1);
                game.setPlayerLives(2, 1);
                maxTicks = 800;
            } else {
                ClassicLevel level(2, W, H, density);
                game.reset(level, 2, 0);
                for (int pid = 1; pid <= 2; ++pid) {
                    game.setPlayerLives(pid, 1);
                    game.givePlayerPowerUp(pid, "B");
                    game.givePlayerPowerUp(pid, "L");
                    game.givePlayerPowerUp(pid, "H");
                }
                game.setSuddenDeathTimer(450);
                maxTicks = 1800;
            }

            std::array<int, 3> idleCd{};
            std::array<std::vector<std::pair<int, int>>, 3> recent{};
            int tick = 0;

            while (tick < maxTicks && !game.isGameOver()) {
                std::vector<PlayerCommand> cmds;
                const float aTemp = (tick < 60) ? 0.12f : 0.0f;
                for (int pid = 1; pid <= 2; ++pid) {
                    PlayerInfo p = game.getPlayerInfo(pid);
                    if (!p.isAlive || p.cooldown > 1) continue;
                    if (idleCd[static_cast<size_t>(pid)] > 0) {
                        --idleCd[static_cast<size_t>(pid)];
                        continue;
                    }
                    const bool isCand = (!swapped && pid == 1) || (swapped && pid == 2);
                    AlphaZeroEngine& eng = isCand ? candEng : champEng;
                    AZSearchResult sr = eng.search(
                        game, pid, simulations, 1.2f, nnPolicyWeight, nnValueWeight,
                        aTemp, false, recent[static_cast<size_t>(pid)], 16
                    );
                    auto& rec = recent[static_cast<size_t>(pid)];
                    rec.emplace_back(p.x, p.y);
                    if (rec.size() > 6) rec.erase(rec.begin());

                    if (sr.chosenAction == 0) {
                        idleCd[static_cast<size_t>(pid)] = 3;
                    } else {
                        idleCd[static_cast<size_t>(pid)] = 0;
                        cmds.push_back({pid, actionToCmd(sr.chosenAction)});
                    }
                }
                game.update(cmds);
                ++tick;
            }

            st.ticks += tick;
            const int candPid = swapped ? 2 : 1;
            const int champPid = swapped ? 1 : 2;
            const bool candAlive = game.getPlayerInfo(candPid).isAlive;
            const bool champAlive = game.getPlayerInfo(champPid).isAlive;
            if (candAlive && !champAlive) ++st.candWins;
            else if (champAlive && !candAlive) ++st.champWins;
            else ++st.draws;
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    long long totTicks = 0;
    for (const auto& st : tStats) {
        res.candWins += st.candWins;
        res.champWins += st.champWins;
        res.draws += st.draws;
        totTicks += st.ticks;
    }
    res.avgTicks = static_cast<double>(totTicks) / static_cast<double>(numGames);
    return res;
}
