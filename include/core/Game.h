#pragma once
#include "core/World.h"
#include "interfaces/ILevel.h"
#include "systems/ExplosionSystem.h"
#include "systems/CollisionSystem.h"
#include "systems/SuddenDeathSystem.h"
#include "interfaces/IInput.h"
#include <cstddef>
#include <string>
#include <vector>

struct StepResult {
    bool isDone = false;
    float reward = 0.0f;
    int wallsDestroyed = 0;
    int enemiesHit = 0;
    int enemiesKilled = 0;
    int powerUpsCollected = 0;
    int livesLost = 0;
    bool moved = false;
    bool bombPlaced = false;
    bool bombPushed = false;
    bool won = false;
    bool died = false;
    // Exact attribution telemetry (pure-RL metrics; never used for action selection)
    int selfHits = 0;
    int selfKilled = 0;
    int suddenDeathHits = 0;
    int suddenDeathKilled = 0;
    int bombsDetonated = 0;
    int bombsSelfDamaged = 0;
    bool moveAttemptedOffCooldown = false;
    bool moveBlocked = false;
};

struct PlayerInfo {
    int id = -1;
    int x = -1;
    int y = -1;
    int lives = 0;
    int maxBombs = 1;
    int availBombs = 0;
    int bombRadius = 2;
    int speedLevel = 0;
    int cooldown = 0;
    int moveCooldownMax = 6;
    int invincibilityTimer = 0;
    int facingDx = 0;
    int facingDy = 1;
    bool hasHammer = false;
    bool hasRing = false;
    bool isBot = false;
    bool isAlive = false;
    bool cheatInvincible = false;
    int cheatSpeedOffset = 0;
};

struct BombInfo {
    int x = 0;
    int y = 0;
    int timer = 0;
    int radius = 2;
    int ownerId = -1;
    int creditOwnerId = -1;
    bool isSliding = false;
    int slideDx = 0;
    int slideDy = 0;
    int slideCooldown = 0;
    int slideCooldownMax = 3;
};

struct PowerUpInfo {
    int x = 0;
    int y = 0;
    char type = ' ';
};

struct FlameInfo {
    int x = 0;
    int y = 0;
    int timer = 0;
    int ownerId = -1;
    int creditOwnerId = -1;
};

class Game {
public:
    static constexpr int TICKS_PER_SECOND = 30;
    static constexpr int STATE_CHANNELS = 17;
    static constexpr int RAW_STATE_CHANNELS = 16;
    static constexpr int SUDDEN_DEATH_DELAY_TICKS = 80 * TICKS_PER_SECOND;

private:
    World m_world;
    ExplosionSystem m_explosionSystem;
    CollisionSystem m_collisionSystem;
    SuddenDeathSystem m_suddenDeathSystem;

public:
    Game(int boardWidth, int boardHeight);
    Game clone() const;
    World& getWorld();
    const World& getWorld() const;

    void seed(unsigned int s);
    void loadLevel(ILevel& level, int numHumanPlayers = 0, int numBots = 0, bool shuffleSpawns = true);
    void reset(ILevel& level, int numHumanPlayers = 0, int numBots = 0);
    StepResult step(int playerId, Command action, const std::vector<PlayerCommand>& extraCommands = {});
    void fillState(int playerId, float* state, size_t maxFloats) const;
    void fillState(int playerId, float* state) const;
    std::vector<float> getState(int playerId) const;
    // Pure-RL raw observation: player-observable state only (no blast projection, no chain propagation)
    void fillRawState(int playerId, float* state, size_t maxFloats) const;
    std::vector<float> getRawState(int playerId) const;
    std::vector<std::vector<int>> getBoardGrid() const;

    PlayerInfo getPlayerInfo(int playerId) const;
    std::vector<BombInfo> getBombs() const;
    std::vector<PowerUpInfo> getPowerUps() const;
    std::vector<FlameInfo> getFlames() const;

    // Deterministic setup helpers for unit testing & custom scenarios
    void clearBoard();
    void setSolidWall(int x, int y, bool solid);
    void addPlayer(int x, int y, int id, bool isBot = false);
    void addBreakableWall(int x, int y);
    void addBomb(int x, int y, int timer, int radius, int ownerId);
    void addPowerUp(int x, int y, const std::string& type);
    void givePlayerPowerUp(int playerId, const std::string& type);
    void setPlayerLives(int playerId, int lives);
    void setBotEnemyBombLookahead(int playerId, int ticks);
    void setPlayerMoveSpeedScale(float scale);
    float getPlayerMoveSpeedScale() const;
    void addPlayerLives(int playerId, int delta);
    bool togglePlayerInvincibility(int playerId);
    int adjustPlayerCheatSpeed(int playerId, int delta);

    void update(Command command = Command::NONE);
    void update(const std::vector<PlayerCommand>& commands);

    bool isGameOver() const;
    int getWinnerId() const;

    int getSuddenDeathTimer() const;
    void setSuddenDeathTimer(int ticks);
    bool isSuddenDeathActive() const;
};
