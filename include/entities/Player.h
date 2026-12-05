#pragma once
#include "entities/Entity.h"
#include <string>

class Player : public Entity {
public:
    static constexpr int INITIAL_LIVES = 3;
    static constexpr int INITIAL_BOMB_RADIUS = 2;
    static constexpr int INITIAL_MAX_BOMBS = 1;
    static constexpr int DEFAULT_BOMB_TIMER = 90;
    static constexpr int INVINCIBILITY_FRAMES = 60;
    static constexpr int BASE_MOVE_COOLDOWN = 6;
    static constexpr int MIN_MOVE_COOLDOWN = 4;
    static constexpr int MAX_SPEED_LEVEL = 2;
    static constexpr int SUDDEN_DEATH_DAMAGE_INTERVAL_TICKS = 150;

private:
    int m_id;
    int m_bombRadius;
    int m_maxBombs;
    int m_speedLevel;
    int m_cooldown;
    float m_moveSpeedScale = 1.0f;
    int m_cheatSpeedOffset = 0;
    bool m_cheatInvincible = false;
    bool m_hasHammer = false;
    bool m_hasRing = false;
    int m_facingDx = 0;
    int m_facingDy = 1;
    int m_lives;
    int m_invincibilityTimer;
    bool m_inSuddenDeath = false;
    int m_suddenDeathTimer = 0;

    bool tryMove(int targetX, int targetY, World& world);
    void tryPlaceOrPushBomb(World& world);

protected:
    void addCooldown(int frames);
    bool canPlaceBomb(const World& world) const;

public:
    Player(int startX, int startY, int id);
    std::unique_ptr<Entity> clone() const override { return std::make_unique<Player>(*this); }

    int getId() const;
    int getLives() const;
    int getMaxBombs() const;
    int getBombRadius() const;
    int getSpeedLevel() const;
    int getCooldown() const;
    int getMoveCooldownMax() const;
    int getInvincibilityTimer() const;
    int getFacingDx() const;
    int getFacingDy() const;
    bool hasHammer() const;
    bool hasRing() const;
    bool isOnCooldown() const;
    bool isInSuddenDeath() const;
    int getSuddenDeathTimer() const;
    void updateSuddenDeathStatus(World& world);

    virtual bool isBot() const;
    virtual std::string getDisplayName() const;

    EntityType getType() const override;
    char getDisplayChar() const override;

    void update(World& world) override;
    void handleCommand(Command command, World& world) override;
    void onExplosionHit(World& world) override;
    void onExplosionHit(World& world, bool bypassInvincibility);

    void increaseBombRadius();
    void increaseMaxBombs();
    void increaseSpeed();
    void enableHammer();
    void enableRing();
    void setLives(int lives);
    void addLives(int delta);
    void setMoveSpeedScale(float scale);
    float getMoveSpeedScale() const;
    void setCheatInvincible(bool enabled);
    bool isCheatInvincible() const;
    void adjustCheatSpeed(int delta);
    int getCheatSpeedOffset() const;
};
