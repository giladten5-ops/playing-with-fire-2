#pragma once
#include "interfaces/IInput.h"
#include <termios.h>
#include <vector>

class ConsoleInput : public IInput {
private:
    struct termios m_oldTermios{};
    bool m_isNonBlocking = false;
    void setNonBlocking(bool enable);
    char getRawChar();

public:
    ConsoleInput();
    ~ConsoleInput() override;
    ConsoleInput(const ConsoleInput&) = delete;
    ConsoleInput& operator=(const ConsoleInput&) = delete;

    std::vector<PlayerCommand> pollCommands() override;
};

