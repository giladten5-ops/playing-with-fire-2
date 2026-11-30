#pragma once
#include <vector>

enum class CellType {
    EMPTY,
    SOLID_WALL,
    BREAKABLE_WALL,
};

class Board {
private:
    int m_width;
    int m_height;
    std::vector<CellType> m_grid;

public:
    Board(int width, int height);

    int getWidth() const;
    int getHeight() const;

    CellType getCellType(int x, int y) const;
    void setCellType(int x, int y, CellType type);
};
