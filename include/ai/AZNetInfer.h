#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

class AZNetInfer {
public:
    static constexpr int IN_CH = 19;
    static constexpr int H = 13;
    static constexpr int W = 15;
    static constexpr int C1 = 20;
    static constexpr int C2 = 28;
    static constexpr int C3 = 28;
    static constexpr int H2 = 7;
    static constexpr int W2 = 8;
    static constexpr int SCALARS = 20;
    static constexpr int FEAT_DIM = C1 * 9 + C3 + C3 + SCALARS; // 180 + 28 + 28 + 20 = 256
    static constexpr int FC_DIM = 96;
    static constexpr int NUM_ACTIONS = 6;

private:
    bool m_loaded = false;
    std::vector<float> m_conv1W, m_conv1B;
    std::vector<float> m_conv2W, m_conv2B;
    std::vector<float> m_conv3W, m_conv3B;
    std::vector<float> m_fc1W, m_fc1B;
    std::vector<float> m_piW, m_piB;
    std::vector<float> m_vW, m_vB;

public:
    bool load(const std::string& path);
    bool isLoaded() const { return m_loaded; }

    // Stack-only thread-safe forward pass (zero heap allocations).
    void forward(
        const float* obs19,
        const float* scalars20,
        int px,
        int py,
        float outLogits[NUM_ACTIONS],
        float& outValue
    ) const;
};
