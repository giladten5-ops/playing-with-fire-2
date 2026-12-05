#include "ai/AZNetInfer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace {

bool readExact(std::ifstream& ifs, void* dst, size_t bytes) {
    ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(ifs);
}

void conv2d3x3(
    const float* in,
    int inC,
    int inH,
    int inW,
    const float* weight,
    const float* bias,
    float* out,
    int outC,
    int stride
) {
    const int outH = (inH + 2 - 3) / stride + 1;
    const int outW = (inW + 2 - 3) / stride + 1;
    const int inHW = inH * inW;
    const int outHW = outH * outW;

    for (int oc = 0; oc < outC; ++oc) {
        const float b = bias[oc];
        float* outPlane = out + oc * outHW;
        std::fill(outPlane, outPlane + outHW, b);

        for (int ic = 0; ic < inC; ++ic) {
            const float* inPlane = in + ic * inHW;
            const float* wK = weight + (oc * inC + ic) * 9;
            const float w0 = wK[0], w1 = wK[1], w2 = wK[2];
            const float w3 = wK[3], w4 = wK[4], w5 = wK[5];
            const float w6 = wK[6], w7 = wK[7], w8 = wK[8];

            for (int oy = 0; oy < outH; ++oy) {
                const int iy = oy * stride;
                const bool hasTop = (iy - 1 >= 0);
                const bool hasBot = (iy + 1 < inH);
                const float* rowM1 = hasTop ? (inPlane + (iy - 1) * inW) : nullptr;
                const float* row0 = inPlane + iy * inW;
                const float* rowP1 = hasBot ? (inPlane + (iy + 1) * inW) : nullptr;
                float* outRow = outPlane + oy * outW;

                for (int ox = 0; ox < outW; ++ox) {
                    const int ix = ox * stride;
                    float acc = outRow[ox];
                    const bool hasL = (ix - 1 >= 0);
                    const bool hasR = (ix + 1 < inW);

                    if (rowM1) {
                        if (hasL) acc += rowM1[ix - 1] * w0;
                        acc += rowM1[ix] * w1;
                        if (hasR) acc += rowM1[ix + 1] * w2;
                    }
                    if (hasL) acc += row0[ix - 1] * w3;
                    acc += row0[ix] * w4;
                    if (hasR) acc += row0[ix + 1] * w5;
                    if (rowP1) {
                        if (hasL) acc += rowP1[ix - 1] * w6;
                        acc += rowP1[ix] * w7;
                        if (hasR) acc += rowP1[ix + 1] * w8;
                    }
                    outRow[ox] = acc;
                }
            }
        }

        for (int i = 0; i < outHW; ++i) {
            if (outPlane[i] < 0.0f) {
                outPlane[i] = 0.0f;
            }
        }
    }
}

} // namespace

bool AZNetInfer::load(const std::string& path) {
    m_loaded = false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }

    char magic[4]{};
    uint32_t version = 0;
    int32_t dims[9]{};
    if (!readExact(ifs, magic, 4) ||
        !readExact(ifs, &version, sizeof(version)) ||
        !readExact(ifs, dims, sizeof(dims))) {
        return false;
    }

    if (std::memcmp(magic, "AZB1", 4) != 0 || version != 1) {
        return false;
    }
    const int32_t expected[9] = {IN_CH, H, W, C1, C2, C3, SCALARS, FC_DIM, NUM_ACTIONS};
    for (int i = 0; i < 9; ++i) {
        if (dims[i] != expected[i]) {
            return false;
        }
    }

    m_conv1W.resize(static_cast<size_t>(C1 * IN_CH * 9));
    m_conv1B.resize(static_cast<size_t>(C1));
    m_conv2W.resize(static_cast<size_t>(C2 * C1 * 9));
    m_conv2B.resize(static_cast<size_t>(C2));
    m_conv3W.resize(static_cast<size_t>(C3 * C2 * 9));
    m_conv3B.resize(static_cast<size_t>(C3));
    m_fc1W.resize(static_cast<size_t>(FC_DIM * FEAT_DIM));
    m_fc1B.resize(static_cast<size_t>(FC_DIM));
    m_piW.resize(static_cast<size_t>(NUM_ACTIONS * FC_DIM));
    m_piB.resize(static_cast<size_t>(NUM_ACTIONS));
    m_vW.resize(static_cast<size_t>(FC_DIM));
    m_vB.resize(1);

    auto readVec = [&](std::vector<float>& v) {
        return readExact(ifs, v.data(), v.size() * sizeof(float));
    };

    if (!readVec(m_conv1W) || !readVec(m_conv1B) ||
        !readVec(m_conv2W) || !readVec(m_conv2B) ||
        !readVec(m_conv3W) || !readVec(m_conv3B) ||
        !readVec(m_fc1W) || !readVec(m_fc1B) ||
        !readVec(m_piW) || !readVec(m_piB) ||
        !readVec(m_vW) || !readVec(m_vB)) {
        return false;
    }

    m_loaded = true;
    return true;
}

void AZNetInfer::forward(
    const float* obs19,
    const float* scalars20,
    int px,
    int py,
    float outLogits[NUM_ACTIONS],
    float& outValue
) const {
    if (!m_loaded) {
        for (int a = 0; a < NUM_ACTIONS; ++a) outLogits[a] = 0.0f;
        outValue = 0.0f;
        return;
    }

    std::array<float, C1 * H * W> h1{};
    std::array<float, C2 * H2 * W2> h2{};
    std::array<float, C3 * H2 * W2> h3{};

    conv2d3x3(obs19, IN_CH, H, W, m_conv1W.data(), m_conv1B.data(), h1.data(), C1, 1);
    conv2d3x3(h1.data(), C1, H, W, m_conv2W.data(), m_conv2B.data(), h2.data(), C2, 2);
    conv2d3x3(h2.data(), C2, H2, W2, m_conv3W.data(), m_conv3B.data(), h3.data(), C3, 1);

    std::array<float, FEAT_DIM> feat{};
    int fIdx = 0;

    // 1. Exact 3x3 local spatial patch of h1 centered on (px, py)
    for (int c = 0; c < C1; ++c) {
        const float* plane = h1.data() + c * (H * W);
        for (int dy = -1; dy <= 1; ++dy) {
            const int yy = py + dy;
            for (int dx = -1; dx <= 1; ++dx) {
                const int xx = px + dx;
                float val = 0.0f;
                if (px >= 0 && py >= 0 && xx >= 0 && xx < W && yy >= 0 && yy < H) {
                    val = plane[yy * W + xx];
                }
                feat[static_cast<size_t>(fIdx++)] = val;
            }
        }
    }

    // 2. Global average and max pooling of h3 (7x8 = 56 tiles)
    constexpr int hw2 = H2 * W2;
    for (int c = 0; c < C3; ++c) {
        const float* plane = h3.data() + c * hw2;
        float sum = 0.0f;
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < hw2; ++i) {
            const float v = plane[i];
            sum += v;
            if (v > mx) mx = v;
        }
        feat[static_cast<size_t>(fIdx + c)] = sum / static_cast<float>(hw2);
        feat[static_cast<size_t>(fIdx + C3 + c)] = mx;
    }
    fIdx += 2 * C3;

    // 3. Normalized scalar state features
    for (int i = 0; i < SCALARS; ++i) {
        feat[static_cast<size_t>(fIdx++)] = scalars20[i];
    }

    // FC1 + ReLU
    std::array<float, FC_DIM> hidden{};
    for (int i = 0; i < FC_DIM; ++i) {
        const float* wRow = m_fc1W.data() + i * FEAT_DIM;
        float sum = m_fc1B[static_cast<size_t>(i)];
        for (int j = 0; j < FEAT_DIM; ++j) {
            sum += wRow[j] * feat[static_cast<size_t>(j)];
        }
        hidden[static_cast<size_t>(i)] = sum > 0.0f ? sum : 0.0f;
    }

    // Policy logits head
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        const float* wRow = m_piW.data() + a * FC_DIM;
        float sum = m_piB[static_cast<size_t>(a)];
        for (int j = 0; j < FC_DIM; ++j) {
            sum += wRow[j] * hidden[static_cast<size_t>(j)];
        }
        outLogits[a] = sum;
    }

    // Value head + tanh
    float vSum = m_vB[0];
    for (int j = 0; j < FC_DIM; ++j) {
        vSum += m_vW[static_cast<size_t>(j)] * hidden[static_cast<size_t>(j)];
    }
    outValue = std::tanh(vSum);
}
