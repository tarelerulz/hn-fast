// noise code copied verbatim from audio.cpp src/community_models/sanotts/runtime.cpp (lines 66-170)
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace hn { constexpr double kPi = 3.14159265358979323846;
constexpr int kMtN = 624;
constexpr int kMtM = 397;

struct AtenMt19937 {
    uint32_t state[kMtN];
    int left = 1;
    int next = 0;

    explicit AtenMt19937(uint64_t seed) {
        // ATen mt19937_engine::init_with_uint32 -- only the low 32 bits used.
        state[0] = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
        for (int i = 1; i < kMtN; ++i) {
            state[i] = 1812433253U * (state[i - 1] ^ (state[i - 1] >> 30)) +
                       static_cast<uint32_t>(i);
        }
    }

    static uint32_t twist(uint32_t u, uint32_t v) {
        const uint32_t mixed = (u & 0x80000000U) | (v & 0x7FFFFFFFU);
        return (mixed >> 1) ^ ((v & 1U) != 0U ? 0x9908B0DFU : 0U);
    }

    void next_state() {
        left = kMtN;
        next = 0;
        int i = 0;
        for (; i < kMtN - kMtM; ++i) {
            state[i] = state[i + kMtM] ^ twist(state[i], state[i + 1]);
        }
        for (; i < kMtN - 1; ++i) {
            state[i] = state[i + kMtM - kMtN] ^ twist(state[i], state[i + 1]);
        }
        state[kMtN - 1] = state[kMtM - 1] ^ twist(state[kMtN - 1], state[0]);
    }

    uint32_t random() {
        if (--left <= 0) {
            next_state();
        }
        uint32_t y = state[next++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680U;
        y ^= (y << 15) & 0xEFC60000U;
        y ^= (y >> 18);
        return y;
    }

    /** at::uniform_real_distribution<float>: (raw & (2^24 - 1)) * 2^-24. */
    float uniform() {
        return static_cast<float>(random() & 0xFFFFFFU) * (1.0F / 16777216.0F);
    }
};

/** ATen normal_fill_16, mean 0 std 1, float32 throughout. In place. */
void normal_fill_16(float * d) {
    for (int j = 0; j < 8; ++j) {
        const float u1 = 1.0F - d[j];
        const float u2 = d[j + 8];
        const float radius = std::sqrt(-2.0F * std::log(u1));
        const float theta = static_cast<float>(2.0 * kPi) * u2;
        d[j] = radius * std::cos(theta);
        d[j + 8] = radius * std::sin(theta);
    }
}

std::vector<float> seeded_noise(uint64_t seed, int64_t channels, int64_t frames) {
    const int64_t size = channels * frames;
    if (size < 16) {
        // torch dispatches sizes under 16 to a scalar path this does not
        // implement; the decoder always asks for channels*frames above that.
        throw std::runtime_error("sanoTTS seeded noise needs at least 16 values");
    }
    AtenMt19937 gen(seed);
    std::vector<float> out(static_cast<size_t>(size));
    for (auto & value : out) {
        value = gen.uniform();
    }
    int64_t i = 0;
    for (; i + 16 <= size; i += 16) {
        normal_fill_16(out.data() + i);
    }
    if (size % 16 != 0) {
        // Torch draws a FRESH block of 16 (continuing the same stream) and
        // overwrites the last 16 values with it; the loop's remainder is
        // discarded, so the tail is not simply its leftover.
        float tail[16];
        for (float & value : tail) {
            value = gen.uniform();
        }
        normal_fill_16(tail);
        std::memcpy(out.data() + size - 16, tail, sizeof(tail));
    }
    return out;
}

}
