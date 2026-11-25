// host helpers copied verbatim from audio.cpp src/community_models/sanotts/graph_common.h (linspace01 .. frame_features)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace hn {
inline void linspace01(float * dst, int64_t n) {
    if (n <= 0) {
        return;
    }
    if (n == 1) {
        dst[0] = 0.0F;
        return;
    }
    const auto step = 1.0F / static_cast<float>(n - 1);
    const int64_t half = n / 2;
    for (int64_t i = 0; i < half; ++i) {
        dst[i] = step * static_cast<float>(i);
    }
    for (int64_t i = half; i < n; ++i) {
        dst[i] = std::fma(-step, static_cast<float>(n - 1 - i), 1.0F);
    }
}
inline std::vector<float> duration_features(int64_t token_count, int64_t max_tokens) {
    std::vector<float> feats(static_cast<size_t>(3 * token_count));
    linspace01(feats.data(), token_count);
    const auto length_hint = static_cast<float>(
        std::log1p(static_cast<double>(token_count)) /
        std::log1p(static_cast<double>(max_tokens)));
    std::fill_n(feats.begin() + token_count, token_count, length_hint);
    std::fill_n(feats.begin() + 2 * token_count, token_count, 1.0F);
    return feats;
}

/** [token_pos, duration_hint] rows for the token stage. */
inline std::vector<float> token_features(
    int64_t token_count,
    const std::vector<int64_t> & durations) {
    std::vector<float> feats(static_cast<size_t>(2 * token_count));
    linspace01(feats.data(), token_count);
    double max_duration = 1.0;
    for (const int64_t duration : durations) {
        max_duration = std::max(max_duration, static_cast<double>(duration));
    }
    const double log_max_duration = std::log1p(max_duration);
    for (int64_t token = 0; token < token_count; ++token) {
        feats[static_cast<size_t>(token_count + token)] = static_cast<float>(
            std::log1p(static_cast<double>(durations[static_cast<size_t>(token)])) /
            log_max_duration);
    }
    return feats;
}

/** exp -> clamp_min(1) -> *scale -> round (ties to even) -> clamp, in
 *  double, exactly as the references compute it. Returns per-token frame
 *  counts and validates the total against the trained limits. */
inline std::vector<int64_t> round_durations(
    const std::vector<float> & log_duration,
    double scale,
    int64_t max_frames_per_token,
    int64_t max_total_frames,
    int64_t & total_frames) {
    std::vector<int64_t> durations(log_duration.size());
    total_frames = 0;
    for (size_t token = 0; token < log_duration.size(); ++token) {
        double value = std::exp(static_cast<double>(log_duration[token]));
        if (!std::isfinite(value)) {
            throw std::runtime_error("sanoTTS duration predictor produced a non-finite duration");
        }
        if (value < 1.0) {
            value = 1.0;
        }
        value = std::rint(value * scale);
        if (value < 1.0) {
            value = 1.0;
        }
        if (value > static_cast<double>(max_frames_per_token)) {
            value = static_cast<double>(max_frames_per_token);
        }
        durations[token] = static_cast<int64_t>(value);
        total_frames += durations[token];
    }
    if (total_frames < 1 || total_frames > max_total_frames) {
        throw std::runtime_error(
            "sanoTTS expanded to " + std::to_string(total_frames) +
            " frames, outside the supported range");
    }
    return durations;
}

/** Repeat each token's context vector across its own frames. */
inline std::vector<float> expand_context(
    const std::vector<float> & token_context,
    const std::vector<int64_t> & durations,
    int64_t hidden,
    int64_t token_count,
    int64_t frames) {
    std::vector<float> expanded(static_cast<size_t>(hidden * frames));
    for (int64_t channel = 0; channel < hidden; ++channel) {
        const float * row = token_context.data() + channel * token_count;
        float * out_row = expanded.data() + channel * frames;
        int64_t at = 0;
        for (int64_t token = 0; token < token_count; ++token) {
            const float value = row[token];
            for (int64_t j = 0; j < durations[static_cast<size_t>(token)]; ++j) {
                out_row[at++] = value;
            }
        }
    }
    return expanded;
}

/** [frame_pos, token_pos, duration_pos] rows -- expand_features' documented
 *  float semantics: doubles cast to fp32, a duration of 1 contributing 0. */
inline std::vector<float> frame_features(
    int64_t token_count,
    const std::vector<int64_t> & durations,
    int64_t frames) {
    std::vector<float> feats(static_cast<size_t>(3 * frames));
    linspace01(feats.data(), frames);
    const int64_t denominator = token_count > 1 ? token_count - 1 : 1;
    float * token_pos = feats.data() + frames;
    float * duration_pos = feats.data() + 2 * frames;
    int64_t at = 0;
    for (int64_t token = 0; token < token_count; ++token) {
        const int64_t count = durations[static_cast<size_t>(token)];
        const auto position = static_cast<float>(
            static_cast<double>(token) / static_cast<double>(denominator));
        for (int64_t j = 0; j < count; ++j) {
            token_pos[at] = position;
            duration_pos[at] = count == 1
                ? 0.0F
                : static_cast<float>(
                      static_cast<double>(j) / static_cast<double>(count - 1));
            ++at;
        }
    }
    return feats;
}

}
