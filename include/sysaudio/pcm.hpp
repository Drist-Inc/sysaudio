#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>

namespace sysaudio {
    inline constexpr int kSampleRateHz = 48000;
    inline constexpr size_t kFramesPer10ms = kSampleRateHz / 100;
    inline constexpr size_t kSystemAudioChannels = 2;

    inline int16_t to_s16(float value) {
        if (std::isnan(value))
            return 0;

        // Add the signed half step in double so the float just below 0.5 still truncates to zero.
        const double scaled = std::clamp(value * 32768.f, -32768.f, 32767.f);
        return static_cast<int16_t>(scaled + std::copysign(0.5f, value));
    }

    inline void float_to_s16(std::span<const float> in, std::span<int16_t> out) {
        for (size_t i = 0; i < std::min(in.size(), out.size()); ++i) out[i] = to_s16(in[i]);
    }

    inline void
    float_to_s16(std::span<const float* const> channels, size_t stride, size_t first, std::span<int16_t> out) {
        for (size_t c = 0; c < channels.size(); ++c)
            for (size_t i = 0; i < out.size() / channels.size(); ++i)
                out[i * channels.size() + c] = to_s16(channels[c][(first + i) * stride]);
    }
} // namespace sysaudio
