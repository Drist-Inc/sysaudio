#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sysaudio {
    inline constexpr int kSampleRateHz = 48000;
    inline constexpr size_t kFramesPer10ms = kSampleRateHz / 100;
    inline constexpr size_t kSystemAudioChannels = 2;
    inline constexpr float kInt16FullScale = 32768.0f;
    inline constexpr float kSilenceDbfs = -100.0f;

    enum class SimdBackend : uint8_t {
        Scalar = 0,
        Baseline = 1, // SSE2 on x86_64, NEON on aarch64
        Avx2 = 2,     // AVX2 + FMA on x86_64
        Avx512 = 3,   // AVX-512F + AVX-512VL on x86_64
    };

    [[nodiscard]] SimdBackend active_simd_backend() noexcept;
    [[nodiscard]] const char* simd_backend_name(SimdBackend backend) noexcept;

    [[nodiscard]] inline int16_t to_s16(float value) noexcept {
        if (std::isnan(value))
            return 0;

        // Add the signed half step in double so the float just below 0.5 still
        // truncates to zero.
        const double scaled = std::clamp(value * 32768.f, -32768.f, 32767.f);
        return static_cast<int16_t>(scaled + std::copysign(0.5f, value));
    }

    [[nodiscard]] inline int16_t float_s16_to_s16(float sample) noexcept {
        if (std::isnan(sample))
            return 0;

        const double clamped = std::clamp(static_cast<double>(sample), -32768.0, 32767.0);
        return static_cast<int16_t>(clamped + (clamped < 0.0 ? -0.5 : 0.5));
    }

    // Format conversions
    void float_to_s16(std::span<const float> in, std::span<int16_t> out) noexcept;

    inline void
    float_to_s16(std::span<const float* const> channels, size_t stride, size_t first, std::span<int16_t> out) {
        for (size_t c = 0; c < channels.size(); ++c)
            for (size_t i = 0; i < out.size() / channels.size(); ++i)
                out[i * channels.size() + c] = to_s16(channels[c][(first + i) * stride]);
    }

    void float_s16_to_s16(std::span<const float> in, std::span<int16_t> out) noexcept;
    void s16_to_float_s16(std::span<const int16_t> in, std::span<float> out) noexcept;
    void s16_to_float_norm(std::span<const int16_t> in, std::span<float> out) noexcept;

    // Gain / scaling with clamping (NaN-safe: NaN samples or NaN gain produce 0.0f)
    void scale_float_s16(std::span<float> samples, float gain) noexcept;
    void scale_float_s16(std::span<const float> in, std::span<float> out, float gain) noexcept;
    void apply_gain_f32(std::span<float> samples, float gain, float min_val = -1.0f, float max_val = 1.0f) noexcept;
    void apply_gain_f32(std::span<const float> in,
                        std::span<float> out,
                        float gain,
                        float min_val = -1.0f,
                        float max_val = 1.0f) noexcept;

    // Mixing / accumulation
    void mix_add_f32(std::span<float> dst, std::span<const float> src, float gain = 1.0f) noexcept;
    void mix_add_s16(std::span<int16_t> dst, std::span<const int16_t> src) noexcept;
    void mix_add_s16(std::span<int16_t> dst, std::span<const int16_t> src, float gain) noexcept;

    // Energy, RMS level metering, and peak detection
    [[nodiscard]] double sum_squares_f32(std::span<const float> samples) noexcept;
    [[nodiscard]] double sum_squares_s16(std::span<const int16_t> samples) noexcept;
    [[nodiscard]] float
    rms_dbfs(std::span<const float> samples, float full_scale = kInt16FullScale, float silence_dbfs = kSilenceDbfs) noexcept;
    [[nodiscard]] float rms_dbfs(std::span<const int16_t> samples, float silence_dbfs = kSilenceDbfs) noexcept;
    [[nodiscard]] float peak_abs_f32(std::span<const float> samples) noexcept;
} // namespace sysaudio
