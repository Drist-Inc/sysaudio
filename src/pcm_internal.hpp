#pragma once

#include "sysaudio/pcm.hpp"

#include <cstddef>
#include <cstdint>

namespace sysaudio::detail {
    struct DspTable {
        void (*float_to_s16)(const float* in, int16_t* out, size_t count) noexcept;
        void (*float_s16_to_s16)(const float* in, int16_t* out, size_t count) noexcept;
        void (*s16_to_float_s16)(const int16_t* in, float* out, size_t count) noexcept;
        void (*s16_to_float_norm)(const int16_t* in, float* out, size_t count) noexcept;
        void (*apply_gain_f32)(const float* in,
                               float* out,
                               size_t count,
                               float gain,
                               float min_val,
                               float max_val) noexcept;
        void (*mix_add_f32)(float* dst, const float* src, size_t count, float gain) noexcept;
        void (*mix_add_s16)(int16_t* dst, const int16_t* src, size_t count) noexcept;
        void (*mix_add_s16_gain)(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept;
        double (*sum_squares_f32)(const float* in, size_t count) noexcept;
        double (*sum_squares_s16)(const int16_t* in, size_t count) noexcept;
        float (*peak_abs_f32)(const float* in, size_t count) noexcept;
    };

    void warm_up_dsp() noexcept;
    const DspTable& scalar_table() noexcept;

#ifdef SYSAUDIO_HAS_BASELINE_BACKEND
    const DspTable& baseline_table() noexcept;
#endif

#ifdef SYSAUDIO_HAS_AVX2_BACKEND
    const DspTable& avx2_table() noexcept;
#endif

#ifdef SYSAUDIO_HAS_AVX512_BACKEND
    const DspTable& avx512_table() noexcept;
#endif

    // Pure CPUID+XCR0 classifier (also verified by Z3 SMT proof).
    SimdBackend select_x86_backend(uint32_t max_leaf,
                                   uint32_t ecx1,
                                   uint32_t ebx7,
                                   uint64_t xcr0,
                                   bool compiled_baseline,
                                   bool compiled_avx2,
                                   bool compiled_avx512) noexcept;

    bool backend_supported(SimdBackend backend) noexcept;
    const DspTable& table_for_backend(SimdBackend backend) noexcept;
} // namespace sysaudio::detail
