#include "pcm_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SYSAUDIO_ARCH_X86 1
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {
    constexpr float kInvInt16FullScale = 1.0f / 32768.0f;

    void float_to_s16_scalar(const float* in, int16_t* out, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            out[i] = sysaudio::to_s16(in[i]);
        }
    }

    void float_s16_to_s16_scalar(const float* in, int16_t* out, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            out[i] = sysaudio::float_s16_to_s16(in[i]);
        }
    }

    void s16_to_float_s16_scalar(const int16_t* in, float* out, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }

    void s16_to_float_norm_scalar(const int16_t* in, float* out, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            out[i] = static_cast<float>(in[i]) * kInvInt16FullScale;
        }
    }

    void apply_gain_f32_scalar(const float* in,
                               float* out,
                               size_t count,
                               float gain,
                               float min_val,
                               float max_val) noexcept {
        if (std::isnan(gain)) {
            const float clamped_zero = std::clamp(0.0f, min_val, max_val);
            for (size_t i = 0; i < count; ++i) {
                out[i] = clamped_zero;
            }
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const float prod = in[i] * gain;
            const float safe = (prod == prod) ? prod : 0.0f;
            out[i] = std::clamp(safe, min_val, max_val);
        }
    }

    void mix_add_f32_scalar(float* dst, const float* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) {
            return;
        }
        if (gain == 1.0f) {
            for (size_t i = 0; i < count; ++i) {
                dst[i] += src[i];
            }
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            dst[i] += src[i] * gain;
        }
    }

    void mix_add_s16_scalar(int16_t* dst, const int16_t* src, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) {
            const int32_t sum = static_cast<int32_t>(dst[i]) + static_cast<int32_t>(src[i]);
            dst[i] = static_cast<int16_t>(std::clamp(sum, int32_t{-32768}, int32_t{32767}));
        }
    }

    void mix_add_s16_gain_scalar(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) {
            return;
        }
        if (gain == 1.0f) {
            mix_add_s16_scalar(dst, src, count);
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const float mixed = static_cast<float>(dst[i]) + static_cast<float>(src[i]) * gain;
            dst[i] = sysaudio::float_s16_to_s16(mixed);
        }
    }

    double sum_squares_f32_scalar(const float* in, size_t count) noexcept {
        double sum0 = 0.0;
        double sum1 = 0.0;
        double sum2 = 0.0;
        double sum3 = 0.0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const double s0 = static_cast<double>(in[i]);
            const double s1 = static_cast<double>(in[i + 1]);
            const double s2 = static_cast<double>(in[i + 2]);
            const double s3 = static_cast<double>(in[i + 3]);
            sum0 += s0 * s0;
            sum1 += s1 * s1;
            sum2 += s2 * s2;
            sum3 += s3 * s3;
        }
        for (; i < count; ++i) {
            const double s = static_cast<double>(in[i]);
            sum0 += s * s;
        }
        return (sum0 + sum1) + (sum2 + sum3);
    }

    double sum_squares_s16_scalar(const int16_t* in, size_t count) noexcept {
        uint64_t sum0 = 0;
        uint64_t sum1 = 0;
        uint64_t sum2 = 0;
        uint64_t sum3 = 0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const int64_t s0 = in[i];
            const int64_t s1 = in[i + 1];
            const int64_t s2 = in[i + 2];
            const int64_t s3 = in[i + 3];
            sum0 += static_cast<uint64_t>(s0 * s0);
            sum1 += static_cast<uint64_t>(s1 * s1);
            sum2 += static_cast<uint64_t>(s2 * s2);
            sum3 += static_cast<uint64_t>(s3 * s3);
        }
        for (; i < count; ++i) {
            const int64_t s = in[i];
            sum0 += static_cast<uint64_t>(s * s);
        }
        return static_cast<double>((sum0 + sum1) + (sum2 + sum3));
    }

    float peak_abs_f32_scalar(const float* in, size_t count) noexcept {
        float m0 = 0.0f;
        float m1 = 0.0f;
        float m2 = 0.0f;
        float m3 = 0.0f;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const float a0 = std::fabs(in[i]);
            const float a1 = std::fabs(in[i + 1]);
            const float a2 = std::fabs(in[i + 2]);
            const float a3 = std::fabs(in[i + 3]);
            if (a0 > m0) m0 = a0;
            if (a1 > m1) m1 = a1;
            if (a2 > m2) m2 = a2;
            if (a3 > m3) m3 = a3;
        }
        for (; i < count; ++i) {
            const float a = std::fabs(in[i]);
            if (a > m0) m0 = a;
        }
        const float m01 = m0 > m1 ? m0 : m1;
        const float m23 = m2 > m3 ? m2 : m3;
        return m01 > m23 ? m01 : m23;
    }

    constexpr sysaudio::detail::DspTable kScalarTable{
        .float_to_s16 = float_to_s16_scalar,
        .float_s16_to_s16 = float_s16_to_s16_scalar,
        .s16_to_float_s16 = s16_to_float_s16_scalar,
        .s16_to_float_norm = s16_to_float_norm_scalar,
        .apply_gain_f32 = apply_gain_f32_scalar,
        .mix_add_f32 = mix_add_f32_scalar,
        .mix_add_s16 = mix_add_s16_scalar,
        .mix_add_s16_gain = mix_add_s16_gain_scalar,
        .sum_squares_f32 = sum_squares_f32_scalar,
        .sum_squares_s16 = sum_squares_s16_scalar,
        .peak_abs_f32 = peak_abs_f32_scalar,
    };

#ifdef SYSAUDIO_ARCH_X86
    struct X86CpuFeatures {
        uint32_t max_leaf = 0;
        uint32_t ecx1 = 0;
        uint32_t ebx7 = 0;
        uint64_t xcr0 = 0;
    };

    X86CpuFeatures query_x86_features() noexcept {
        X86CpuFeatures f{};
#ifdef _MSC_VER
        int regs[4]{};
        __cpuid(regs, 0);
        f.max_leaf = static_cast<uint32_t>(regs[0]);
        if (f.max_leaf >= 1) {
            __cpuid(regs, 1);
            f.ecx1 = static_cast<uint32_t>(regs[2]);
            constexpr uint32_t kOsXsave = 1u << 27;
            if ((f.ecx1 & kOsXsave) != 0) {
                f.xcr0 = _xgetbv(0);
            }
        }
        if (f.max_leaf >= 7) {
            __cpuidex(regs, 7, 0);
            f.ebx7 = static_cast<uint32_t>(regs[1]);
        }
#else
        uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(0, 0, eax, ebx, ecx, edx);
        f.max_leaf = eax;
        if (f.max_leaf >= 1) {
            __cpuid_count(1, 0, eax, ebx, ecx, edx);
            f.ecx1 = ecx;
            constexpr uint32_t kOsXsave = 1u << 27;
            if ((f.ecx1 & kOsXsave) != 0) {
                uint32_t lo = 0, hi = 0;
                __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
                f.xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
            }
        }
        if (f.max_leaf >= 7) {
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            f.ebx7 = ebx;
        }
#endif
        return f;
    }
#endif

    sysaudio::SimdBackend detect_active_backend() noexcept {
#ifdef SYSAUDIO_ARCH_X86
        const X86CpuFeatures f = query_x86_features();
        constexpr bool kHasBaseline =
#ifdef SYSAUDIO_HAS_BASELINE_BACKEND
            true;
#else
            false;
#endif
        constexpr bool kHasAvx2 =
#ifdef SYSAUDIO_HAS_AVX2_BACKEND
            true;
#else
            false;
#endif
        constexpr bool kHasAvx512 =
#ifdef SYSAUDIO_HAS_AVX512_BACKEND
            true;
#else
            false;
#endif
        return sysaudio::detail::select_x86_backend(
            f.max_leaf, f.ecx1, f.ebx7, f.xcr0, kHasBaseline, kHasAvx2, kHasAvx512);
#elif defined(SYSAUDIO_HAS_BASELINE_BACKEND)
        return sysaudio::SimdBackend::Baseline;
#else
        return sysaudio::SimdBackend::Scalar;
#endif
    }

    const sysaudio::detail::DspTable& active_table() noexcept {
        static const sysaudio::detail::DspTable& table =
            sysaudio::detail::table_for_backend(sysaudio::active_simd_backend());
        return table;
    }

    float compute_rms_dbfs(double sum_squares, size_t count, float full_scale, float silence_dbfs) noexcept {
        if (count == 0 || !(full_scale > 0.0f)) {
            return silence_dbfs;
        }
        const double rms = std::sqrt(sum_squares / static_cast<double>(count)) / static_cast<double>(full_scale);
        return rms > 0.0 ? std::max(silence_dbfs, static_cast<float>(20.0 * std::log10(rms))) : silence_dbfs;
    }
} // namespace

namespace sysaudio::detail {
    void warm_up_dsp() noexcept { (void)active_table(); }

    const DspTable& scalar_table() noexcept { return kScalarTable; }

    SimdBackend select_x86_backend(uint32_t max_leaf,
                                   uint32_t ecx1,
                                   uint32_t ebx7,
                                   uint64_t xcr0,
                                   bool compiled_baseline,
                                   bool compiled_avx2,
                                   bool compiled_avx512) noexcept {
        constexpr uint32_t kFma = 1u << 12;
        constexpr uint32_t kOsXsave = 1u << 27;
        constexpr uint32_t kAvx = 1u << 28;
        constexpr uint32_t kAvx2 = 1u << 5;
        constexpr uint32_t kAvx512F = 1u << 16;
        constexpr uint32_t kAvx512VL = 1u << 31;
        constexpr uint64_t kXcr0Avx = 0x6ull;
        constexpr uint64_t kXcr0Avx512 = 0xE6ull;

        const bool has_leaf7 = max_leaf >= 7u;
        const bool has_avx_fma_os = (ecx1 & (kOsXsave | kAvx | kFma)) == (kOsXsave | kAvx | kFma);
        const bool has_avx2 = has_leaf7 && has_avx_fma_os && ((xcr0 & kXcr0Avx) == kXcr0Avx) &&
                              ((ebx7 & kAvx2) == kAvx2);
        const bool has_avx512 = has_avx2 && ((xcr0 & kXcr0Avx512) == kXcr0Avx512) &&
                                ((ebx7 & (kAvx512F | kAvx512VL)) == (kAvx512F | kAvx512VL));

        if (compiled_avx512 && has_avx512) {
            return SimdBackend::Avx512;
        }
        if (compiled_avx2 && has_avx2) {
            return SimdBackend::Avx2;
        }
        if (compiled_baseline) {
            return SimdBackend::Baseline;
        }
        return SimdBackend::Scalar;
    }

    bool backend_supported(SimdBackend backend) noexcept {
        const SimdBackend active = active_simd_backend();
        switch (backend) {
            case SimdBackend::Scalar:
                return true;
            case SimdBackend::Baseline:
#ifdef SYSAUDIO_HAS_BASELINE_BACKEND
                return static_cast<uint8_t>(active) >= static_cast<uint8_t>(SimdBackend::Baseline);
#else
                return false;
#endif
            case SimdBackend::Avx2:
#ifdef SYSAUDIO_HAS_AVX2_BACKEND
                return static_cast<uint8_t>(active) >= static_cast<uint8_t>(SimdBackend::Avx2);
#else
                return false;
#endif
            case SimdBackend::Avx512:
#ifdef SYSAUDIO_HAS_AVX512_BACKEND
                return active == SimdBackend::Avx512;
#else
                return false;
#endif
        }
        return false;
    }

    const DspTable& table_for_backend(SimdBackend backend) noexcept {
        switch (backend) {
            case SimdBackend::Scalar:
                return scalar_table();
            case SimdBackend::Baseline:
#ifdef SYSAUDIO_HAS_BASELINE_BACKEND
                return baseline_table();
#else
                return scalar_table();
#endif
            case SimdBackend::Avx2:
#ifdef SYSAUDIO_HAS_AVX2_BACKEND
                return avx2_table();
#else
                return scalar_table();
#endif
            case SimdBackend::Avx512:
#ifdef SYSAUDIO_HAS_AVX512_BACKEND
                return avx512_table();
#else
                return scalar_table();
#endif
        }
        return scalar_table();
    }
} // namespace sysaudio::detail

namespace sysaudio {
    SimdBackend active_simd_backend() noexcept {
        static const SimdBackend detected = detect_active_backend();
        return detected;
    }

    const char* simd_backend_name(SimdBackend backend) noexcept {
        switch (backend) {
            case SimdBackend::Scalar:
                return "scalar";
            case SimdBackend::Baseline:
#if defined(__aarch64__) || defined(_M_ARM64)
                return "neon";
#else
                return "sse2";
#endif
            case SimdBackend::Avx2:
                return "avx2";
            case SimdBackend::Avx512:
                return "avx512";
        }
        return "unknown";
    }

    void float_to_s16(std::span<const float> in, std::span<int16_t> out) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        active_table().float_to_s16(in.data(), out.data(), count);
    }

    void float_s16_to_s16(std::span<const float> in, std::span<int16_t> out) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        active_table().float_s16_to_s16(in.data(), out.data(), count);
    }

    void s16_to_float_s16(std::span<const int16_t> in, std::span<float> out) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        active_table().s16_to_float_s16(in.data(), out.data(), count);
    }

    void s16_to_float_norm(std::span<const int16_t> in, std::span<float> out) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        active_table().s16_to_float_norm(in.data(), out.data(), count);
    }

    void scale_float_s16(std::span<float> samples, float gain) noexcept {
        if (samples.empty()) return;
        active_table().apply_gain_f32(samples.data(), samples.data(), samples.size(), gain, -32768.0f, 32767.0f);
    }

    void scale_float_s16(std::span<const float> in, std::span<float> out, float gain) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        active_table().apply_gain_f32(in.data(), out.data(), count, gain, -32768.0f, 32767.0f);
    }

    void apply_gain_f32(std::span<float> samples, float gain, float min_val, float max_val) noexcept {
        if (samples.empty()) return;
        if (min_val > max_val) std::swap(min_val, max_val);
        active_table().apply_gain_f32(samples.data(), samples.data(), samples.size(), gain, min_val, max_val);
    }

    void apply_gain_f32(std::span<const float> in,
                        std::span<float> out,
                        float gain,
                        float min_val,
                        float max_val) noexcept {
        const size_t count = std::min(in.size(), out.size());
        if (count == 0) return;
        if (min_val > max_val) std::swap(min_val, max_val);
        active_table().apply_gain_f32(in.data(), out.data(), count, gain, min_val, max_val);
    }

    void mix_add_f32(std::span<float> dst, std::span<const float> src, float gain) noexcept {
        const size_t count = std::min(dst.size(), src.size());
        if (count == 0 || gain == 0.0f) return;
        active_table().mix_add_f32(dst.data(), src.data(), count, gain);
    }

    void mix_add_s16(std::span<int16_t> dst, std::span<const int16_t> src) noexcept {
        const size_t count = std::min(dst.size(), src.size());
        if (count == 0) return;
        active_table().mix_add_s16(dst.data(), src.data(), count);
    }

    void mix_add_s16(std::span<int16_t> dst, std::span<const int16_t> src, float gain) noexcept {
        const size_t count = std::min(dst.size(), src.size());
        if (count == 0 || gain == 0.0f) return;
        if (gain == 1.0f) {
            active_table().mix_add_s16(dst.data(), src.data(), count);
            return;
        }
        active_table().mix_add_s16_gain(dst.data(), src.data(), count, gain);
    }

    double sum_squares_f32(std::span<const float> samples) noexcept {
        if (samples.empty()) return 0.0;
        return active_table().sum_squares_f32(samples.data(), samples.size());
    }

    double sum_squares_s16(std::span<const int16_t> samples) noexcept {
        if (samples.empty()) return 0.0;
        return active_table().sum_squares_s16(samples.data(), samples.size());
    }

    float rms_dbfs(std::span<const float> samples, float full_scale, float silence_dbfs) noexcept {
        return compute_rms_dbfs(sum_squares_f32(samples), samples.size(), full_scale, silence_dbfs);
    }

    float rms_dbfs(std::span<const int16_t> samples, float silence_dbfs) noexcept {
        return compute_rms_dbfs(sum_squares_s16(samples), samples.size(), kInt16FullScale, silence_dbfs);
    }

    float peak_abs_f32(std::span<const float> samples) noexcept {
        if (samples.empty()) return 0.0f;
        return active_table().peak_abs_f32(samples.data(), samples.size());
    }
} // namespace sysaudio
