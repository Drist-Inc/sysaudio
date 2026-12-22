#include "sysaudio/pcm.hpp"

#include <algorithm>

#ifdef SYSAUDIO_HAS_AVX2_BACKEND
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace sysaudio::detail {
    void convert_avx2(std::span<const float> in, std::span<int16_t> out);
} // namespace sysaudio::detail
#endif

namespace {
    void convert_scalar(std::span<const float> in, std::span<int16_t> out) {
        const size_t count = std::min(in.size(), out.size());
        for (size_t i = 0; i < count; ++i) out[i] = sysaudio::to_s16(in[i]);
    }

#ifdef SYSAUDIO_HAS_AVX2_BACKEND
    bool has_avx2() {
#ifdef _MSC_VER
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7)
            return false;
        __cpuid(regs, 1);
        constexpr int kOsXsave = 1 << 27;
        constexpr int kAvx = 1 << 28;
        if ((regs[2] & (kOsXsave | kAvx)) != (kOsXsave | kAvx) || (_xgetbv(0) & 6) != 6)
            return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
#else
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
#endif
    }

#endif
} // namespace

void sysaudio::float_to_s16(std::span<const float> in, std::span<int16_t> out) {
#ifdef SYSAUDIO_HAS_AVX2_BACKEND
    static const auto convert = has_avx2() ? detail::convert_avx2 : convert_scalar;
    convert(in, out);
#else
    convert_scalar(in, out);
#endif
}
