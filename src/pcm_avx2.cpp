#include "sysaudio/pcm.hpp"

#include <algorithm>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define SYSAUDIO_AVX2 __attribute__((target("avx2")))
#else
#define SYSAUDIO_AVX2
#endif

namespace {
    SYSAUDIO_AVX2 __m256i convert_eight(const float* in) {
        auto values = _mm256_loadu_ps(in);
        values = _mm256_and_ps(values, _mm256_cmp_ps(values, values, _CMP_ORD_Q));
        values = _mm256_max_ps(values, _mm256_set1_ps(-1.f));
        values = _mm256_min_ps(values, _mm256_set1_ps(1.f));
        // Truncate in half steps. The signed shift rounds negative ties down,
        // so only nonnegative lanes need a bias to round ties away from zero.
        auto scaled = _mm256_cvttps_epi32(_mm256_mul_ps(values, _mm256_set1_ps(65536.f)));
        scaled = _mm256_sub_epi32(scaled, _mm256_cmpgt_epi32(scaled, _mm256_set1_epi32(-1)));
        return _mm256_srai_epi32(scaled, 1);
    }
} // namespace

namespace sysaudio::detail {
    SYSAUDIO_AVX2 void convert_avx2(std::span<const float> in, std::span<int16_t> out) {
        const size_t count = std::min(in.size(), out.size());
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const auto packed = _mm256_packs_epi32(convert_eight(in.data() + i), convert_eight(in.data() + i + 8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data() + i), _mm256_permute4x64_epi64(packed, 0xd8));
        }
        for (; i < count; ++i) out[i] = sysaudio::to_s16(in[i]);
    }
} // namespace sysaudio::detail
