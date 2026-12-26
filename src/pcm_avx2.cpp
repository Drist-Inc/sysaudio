#include "pcm_internal.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace {
    constexpr float kInvInt16FullScale = 1.0f / 32768.0f;

    inline __m256i convert_eight_norm(const float* in) noexcept {
        const __m256 neg_one = _mm256_set1_ps(-1.0f);
        const __m256 pos_one = _mm256_set1_ps(1.0f);
        const __m256 scale = _mm256_set1_ps(65536.0f);
        const __m256i neg1 = _mm256_set1_epi32(-1);

        __m256 values = _mm256_loadu_ps(in);
        values = _mm256_and_ps(values, _mm256_cmp_ps(values, values, _CMP_ORD_Q));
        values = _mm256_max_ps(values, neg_one);
        values = _mm256_min_ps(values, pos_one);
        __m256i scaled = _mm256_cvttps_epi32(_mm256_mul_ps(values, scale));
        scaled = _mm256_sub_epi32(scaled, _mm256_cmpgt_epi32(scaled, neg1));
        return _mm256_srai_epi32(scaled, 1);
    }

    inline __m256i convert_eight_s16_range(__m256 values) noexcept {
        const __m256 lo = _mm256_set1_ps(-32768.0f);
        const __m256 hi = _mm256_set1_ps(32767.0f);
        const __m256 two = _mm256_set1_ps(2.0f);
        const __m256i neg1 = _mm256_set1_epi32(-1);

        values = _mm256_and_ps(values, _mm256_cmp_ps(values, values, _CMP_ORD_Q));
        values = _mm256_max_ps(values, lo);
        values = _mm256_min_ps(values, hi);
        __m256i scaled = _mm256_cvttps_epi32(_mm256_mul_ps(values, two));
        scaled = _mm256_sub_epi32(scaled, _mm256_cmpgt_epi32(scaled, neg1));
        return _mm256_srai_epi32(scaled, 1);
    }

    void float_to_s16_avx2(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m256i packed = _mm256_packs_epi32(convert_eight_norm(in + i), convert_eight_norm(in + i + 8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_permute4x64_epi64(packed, 0xd8));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::to_s16(in[i]);
        }
    }

    void float_s16_to_s16_avx2(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m256i lo = convert_eight_s16_range(_mm256_loadu_ps(in + i));
            const __m256i hi = convert_eight_s16_range(_mm256_loadu_ps(in + i + 8));
            const __m256i packed = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_permute4x64_epi64(packed, 0xd8));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::float_s16_to_s16(in[i]);
        }
    }

    void s16_to_float_s16_avx2(const int16_t* in, float* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i + 8));
            _mm256_storeu_ps(out + i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo16)));
            _mm256_storeu_ps(out + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi16)));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            _mm256_storeu_ps(out + i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v16)));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }

    void s16_to_float_norm_avx2(const int16_t* in, float* out, size_t count) noexcept {
        const __m256 inv = _mm256_set1_ps(kInvInt16FullScale);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i + 8));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo16)), inv));
            _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi16)), inv));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v16)), inv));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]) * kInvInt16FullScale;
        }
    }

    void apply_gain_f32_avx2(const float* in,
                             float* out,
                             size_t count,
                             float gain,
                             float min_val,
                             float max_val) noexcept {
        if (std::isnan(gain)) {
            const float clamped_zero = std::clamp(0.0f, min_val, max_val);
            const __m256 vzero = _mm256_set1_ps(clamped_zero);
            size_t i = 0;
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(out + i, vzero);
            }
            for (; i < count; ++i) {
                out[i] = clamped_zero;
            }
            return;
        }
        const __m256 vgain = _mm256_set1_ps(gain);
        const __m256 vmin = _mm256_set1_ps(min_val);
        const __m256 vmax = _mm256_set1_ps(max_val);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(in + i), vgain);
            __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(in + i + 8), vgain);
            p0 = _mm256_and_ps(p0, _mm256_cmp_ps(p0, p0, _CMP_ORD_Q));
            p1 = _mm256_and_ps(p1, _mm256_cmp_ps(p1, p1, _CMP_ORD_Q));
            p0 = _mm256_min_ps(_mm256_max_ps(p0, vmin), vmax);
            p1 = _mm256_min_ps(_mm256_max_ps(p1, vmin), vmax);
            _mm256_storeu_ps(out + i, p0);
            _mm256_storeu_ps(out + i + 8, p1);
        }
        for (; i + 8 <= count; i += 8) {
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(in + i), vgain);
            p = _mm256_and_ps(p, _mm256_cmp_ps(p, p, _CMP_ORD_Q));
            p = _mm256_min_ps(_mm256_max_ps(p, vmin), vmax);
            _mm256_storeu_ps(out + i, p);
        }
        for (; i < count; ++i) {
            const float prod = in[i] * gain;
            const float safe = (prod == prod) ? prod : 0.0f;
            out[i] = std::clamp(safe, min_val, max_val);
        }
    }

    void mix_add_f32_avx2(float* dst, const float* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        size_t i = 0;
        if (gain == 1.0f) {
            for (; i + 16 <= count; i += 16) {
                _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
                _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
            }
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
            }
            for (; i < count; ++i) {
                dst[i] += src[i];
            }
            return;
        }
        const __m256 vgain = _mm256_set1_ps(gain);
        for (; i + 16 <= count; i += 16) {
            const __m256 d0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vgain, _mm256_loadu_ps(dst + i));
            const __m256 d1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8), vgain, _mm256_loadu_ps(dst + i + 8));
            _mm256_storeu_ps(dst + i, d0);
            _mm256_storeu_ps(dst + i + 8, d1);
        }
        for (; i + 8 <= count; i += 8) {
            const __m256 d = _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vgain, _mm256_loadu_ps(dst + i));
            _mm256_storeu_ps(dst + i, d);
        }
        for (; i < count; ++i) {
            dst[i] = std::fma(src[i], gain, dst[i]);
        }
    }

    void mix_add_s16_avx2(int16_t* dst, const int16_t* src, size_t count) noexcept {
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_adds_epi16(d0, s0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_adds_epi16(d1, s1));
        }
        for (; i + 16 <= count; i += 16) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_adds_epi16(d, s));
        }
        for (; i < count; ++i) {
            const int32_t sum = static_cast<int32_t>(dst[i]) + static_cast<int32_t>(src[i]);
            dst[i] = static_cast<int16_t>(std::clamp(sum, int32_t{-32768}, int32_t{32767}));
        }
    }

    void mix_add_s16_gain_avx2(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        if (gain == 1.0f) {
            mix_add_s16_avx2(dst, src, count);
            return;
        }
        const __m256 vgain = _mm256_set1_ps(gain);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m256 d0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i))));
            const __m256 d1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8))));
            const __m256 s0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
            const __m256 s1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8))));
            const __m256i lo = convert_eight_s16_range(_mm256_fmadd_ps(s0, vgain, d0));
            const __m256i hi = convert_eight_s16_range(_mm256_fmadd_ps(s1, vgain, d1));
            const __m256i packed = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_permute4x64_epi64(packed, 0xd8));
        }
        for (; i < count; ++i) {
            const float mixed = std::fma(static_cast<float>(src[i]), gain, static_cast<float>(dst[i]));
            dst[i] = sysaudio::float_s16_to_s16(mixed);
        }
    }

    double sum_squares_f32_avx2(const float* in, size_t count) noexcept {
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m256d acc2 = _mm256_setzero_pd();
        __m256d acc3 = _mm256_setzero_pd();
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(in + i));
            const __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(in + i + 4));
            const __m256d d2 = _mm256_cvtps_pd(_mm_loadu_ps(in + i + 8));
            const __m256d d3 = _mm256_cvtps_pd(_mm_loadu_ps(in + i + 12));
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            acc2 = _mm256_fmadd_pd(d2, d2, acc2);
            acc3 = _mm256_fmadd_pd(d3, d3, acc3);
        }
        for (; i + 4 <= count; i += 4) {
            const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(in + i));
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        }
        const __m256d sum = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        const __m128d lo = _mm256_castpd256_pd128(sum);
        const __m128d hi = _mm256_extractf128_pd(sum, 1);
        const __m128d pair = _mm_add_pd(lo, hi);
        alignas(16) double lanes[2];
        _mm_store_pd(lanes, pair);
        double res = lanes[0] + lanes[1];
        for (; i < count; ++i) {
            const double s = static_cast<double>(in[i]);
            res += s * s;
        }
        return res;
    }

    double sum_squares_s16_avx2(const int16_t* in, size_t count) noexcept {
        const __m256i zero = _mm256_setzero_si256();
        __m256i acc0 = zero;
        __m256i acc1 = zero;
        __m256i acc2 = zero;
        __m256i acc3 = zero;
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
            const __m256i sq0 = _mm256_madd_epi16(v0, v0);
            const __m256i sq1 = _mm256_madd_epi16(v1, v1);
            acc0 = _mm256_add_epi64(acc0, _mm256_unpacklo_epi32(sq0, zero));
            acc1 = _mm256_add_epi64(acc1, _mm256_unpackhi_epi32(sq0, zero));
            acc2 = _mm256_add_epi64(acc2, _mm256_unpacklo_epi32(sq1, zero));
            acc3 = _mm256_add_epi64(acc3, _mm256_unpackhi_epi32(sq1, zero));
        }
        for (; i + 16 <= count; i += 16) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            const __m256i sq0 = _mm256_madd_epi16(v0, v0);
            acc0 = _mm256_add_epi64(acc0, _mm256_unpacklo_epi32(sq0, zero));
            acc1 = _mm256_add_epi64(acc1, _mm256_unpackhi_epi32(sq0, zero));
        }
        const __m256i total = _mm256_add_epi64(_mm256_add_epi64(acc0, acc1), _mm256_add_epi64(acc2, acc3));
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
        uint64_t sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for (; i < count; ++i) {
            const int64_t s = in[i];
            sum += static_cast<uint64_t>(s * s);
        }
        return static_cast<double>(sum);
    }

    float peak_abs_f32_avx2(const float* in, size_t count) noexcept {
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 m0 = _mm256_setzero_ps();
        __m256 m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps();
        __m256 m3 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            __m256 v0 = _mm256_loadu_ps(in + i);
            __m256 v1 = _mm256_loadu_ps(in + i + 8);
            __m256 v2 = _mm256_loadu_ps(in + i + 16);
            __m256 v3 = _mm256_loadu_ps(in + i + 24);
            v0 = _mm256_and_ps(_mm256_and_ps(v0, abs_mask), _mm256_cmp_ps(v0, v0, _CMP_ORD_Q));
            v1 = _mm256_and_ps(_mm256_and_ps(v1, abs_mask), _mm256_cmp_ps(v1, v1, _CMP_ORD_Q));
            v2 = _mm256_and_ps(_mm256_and_ps(v2, abs_mask), _mm256_cmp_ps(v2, v2, _CMP_ORD_Q));
            v3 = _mm256_and_ps(_mm256_and_ps(v3, abs_mask), _mm256_cmp_ps(v3, v3, _CMP_ORD_Q));
            m0 = _mm256_max_ps(m0, v0);
            m1 = _mm256_max_ps(m1, v1);
            m2 = _mm256_max_ps(m2, v2);
            m3 = _mm256_max_ps(m3, v3);
        }
        for (; i + 8 <= count; i += 8) {
            __m256 v = _mm256_loadu_ps(in + i);
            v = _mm256_and_ps(_mm256_and_ps(v, abs_mask), _mm256_cmp_ps(v, v, _CMP_ORD_Q));
            m0 = _mm256_max_ps(m0, v);
        }
        const __m256 m256 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float peak = _mm_cvtss_f32(m128);
        for (; i < count; ++i) {
            const float a = std::fabs(in[i]);
            if (a > peak) peak = a;
        }
        return peak;
    }

    constexpr sysaudio::detail::DspTable kAvx2Table{
        .float_to_s16 = float_to_s16_avx2,
        .float_s16_to_s16 = float_s16_to_s16_avx2,
        .s16_to_float_s16 = s16_to_float_s16_avx2,
        .s16_to_float_norm = s16_to_float_norm_avx2,
        .apply_gain_f32 = apply_gain_f32_avx2,
        .mix_add_f32 = mix_add_f32_avx2,
        .mix_add_s16 = mix_add_s16_avx2,
        .mix_add_s16_gain = mix_add_s16_gain_avx2,
        .sum_squares_f32 = sum_squares_f32_avx2,
        .sum_squares_s16 = sum_squares_s16_avx2,
        .peak_abs_f32 = peak_abs_f32_avx2,
    };
} // namespace

namespace sysaudio::detail {
    const DspTable& avx2_table() noexcept { return kAvx2Table; }
} // namespace sysaudio::detail
