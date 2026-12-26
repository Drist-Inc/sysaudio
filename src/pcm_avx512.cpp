#include "pcm_internal.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

// Compiled strictly with AVX-512F + AVX-512VL + AVX2 + FMA (NO AVX-512BW, NO AVX-512DQ).
namespace {
    constexpr float kInvInt16FullScale = 1.0f / 32768.0f;

    inline __m256i convert_sixteen_norm(const float* in) noexcept {
        const __m512 neg_one = _mm512_set1_ps(-1.0f);
        const __m512 pos_one = _mm512_set1_ps(1.0f);
        const __m512 scale = _mm512_set1_ps(65536.0f);
        const __m512i neg1 = _mm512_set1_epi32(-1);
        const __m512i one = _mm512_set1_epi32(1);

        __m512 v = _mm512_loadu_ps(in);
        const __mmask16 ord = _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
        v = _mm512_maskz_mov_ps(ord, v);
        v = _mm512_max_ps(v, neg_one);
        v = _mm512_min_ps(v, pos_one);
        __m512i t = _mm512_cvttps_epi32(_mm512_mul_ps(v, scale));
        const __mmask16 nonneg = _mm512_cmpgt_epi32_mask(t, neg1);
        t = _mm512_mask_add_epi32(t, nonneg, t, one);
        return _mm512_cvtsepi32_epi16(_mm512_srai_epi32(t, 1));
    }

    inline __m256i convert_sixteen_s16_range(__m512 v) noexcept {
        const __m512 lo = _mm512_set1_ps(-32768.0f);
        const __m512 hi = _mm512_set1_ps(32767.0f);
        const __m512 two = _mm512_set1_ps(2.0f);
        const __m512i neg1 = _mm512_set1_epi32(-1);
        const __m512i one = _mm512_set1_epi32(1);

        const __mmask16 ord = _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q);
        v = _mm512_maskz_mov_ps(ord, v);
        v = _mm512_max_ps(v, lo);
        v = _mm512_min_ps(v, hi);
        __m512i t = _mm512_cvttps_epi32(_mm512_mul_ps(v, two));
        const __mmask16 nonneg = _mm512_cmpgt_epi32_mask(t, neg1);
        t = _mm512_mask_add_epi32(t, nonneg, t, one);
        return _mm512_cvtsepi32_epi16(_mm512_srai_epi32(t, 1));
    }

    inline __m128i convert_eight_norm_avx2(const float* in) noexcept {
        const __m256 neg_one = _mm256_set1_ps(-1.0f);
        const __m256 pos_one = _mm256_set1_ps(1.0f);
        const __m256 scale = _mm256_set1_ps(65536.0f);
        const __m256i neg1 = _mm256_set1_epi32(-1);
        const __m256i one = _mm256_set1_epi32(1);

        __m256 v = _mm256_loadu_ps(in);
        const __mmask8 ord = _mm256_cmp_ps_mask(v, v, _CMP_ORD_Q);
        v = _mm256_maskz_mov_ps(ord, v);
        v = _mm256_max_ps(v, neg_one);
        v = _mm256_min_ps(v, pos_one);
        __m256i t = _mm256_cvttps_epi32(_mm256_mul_ps(v, scale));
        const __mmask8 nonneg = _mm256_cmpgt_epi32_mask(t, neg1);
        t = _mm256_mask_add_epi32(t, nonneg, t, one);
        return _mm256_cvtsepi32_epi16(_mm256_srai_epi32(t, 1));
    }

    inline __m128i convert_eight_s16_range_avx2(__m256 v) noexcept {
        const __m256 lo = _mm256_set1_ps(-32768.0f);
        const __m256 hi = _mm256_set1_ps(32767.0f);
        const __m256 two = _mm256_set1_ps(2.0f);
        const __m256i neg1 = _mm256_set1_epi32(-1);
        const __m256i one = _mm256_set1_epi32(1);

        const __mmask8 ord = _mm256_cmp_ps_mask(v, v, _CMP_ORD_Q);
        v = _mm256_maskz_mov_ps(ord, v);
        v = _mm256_max_ps(v, lo);
        v = _mm256_min_ps(v, hi);
        __m256i t = _mm256_cvttps_epi32(_mm256_mul_ps(v, two));
        const __mmask8 nonneg = _mm256_cmpgt_epi32_mask(t, neg1);
        t = _mm256_mask_add_epi32(t, nonneg, t, one);
        return _mm256_cvtsepi32_epi16(_mm256_srai_epi32(t, 1));
    }

    void float_to_s16_avx512(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), convert_sixteen_norm(in + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), convert_sixteen_norm(in + i + 16));
        }
        for (; i + 16 <= count; i += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), convert_sixteen_norm(in + i));
        }
        for (; i + 8 <= count; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), convert_eight_norm_avx2(in + i));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::to_s16(in[i]);
        }
    }

    void float_s16_to_s16_avx512(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), convert_sixteen_s16_range(_mm512_loadu_ps(in + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16),
                                convert_sixteen_s16_range(_mm512_loadu_ps(in + i + 16)));
        }
        for (; i + 16 <= count; i += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), convert_sixteen_s16_range(_mm512_loadu_ps(in + i)));
        }
        for (; i + 8 <= count; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), convert_eight_s16_range_avx2(_mm256_loadu_ps(in + i)));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::float_s16_to_s16(in[i]);
        }
    }

    void s16_to_float_s16_avx512(const int16_t* in, float* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
            _mm512_storeu_ps(out + i, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v0)));
            _mm512_storeu_ps(out + i + 16, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v1)));
        }
        for (; i + 16 <= count; i += 16) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            _mm512_storeu_ps(out + i, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v0)));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            _mm256_storeu_ps(out + i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }

    void s16_to_float_norm_avx512(const int16_t* in, float* out, size_t count) noexcept {
        const __m512 inv512 = _mm512_set1_ps(kInvInt16FullScale);
        const __m256 inv256 = _mm256_set1_ps(kInvInt16FullScale);
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16));
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v0)), inv512));
            _mm512_storeu_ps(out + i + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v1)), inv512));
        }
        for (; i + 16 <= count; i += 16) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v0)), inv512));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v0)), inv256));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]) * kInvInt16FullScale;
        }
    }

    void apply_gain_f32_avx512(const float* in,
                               float* out,
                               size_t count,
                               float gain,
                               float min_val,
                               float max_val) noexcept {
        if (std::isnan(gain)) {
            const float clamped_zero = std::clamp(0.0f, min_val, max_val);
            const __m512 vzero = _mm512_set1_ps(clamped_zero);
            size_t i = 0;
            for (; i + 16 <= count; i += 16) {
                _mm512_storeu_ps(out + i, vzero);
            }
            for (; i < count; ++i) {
                out[i] = clamped_zero;
            }
            return;
        }
        const __m512 vgain = _mm512_set1_ps(gain);
        const __m512 vmin = _mm512_set1_ps(min_val);
        const __m512 vmax = _mm512_set1_ps(max_val);
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            __m512 p0 = _mm512_mul_ps(_mm512_loadu_ps(in + i), vgain);
            __m512 p1 = _mm512_mul_ps(_mm512_loadu_ps(in + i + 16), vgain);
            p0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(p0, p0, _CMP_ORD_Q), p0);
            p1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(p1, p1, _CMP_ORD_Q), p1);
            p0 = _mm512_min_ps(_mm512_max_ps(p0, vmin), vmax);
            p1 = _mm512_min_ps(_mm512_max_ps(p1, vmin), vmax);
            _mm512_storeu_ps(out + i, p0);
            _mm512_storeu_ps(out + i + 16, p1);
        }
        for (; i + 16 <= count; i += 16) {
            __m512 p = _mm512_mul_ps(_mm512_loadu_ps(in + i), vgain);
            p = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(p, p, _CMP_ORD_Q), p);
            p = _mm512_min_ps(_mm512_max_ps(p, vmin), vmax);
            _mm512_storeu_ps(out + i, p);
        }
        if (i + 8 <= count) {
            const __m256 vgain256 = _mm256_set1_ps(gain);
            const __m256 vmin256 = _mm256_set1_ps(min_val);
            const __m256 vmax256 = _mm256_set1_ps(max_val);
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(in + i), vgain256);
            p = _mm256_maskz_mov_ps(_mm256_cmp_ps_mask(p, p, _CMP_ORD_Q), p);
            p = _mm256_min_ps(_mm256_max_ps(p, vmin256), vmax256);
            _mm256_storeu_ps(out + i, p);
            i += 8;
        }
        for (; i < count; ++i) {
            const float prod = in[i] * gain;
            const float safe = (prod == prod) ? prod : 0.0f;
            out[i] = std::clamp(safe, min_val, max_val);
        }
    }

    void mix_add_f32_avx512(float* dst, const float* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        size_t i = 0;
        if (gain == 1.0f) {
            for (; i + 32 <= count; i += 32) {
                _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
                _mm512_storeu_ps(dst + i + 16,
                                 _mm512_add_ps(_mm512_loadu_ps(dst + i + 16), _mm512_loadu_ps(src + i + 16)));
            }
            for (; i + 16 <= count; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
            }
            for (; i + 8 <= count; i += 8) {
                _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
            }
            for (; i < count; ++i) {
                dst[i] += src[i];
            }
            return;
        }
        const __m512 vgain = _mm512_set1_ps(gain);
        for (; i + 32 <= count; i += 32) {
            const __m512 d0 = _mm512_fmadd_ps(_mm512_loadu_ps(src + i), vgain, _mm512_loadu_ps(dst + i));
            const __m512 d1 = _mm512_fmadd_ps(_mm512_loadu_ps(src + i + 16), vgain, _mm512_loadu_ps(dst + i + 16));
            _mm512_storeu_ps(dst + i, d0);
            _mm512_storeu_ps(dst + i + 16, d1);
        }
        for (; i + 16 <= count; i += 16) {
            _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), vgain, _mm512_loadu_ps(dst + i)));
        }
        if (i + 8 <= count) {
            const __m256 vgain256 = _mm256_set1_ps(gain);
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vgain256, _mm256_loadu_ps(dst + i)));
            i += 8;
        }
        for (; i < count; ++i) {
            dst[i] = std::fma(src[i], gain, dst[i]);
        }
    }

    // Uses 256-bit AVX2 vpaddsw (16 int16/op) to avoid requiring AVX-512BW.
    void mix_add_s16_avx512(int16_t* dst, const int16_t* src, size_t count) noexcept {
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

    void mix_add_s16_gain_avx512(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        if (gain == 1.0f) {
            mix_add_s16_avx512(dst, src, count);
            return;
        }
        const __m512 vgain = _mm512_set1_ps(gain);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m512 vd = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i))));
            const __m512 vs = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
            const __m256i out = convert_sixteen_s16_range(_mm512_fmadd_ps(vs, vgain, vd));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), out);
        }
        if (i + 8 <= count) {
            const __m256 vgain256 = _mm256_set1_ps(gain);
            const __m256 vd = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i))));
            const __m256 vs = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
            const __m128i out = convert_eight_s16_range_avx2(_mm256_fmadd_ps(vs, vgain256, vd));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), out);
            i += 8;
        }
        for (; i < count; ++i) {
            const float mixed = std::fma(static_cast<float>(src[i]), gain, static_cast<float>(dst[i]));
            dst[i] = sysaudio::float_s16_to_s16(mixed);
        }
    }

    double sum_squares_f32_avx512(const float* in, size_t count) noexcept {
        __m512d acc0 = _mm512_setzero_pd();
        __m512d acc1 = _mm512_setzero_pd();
        __m512d acc2 = _mm512_setzero_pd();
        __m512d acc3 = _mm512_setzero_pd();
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(in + i));
            const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(in + i + 8));
            const __m512d d2 = _mm512_cvtps_pd(_mm256_loadu_ps(in + i + 16));
            const __m512d d3 = _mm512_cvtps_pd(_mm256_loadu_ps(in + i + 24));
            acc0 = _mm512_fmadd_pd(d0, d0, acc0);
            acc1 = _mm512_fmadd_pd(d1, d1, acc1);
            acc2 = _mm512_fmadd_pd(d2, d2, acc2);
            acc3 = _mm512_fmadd_pd(d3, d3, acc3);
        }
        for (; i + 8 <= count; i += 8) {
            const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(in + i));
            acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        }
        const __m512d sum = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
        double res = _mm512_reduce_add_pd(sum);
        for (; i < count; ++i) {
            const double s = static_cast<double>(in[i]);
            res += s * s;
        }
        return res;
    }

    // Uses 256-bit AVX2 vpmaddwd with 4 YMM accumulators (no AVX-512BW needed).
    double sum_squares_s16_avx512(const int16_t* in, size_t count) noexcept {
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

    float peak_abs_f32_avx512(const float* in, size_t count) noexcept {
        // Use integer vpandd (AVX-512F) instead of vandps (AVX-512DQ).
        const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 m0 = _mm512_setzero_ps();
        __m512 m1 = _mm512_setzero_ps();
        __m512 m2 = _mm512_setzero_ps();
        __m512 m3 = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 64 <= count; i += 64) {
            const __m512 v0 = _mm512_loadu_ps(in + i);
            const __m512 v1 = _mm512_loadu_ps(in + i + 16);
            const __m512 v2 = _mm512_loadu_ps(in + i + 32);
            const __m512 v3 = _mm512_loadu_ps(in + i + 48);
            const __m512 a0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v0, v0, _CMP_ORD_Q),
                                                  _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v0), abs_mask)));
            const __m512 a1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v1, v1, _CMP_ORD_Q),
                                                  _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v1), abs_mask)));
            const __m512 a2 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v2, v2, _CMP_ORD_Q),
                                                  _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v2), abs_mask)));
            const __m512 a3 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v3, v3, _CMP_ORD_Q),
                                                  _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v3), abs_mask)));
            m0 = _mm512_max_ps(m0, a0);
            m1 = _mm512_max_ps(m1, a1);
            m2 = _mm512_max_ps(m2, a2);
            m3 = _mm512_max_ps(m3, a3);
        }
        for (; i + 16 <= count; i += 16) {
            const __m512 v = _mm512_loadu_ps(in + i);
            const __m512 a = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v, v, _CMP_ORD_Q),
                                                 _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask)));
            m0 = _mm512_max_ps(m0, a);
        }
        float peak = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
        if (i + 8 <= count) {
            const __m256i abs_mask256 = _mm256_set1_epi32(0x7FFFFFFF);
            const __m256 v = _mm256_loadu_ps(in + i);
            const __m256 a = _mm256_maskz_mov_ps(
                _mm256_cmp_ps_mask(v, v, _CMP_ORD_Q),
                _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), abs_mask256)));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float tail_peak = _mm_cvtss_f32(m128);
            if (tail_peak > peak) peak = tail_peak;
            i += 8;
        }
        for (; i < count; ++i) {
            const float a = std::fabs(in[i]);
            if (a > peak) peak = a;
        }
        return peak;
    }

    constexpr sysaudio::detail::DspTable kAvx512Table{
        .float_to_s16 = float_to_s16_avx512,
        .float_s16_to_s16 = float_s16_to_s16_avx512,
        .s16_to_float_s16 = s16_to_float_s16_avx512,
        .s16_to_float_norm = s16_to_float_norm_avx512,
        .apply_gain_f32 = apply_gain_f32_avx512,
        .mix_add_f32 = mix_add_f32_avx512,
        .mix_add_s16 = mix_add_s16_avx512,
        .mix_add_s16_gain = mix_add_s16_gain_avx512,
        .sum_squares_f32 = sum_squares_f32_avx512,
        .sum_squares_s16 = sum_squares_s16_avx512,
        .peak_abs_f32 = peak_abs_f32_avx512,
    };
} // namespace

namespace sysaudio::detail {
    const DspTable& avx512_table() noexcept { return kAvx512Table; }
} // namespace sysaudio::detail
