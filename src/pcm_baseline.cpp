#include "pcm_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>

namespace {
    constexpr float kInvInt16FullScale = 1.0f / 32768.0f;

    inline __m128i convert_four_norm(const float* in) noexcept {
        const __m128 neg_one = _mm_set1_ps(-1.0f);
        const __m128 pos_one = _mm_set1_ps(1.0f);
        const __m128 scale = _mm_set1_ps(65536.0f);
        const __m128i neg1 = _mm_set1_epi32(-1);

        __m128 v = _mm_loadu_ps(in);
        v = _mm_and_ps(v, _mm_cmpord_ps(v, v));
        v = _mm_max_ps(v, neg_one);
        v = _mm_min_ps(v, pos_one);
        __m128i t = _mm_cvttps_epi32(_mm_mul_ps(v, scale));
        t = _mm_sub_epi32(t, _mm_cmpgt_epi32(t, neg1));
        return _mm_srai_epi32(t, 1);
    }

    inline __m128i convert_four_s16_range(__m128 v) noexcept {
        const __m128 lo = _mm_set1_ps(-32768.0f);
        const __m128 hi = _mm_set1_ps(32767.0f);
        const __m128 two = _mm_set1_ps(2.0f);
        const __m128i neg1 = _mm_set1_epi32(-1);

        v = _mm_and_ps(v, _mm_cmpord_ps(v, v));
        v = _mm_max_ps(v, lo);
        v = _mm_min_ps(v, hi);
        __m128i t = _mm_cvttps_epi32(_mm_mul_ps(v, two));
        t = _mm_sub_epi32(t, _mm_cmpgt_epi32(t, neg1));
        return _mm_srai_epi32(t, 1);
    }

    void float_to_s16_sse2(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i lo = convert_four_norm(in + i);
            const __m128i hi = convert_four_norm(in + i + 4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_packs_epi32(lo, hi));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::to_s16(in[i]);
        }
    }

    void float_s16_to_s16_sse2(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i lo = convert_four_s16_range(_mm_loadu_ps(in + i));
            const __m128i hi = convert_four_s16_range(_mm_loadu_ps(in + i + 4));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_packs_epi32(lo, hi));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::float_s16_to_s16(in[i]);
        }
    }

    void s16_to_float_s16_sse2(const int16_t* in, float* out, size_t count) noexcept {
        const __m128i zero = _mm_setzero_si128();
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i lo = _mm_srai_epi32(_mm_unpacklo_epi16(zero, v), 16);
            const __m128i hi = _mm_srai_epi32(_mm_unpackhi_epi16(zero, v), 16);
            _mm_storeu_ps(out + i, _mm_cvtepi32_ps(lo));
            _mm_storeu_ps(out + i + 4, _mm_cvtepi32_ps(hi));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }

    void s16_to_float_norm_sse2(const int16_t* in, float* out, size_t count) noexcept {
        const __m128i zero = _mm_setzero_si128();
        const __m128 inv = _mm_set1_ps(kInvInt16FullScale);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i lo = _mm_srai_epi32(_mm_unpacklo_epi16(zero, v), 16);
            const __m128i hi = _mm_srai_epi32(_mm_unpackhi_epi16(zero, v), 16);
            _mm_storeu_ps(out + i, _mm_mul_ps(_mm_cvtepi32_ps(lo), inv));
            _mm_storeu_ps(out + i + 4, _mm_mul_ps(_mm_cvtepi32_ps(hi), inv));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]) * kInvInt16FullScale;
        }
    }

    void apply_gain_f32_sse2(const float* in,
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
        const __m128 vgain = _mm_set1_ps(gain);
        const __m128 vmin = _mm_set1_ps(min_val);
        const __m128 vmax = _mm_set1_ps(max_val);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            __m128 p0 = _mm_mul_ps(_mm_loadu_ps(in + i), vgain);
            __m128 p1 = _mm_mul_ps(_mm_loadu_ps(in + i + 4), vgain);
            p0 = _mm_and_ps(p0, _mm_cmpord_ps(p0, p0));
            p1 = _mm_and_ps(p1, _mm_cmpord_ps(p1, p1));
            p0 = _mm_min_ps(_mm_max_ps(p0, vmin), vmax);
            p1 = _mm_min_ps(_mm_max_ps(p1, vmin), vmax);
            _mm_storeu_ps(out + i, p0);
            _mm_storeu_ps(out + i + 4, p1);
        }
        for (; i + 4 <= count; i += 4) {
            __m128 p = _mm_mul_ps(_mm_loadu_ps(in + i), vgain);
            p = _mm_and_ps(p, _mm_cmpord_ps(p, p));
            p = _mm_min_ps(_mm_max_ps(p, vmin), vmax);
            _mm_storeu_ps(out + i, p);
        }
        for (; i < count; ++i) {
            const float prod = in[i] * gain;
            const float safe = (prod == prod) ? prod : 0.0f;
            out[i] = std::clamp(safe, min_val, max_val);
        }
    }

    void mix_add_f32_sse2(float* dst, const float* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        size_t i = 0;
        if (gain == 1.0f) {
            for (; i + 8 <= count; i += 8) {
                _mm_storeu_ps(dst + i, _mm_add_ps(_mm_loadu_ps(dst + i), _mm_loadu_ps(src + i)));
                _mm_storeu_ps(dst + i + 4, _mm_add_ps(_mm_loadu_ps(dst + i + 4), _mm_loadu_ps(src + i + 4)));
            }
            for (; i + 4 <= count; i += 4) {
                _mm_storeu_ps(dst + i, _mm_add_ps(_mm_loadu_ps(dst + i), _mm_loadu_ps(src + i)));
            }
            for (; i < count; ++i) {
                dst[i] += src[i];
            }
            return;
        }
        const __m128 vgain = _mm_set1_ps(gain);
        for (; i + 8 <= count; i += 8) {
            const __m128 d0 = _mm_add_ps(_mm_loadu_ps(dst + i), _mm_mul_ps(_mm_loadu_ps(src + i), vgain));
            const __m128 d1 = _mm_add_ps(_mm_loadu_ps(dst + i + 4), _mm_mul_ps(_mm_loadu_ps(src + i + 4), vgain));
            _mm_storeu_ps(dst + i, d0);
            _mm_storeu_ps(dst + i + 4, d1);
        }
        for (; i + 4 <= count; i += 4) {
            _mm_storeu_ps(dst + i, _mm_add_ps(_mm_loadu_ps(dst + i), _mm_mul_ps(_mm_loadu_ps(src + i), vgain)));
        }
        for (; i < count; ++i) {
            dst[i] += src[i] * gain;
        }
    }

    void mix_add_s16_sse2(int16_t* dst, const int16_t* src, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 8));
            const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_adds_epi16(d0, s0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8), _mm_adds_epi16(d1, s1));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_adds_epi16(d, s));
        }
        for (; i < count; ++i) {
            const int32_t sum = static_cast<int32_t>(dst[i]) + static_cast<int32_t>(src[i]);
            dst[i] = static_cast<int16_t>(std::clamp(sum, int32_t{-32768}, int32_t{32767}));
        }
    }

    void mix_add_s16_gain_sse2(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        if (gain == 1.0f) {
            mix_add_s16_sse2(dst, src, count);
            return;
        }
        const __m128i zero = _mm_setzero_si128();
        const __m128 vgain = _mm_set1_ps(gain);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128i vd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128 d0 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(zero, vd), 16));
            const __m128 d1 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(zero, vd), 16));
            const __m128 s0 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(zero, vs), 16));
            const __m128 s1 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(zero, vs), 16));
            const __m128 m0 = _mm_add_ps(d0, _mm_mul_ps(s0, vgain));
            const __m128 m1 = _mm_add_ps(d1, _mm_mul_ps(s1, vgain));
            const __m128i out = _mm_packs_epi32(convert_four_s16_range(m0), convert_four_s16_range(m1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), out);
        }
        for (; i < count; ++i) {
            const float mixed = static_cast<float>(dst[i]) + static_cast<float>(src[i]) * gain;
            dst[i] = sysaudio::float_s16_to_s16(mixed);
        }
    }

    double sum_squares_f32_sse2(const float* in, size_t count) noexcept {
        __m128d acc0 = _mm_setzero_pd();
        __m128d acc1 = _mm_setzero_pd();
        __m128d acc2 = _mm_setzero_pd();
        __m128d acc3 = _mm_setzero_pd();
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const __m128 v0 = _mm_loadu_ps(in + i);
            const __m128 v1 = _mm_loadu_ps(in + i + 4);
            const __m128d d0 = _mm_cvtps_pd(v0);
            const __m128d d1 = _mm_cvtps_pd(_mm_movehl_ps(v0, v0));
            const __m128d d2 = _mm_cvtps_pd(v1);
            const __m128d d3 = _mm_cvtps_pd(_mm_movehl_ps(v1, v1));
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(d0, d0));
            acc1 = _mm_add_pd(acc1, _mm_mul_pd(d1, d1));
            acc2 = _mm_add_pd(acc2, _mm_mul_pd(d2, d2));
            acc3 = _mm_add_pd(acc3, _mm_mul_pd(d3, d3));
        }
        for (; i + 4 <= count; i += 4) {
            const __m128 v0 = _mm_loadu_ps(in + i);
            const __m128d d0 = _mm_cvtps_pd(v0);
            const __m128d d1 = _mm_cvtps_pd(_mm_movehl_ps(v0, v0));
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(d0, d0));
            acc1 = _mm_add_pd(acc1, _mm_mul_pd(d1, d1));
        }
        const __m128d sum01 = _mm_add_pd(acc0, acc1);
        const __m128d sum23 = _mm_add_pd(acc2, acc3);
        const __m128d total = _mm_add_pd(sum01, sum23);
        alignas(16) double lanes[2];
        _mm_store_pd(lanes, total);
        double res = lanes[0] + lanes[1];
        for (; i < count; ++i) {
            const double s = static_cast<double>(in[i]);
            res += s * s;
        }
        return res;
    }

    double sum_squares_s16_sse2(const int16_t* in, size_t count) noexcept {
        const __m128i zero = _mm_setzero_si128();
        __m128i acc0 = zero;
        __m128i acc1 = zero;
        __m128i acc2 = zero;
        __m128i acc3 = zero;
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i + 8));
            // pmaddwd produces 4 pairs of (s_{2k}^2 + s_{2k+1}^2) in [0, 2^31], exact as uint32_t.
            const __m128i sq0 = _mm_madd_epi16(v0, v0);
            const __m128i sq1 = _mm_madd_epi16(v1, v1);
            acc0 = _mm_add_epi64(acc0, _mm_unpacklo_epi32(sq0, zero));
            acc1 = _mm_add_epi64(acc1, _mm_unpackhi_epi32(sq0, zero));
            acc2 = _mm_add_epi64(acc2, _mm_unpacklo_epi32(sq1, zero));
            acc3 = _mm_add_epi64(acc3, _mm_unpackhi_epi32(sq1, zero));
        }
        for (; i + 8 <= count; i += 8) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const __m128i sq0 = _mm_madd_epi16(v0, v0);
            acc0 = _mm_add_epi64(acc0, _mm_unpacklo_epi32(sq0, zero));
            acc1 = _mm_add_epi64(acc1, _mm_unpackhi_epi32(sq0, zero));
        }
        const __m128i total = _mm_add_epi64(_mm_add_epi64(acc0, acc1), _mm_add_epi64(acc2, acc3));
        alignas(16) uint64_t lanes[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), total);
        uint64_t sum = lanes[0] + lanes[1];
        for (; i < count; ++i) {
            const int64_t s = in[i];
            sum += static_cast<uint64_t>(s * s);
        }
        return static_cast<double>(sum);
    }

    float peak_abs_f32_sse2(const float* in, size_t count) noexcept {
        const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
        __m128 m0 = _mm_setzero_ps();
        __m128 m1 = _mm_setzero_ps();
        __m128 m2 = _mm_setzero_ps();
        __m128 m3 = _mm_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            __m128 v0 = _mm_loadu_ps(in + i);
            __m128 v1 = _mm_loadu_ps(in + i + 4);
            __m128 v2 = _mm_loadu_ps(in + i + 8);
            __m128 v3 = _mm_loadu_ps(in + i + 12);
            v0 = _mm_and_ps(_mm_and_ps(v0, abs_mask), _mm_cmpord_ps(v0, v0));
            v1 = _mm_and_ps(_mm_and_ps(v1, abs_mask), _mm_cmpord_ps(v1, v1));
            v2 = _mm_and_ps(_mm_and_ps(v2, abs_mask), _mm_cmpord_ps(v2, v2));
            v3 = _mm_and_ps(_mm_and_ps(v3, abs_mask), _mm_cmpord_ps(v3, v3));
            m0 = _mm_max_ps(m0, v0);
            m1 = _mm_max_ps(m1, v1);
            m2 = _mm_max_ps(m2, v2);
            m3 = _mm_max_ps(m3, v3);
        }
        for (; i + 4 <= count; i += 4) {
            __m128 v = _mm_loadu_ps(in + i);
            v = _mm_and_ps(_mm_and_ps(v, abs_mask), _mm_cmpord_ps(v, v));
            m0 = _mm_max_ps(m0, v);
        }
        __m128 m = _mm_max_ps(_mm_max_ps(m0, m1), _mm_max_ps(m2, m3));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float peak = _mm_cvtss_f32(m);
        for (; i < count; ++i) {
            const float a = std::fabs(in[i]);
            if (a > peak) peak = a;
        }
        return peak;
    }

    constexpr sysaudio::detail::DspTable kBaselineTable{
        .float_to_s16 = float_to_s16_sse2,
        .float_s16_to_s16 = float_s16_to_s16_sse2,
        .s16_to_float_s16 = s16_to_float_s16_sse2,
        .s16_to_float_norm = s16_to_float_norm_sse2,
        .apply_gain_f32 = apply_gain_f32_sse2,
        .mix_add_f32 = mix_add_f32_sse2,
        .mix_add_s16 = mix_add_s16_sse2,
        .mix_add_s16_gain = mix_add_s16_gain_sse2,
        .sum_squares_f32 = sum_squares_f32_sse2,
        .sum_squares_s16 = sum_squares_s16_sse2,
        .peak_abs_f32 = peak_abs_f32_sse2,
    };
} // namespace

namespace sysaudio::detail {
    const DspTable& baseline_table() noexcept { return kBaselineTable; }
} // namespace sysaudio::detail

#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace {
    constexpr float kInvInt16FullScale = 1.0f / 32768.0f;

    inline int32x4_t convert_four_norm_neon(const float* in) noexcept {
        const float32x4_t neg_one = vdupq_n_f32(-1.0f);
        const float32x4_t pos_one = vdupq_n_f32(1.0f);
        const float32x4_t scale = vdupq_n_f32(65536.0f);
        const int32x4_t neg1 = vdupq_n_s32(-1);

        float32x4_t v = vld1q_f32(in);
        const uint32x4_t ord = vceqq_f32(v, v);
        v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), ord));
        v = vmaxq_f32(v, neg_one);
        v = vminq_f32(v, pos_one);
        int32x4_t t = vcvtq_s32_f32(vmulq_f32(v, scale));
        const int32x4_t bias = vreinterpretq_s32_u32(vcgtq_s32(t, neg1));
        t = vsubq_s32(t, bias);
        return vshrq_n_s32(t, 1);
    }

    inline int32x4_t convert_four_s16_range_neon(float32x4_t v) noexcept {
        const float32x4_t lo = vdupq_n_f32(-32768.0f);
        const float32x4_t hi = vdupq_n_f32(32767.0f);
        const float32x4_t two = vdupq_n_f32(2.0f);
        const int32x4_t neg1 = vdupq_n_s32(-1);

        const uint32x4_t ord = vceqq_f32(v, v);
        v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), ord));
        v = vmaxq_f32(v, lo);
        v = vminq_f32(v, hi);
        int32x4_t t = vcvtq_s32_f32(vmulq_f32(v, two));
        const int32x4_t bias = vreinterpretq_s32_u32(vcgtq_s32(t, neg1));
        t = vsubq_s32(t, bias);
        return vshrq_n_s32(t, 1);
    }

    void float_to_s16_neon(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const int16x4_t lo = vqmovn_s32(convert_four_norm_neon(in + i));
            const int16x4_t hi = vqmovn_s32(convert_four_norm_neon(in + i + 4));
            vst1q_s16(out + i, vcombine_s16(lo, hi));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::to_s16(in[i]);
        }
    }

    void float_s16_to_s16_neon(const float* in, int16_t* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const int16x4_t lo = vqmovn_s32(convert_four_s16_range_neon(vld1q_f32(in + i)));
            const int16x4_t hi = vqmovn_s32(convert_four_s16_range_neon(vld1q_f32(in + i + 4)));
            vst1q_s16(out + i, vcombine_s16(lo, hi));
        }
        for (; i < count; ++i) {
            out[i] = sysaudio::float_s16_to_s16(in[i]);
        }
    }

    void s16_to_float_s16_neon(const int16_t* in, float* out, size_t count) noexcept {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vld1q_s16(in + i);
            vst1q_f32(out + i, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))));
            vst1q_f32(out + i + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]);
        }
    }

    void s16_to_float_norm_neon(const int16_t* in, float* out, size_t count) noexcept {
        const float32x4_t inv = vdupq_n_f32(kInvInt16FullScale);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vld1q_s16(in + i);
            vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), inv));
            vst1q_f32(out + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), inv));
        }
        for (; i < count; ++i) {
            out[i] = static_cast<float>(in[i]) * kInvInt16FullScale;
        }
    }

    void apply_gain_f32_neon(const float* in,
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
        const float32x4_t vgain = vdupq_n_f32(gain);
        const float32x4_t vmin = vdupq_n_f32(min_val);
        const float32x4_t vmax = vdupq_n_f32(max_val);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            float32x4_t p0 = vmulq_f32(vld1q_f32(in + i), vgain);
            float32x4_t p1 = vmulq_f32(vld1q_f32(in + i + 4), vgain);
            p0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(p0), vceqq_f32(p0, p0)));
            p1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(p1), vceqq_f32(p1, p1)));
            vst1q_f32(out + i, vminq_f32(vmaxq_f32(p0, vmin), vmax));
            vst1q_f32(out + i + 4, vminq_f32(vmaxq_f32(p1, vmin), vmax));
        }
        for (; i + 4 <= count; i += 4) {
            float32x4_t p = vmulq_f32(vld1q_f32(in + i), vgain);
            p = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(p), vceqq_f32(p, p)));
            vst1q_f32(out + i, vminq_f32(vmaxq_f32(p, vmin), vmax));
        }
        for (; i < count; ++i) {
            const float prod = in[i] * gain;
            const float safe = (prod == prod) ? prod : 0.0f;
            out[i] = std::clamp(safe, min_val, max_val);
        }
    }

    void mix_add_f32_neon(float* dst, const float* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        size_t i = 0;
        if (gain == 1.0f) {
            for (; i + 8 <= count; i += 8) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
                vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
            }
            for (; i + 4 <= count; i += 4) {
                vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
            }
            for (; i < count; ++i) {
                dst[i] += src[i];
            }
            return;
        }
        const float32x4_t vgain = vdupq_n_f32(gain);
        for (; i + 8 <= count; i += 8) {
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vgain));
            vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), vgain));
        }
        for (; i + 4 <= count; i += 4) {
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vgain));
        }
        for (; i < count; ++i) {
            dst[i] += src[i] * gain;
        }
    }

    void mix_add_s16_neon(int16_t* dst, const int16_t* src, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            vst1q_s16(dst + i, vqaddq_s16(vld1q_s16(dst + i), vld1q_s16(src + i)));
            vst1q_s16(dst + i + 8, vqaddq_s16(vld1q_s16(dst + i + 8), vld1q_s16(src + i + 8)));
        }
        for (; i + 8 <= count; i += 8) {
            vst1q_s16(dst + i, vqaddq_s16(vld1q_s16(dst + i), vld1q_s16(src + i)));
        }
        for (; i < count; ++i) {
            const int32_t sum = static_cast<int32_t>(dst[i]) + static_cast<int32_t>(src[i]);
            dst[i] = static_cast<int16_t>(std::clamp(sum, int32_t{-32768}, int32_t{32767}));
        }
    }

    void mix_add_s16_gain_neon(int16_t* dst, const int16_t* src, size_t count, float gain) noexcept {
        if (gain == 0.0f) return;
        if (gain == 1.0f) {
            mix_add_s16_neon(dst, src, count);
            return;
        }
        const float32x4_t vgain = vdupq_n_f32(gain);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const int16x8_t vd = vld1q_s16(dst + i);
            const int16x8_t vs = vld1q_s16(src + i);
            const float32x4_t d0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vd)));
            const float32x4_t d1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vd)));
            const float32x4_t s0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vs)));
            const float32x4_t s1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vs)));
            const int16x4_t lo = vqmovn_s32(convert_four_s16_range_neon(vfmaq_f32(d0, s0, vgain)));
            const int16x4_t hi = vqmovn_s32(convert_four_s16_range_neon(vfmaq_f32(d1, s1, vgain)));
            vst1q_s16(dst + i, vcombine_s16(lo, hi));
        }
        for (; i < count; ++i) {
            const float mixed = static_cast<float>(dst[i]) + static_cast<float>(src[i]) * gain;
            dst[i] = sysaudio::float_s16_to_s16(mixed);
        }
    }

    double sum_squares_f32_neon(const float* in, size_t count) noexcept {
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        float64x2_t acc2 = vdupq_n_f64(0.0);
        float64x2_t acc3 = vdupq_n_f64(0.0);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const float32x4_t v0 = vld1q_f32(in + i);
            const float32x4_t v1 = vld1q_f32(in + i + 4);
            const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v0));
            const float64x2_t d1 = vcvt_high_f64_f32(v0);
            const float64x2_t d2 = vcvt_f64_f32(vget_low_f32(v1));
            const float64x2_t d3 = vcvt_high_f64_f32(v1);
            acc0 = vfmaq_f64(acc0, d0, d0);
            acc1 = vfmaq_f64(acc1, d1, d1);
            acc2 = vfmaq_f64(acc2, d2, d2);
            acc3 = vfmaq_f64(acc3, d3, d3);
        }
        for (; i + 4 <= count; i += 4) {
            const float32x4_t v0 = vld1q_f32(in + i);
            const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v0));
            const float64x2_t d1 = vcvt_high_f64_f32(v0);
            acc0 = vfmaq_f64(acc0, d0, d0);
            acc1 = vfmaq_f64(acc1, d1, d1);
        }
        const float64x2_t total = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
        double res = vaddvq_f64(total);
        for (; i < count; ++i) {
            const double s = static_cast<double>(in[i]);
            res += s * s;
        }
        return res;
    }

    double sum_squares_s16_neon(const int16_t* in, size_t count) noexcept {
        uint64x2_t acc0 = vdupq_n_u64(0);
        uint64x2_t acc1 = vdupq_n_u64(0);
        uint64x2_t acc2 = vdupq_n_u64(0);
        uint64x2_t acc3 = vdupq_n_u64(0);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            const int16x8_t v0 = vld1q_s16(in + i);
            const int16x8_t v1 = vld1q_s16(in + i + 8);
            const uint32x4_t sq0 = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(v0), vget_low_s16(v0)));
            const uint32x4_t sq1 = vreinterpretq_u32_s32(vmull_high_s16(v0, v0));
            const uint32x4_t sq2 = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(v1), vget_low_s16(v1)));
            const uint32x4_t sq3 = vreinterpretq_u32_s32(vmull_high_s16(v1, v1));
            acc0 = vpadalq_u32(acc0, sq0);
            acc1 = vpadalq_u32(acc1, sq1);
            acc2 = vpadalq_u32(acc2, sq2);
            acc3 = vpadalq_u32(acc3, sq3);
        }
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v0 = vld1q_s16(in + i);
            const uint32x4_t sq0 = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(v0), vget_low_s16(v0)));
            const uint32x4_t sq1 = vreinterpretq_u32_s32(vmull_high_s16(v0, v0));
            acc0 = vpadalq_u32(acc0, sq0);
            acc1 = vpadalq_u32(acc1, sq1);
        }
        const uint64x2_t total = vaddq_u64(vaddq_u64(acc0, acc1), vaddq_u64(acc2, acc3));
        uint64_t sum = vaddvq_u64(total);
        for (; i < count; ++i) {
            const int64_t s = in[i];
            sum += static_cast<uint64_t>(s * s);
        }
        return static_cast<double>(sum);
    }

    float peak_abs_f32_neon(const float* in, size_t count) noexcept {
        float32x4_t m0 = vdupq_n_f32(0.0f);
        float32x4_t m1 = vdupq_n_f32(0.0f);
        float32x4_t m2 = vdupq_n_f32(0.0f);
        float32x4_t m3 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            float32x4_t v0 = vabsq_f32(vld1q_f32(in + i));
            float32x4_t v1 = vabsq_f32(vld1q_f32(in + i + 4));
            float32x4_t v2 = vabsq_f32(vld1q_f32(in + i + 8));
            float32x4_t v3 = vabsq_f32(vld1q_f32(in + i + 12));
            v0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v0), vceqq_f32(v0, v0)));
            v1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v1), vceqq_f32(v1, v1)));
            v2 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v2), vceqq_f32(v2, v2)));
            v3 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v3), vceqq_f32(v3, v3)));
            m0 = vmaxq_f32(m0, v0);
            m1 = vmaxq_f32(m1, v1);
            m2 = vmaxq_f32(m2, v2);
            m3 = vmaxq_f32(m3, v3);
        }
        for (; i + 4 <= count; i += 4) {
            float32x4_t v = vabsq_f32(vld1q_f32(in + i));
            v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vceqq_f32(v, v)));
            m0 = vmaxq_f32(m0, v);
        }
        float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for (; i < count; ++i) {
            const float a = std::fabs(in[i]);
            if (a > peak) peak = a;
        }
        return peak;
    }

    constexpr sysaudio::detail::DspTable kBaselineTable{
        .float_to_s16 = float_to_s16_neon,
        .float_s16_to_s16 = float_s16_to_s16_neon,
        .s16_to_float_s16 = s16_to_float_s16_neon,
        .s16_to_float_norm = s16_to_float_norm_neon,
        .apply_gain_f32 = apply_gain_f32_neon,
        .mix_add_f32 = mix_add_f32_neon,
        .mix_add_s16 = mix_add_s16_neon,
        .mix_add_s16_gain = mix_add_s16_gain_neon,
        .sum_squares_f32 = sum_squares_f32_neon,
        .sum_squares_s16 = sum_squares_s16_neon,
        .peak_abs_f32 = peak_abs_f32_neon,
    };
} // namespace

namespace sysaudio::detail {
    const DspTable& baseline_table() noexcept { return kBaselineTable; }
} // namespace sysaudio::detail
#else
namespace sysaudio::detail {
    const DspTable& baseline_table() noexcept { return scalar_table(); }
} // namespace sysaudio::detail
#endif
