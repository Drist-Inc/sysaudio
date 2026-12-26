#ifdef NDEBUG
#undef NDEBUG
#endif

#include "pcm_internal.hpp"
#include "sysaudio/pcm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define SYSAUDIO_HAS_MMAP_GUARD 1
#endif

using namespace sysaudio;
using namespace sysaudio::detail;

namespace {
    constexpr std::array<SimdBackend, 4> kAllBackends = {
        SimdBackend::Scalar,
        SimdBackend::Baseline,
        SimdBackend::Avx2,
        SimdBackend::Avx512,
    };

    constexpr std::array<size_t, 17> kEdgeCounts = {
        0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 480, 960, 1920,
    };

#ifdef SYSAUDIO_HAS_MMAP_GUARD
    struct GuardedBuffer {
        void* base = nullptr;
        size_t total_bytes = 0;
        size_t page_size = 0;

        explicit GuardedBuffer(size_t data_pages = 2) {
            page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
            // Layout: [PROT_NONE guard][data_pages RW][PROT_NONE guard]
            total_bytes = (data_pages + 2) * page_size;
            base = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            assert(base != MAP_FAILED);
            assert(mprotect(base, page_size, PROT_NONE) == 0);
            assert(mprotect(static_cast<uint8_t*>(base) + (data_pages + 1) * page_size, page_size, PROT_NONE) == 0);
        }

        ~GuardedBuffer() {
            if (base && base != MAP_FAILED) {
                munmap(base, total_bytes);
            }
        }

        uint8_t* data_start() const noexcept { return static_cast<uint8_t*>(base) + page_size; }
        uint8_t* data_end() const noexcept { return static_cast<uint8_t*>(base) + total_bytes - page_size; }

        template<typename T>
        T* flush_trailing(size_t count) const noexcept {
            const size_t bytes = count * sizeof(T);
            return reinterpret_cast<T*>(data_end() - bytes);
        }

        template<typename T>
        T* flush_leading() const noexcept {
            return reinterpret_cast<T*>(data_start());
        }
    };
#endif

    void test_rtcd_classifier() {
        constexpr uint32_t kFma = 1u << 12;
        constexpr uint32_t kOsXsave = 1u << 27;
        constexpr uint32_t kAvx = 1u << 28;
        constexpr uint32_t kAvx2 = 1u << 5;
        constexpr uint32_t kAvx512F = 1u << 16;
        constexpr uint32_t kAvx512VL = 1u << 31;

        const uint32_t full_ecx1 = kOsXsave | kAvx | kFma;
        const uint32_t full_ebx7 = kAvx2 | kAvx512F | kAvx512VL;

        assert(select_x86_backend(7, full_ecx1, full_ebx7, 0xE6, true, true, true) == SimdBackend::Avx512);
        // Missing AVX-512VL -> falls back to AVX2
        assert(select_x86_backend(7, full_ecx1, kAvx2 | kAvx512F, 0xE6, true, true, true) == SimdBackend::Avx2);
        // Missing AVX-512 XCR0 bits (only 0x6) -> falls back to AVX2
        assert(select_x86_backend(7, full_ecx1, full_ebx7, 0x6, true, true, true) == SimdBackend::Avx2);
        // Missing OSXSAVE -> falls back to Baseline
        assert(select_x86_backend(7, kAvx | kFma, full_ebx7, 0xE6, true, true, true) == SimdBackend::Baseline);
        // Missing FMA -> falls back to Baseline
        assert(select_x86_backend(7, kOsXsave | kAvx, full_ebx7, 0xE6, true, true, true) == SimdBackend::Baseline);
        // max_leaf < 7 -> falls back to Baseline
        assert(select_x86_backend(6, full_ecx1, full_ebx7, 0xE6, true, true, true) == SimdBackend::Baseline);
        // No baseline compiled -> Scalar
        assert(select_x86_backend(6, 0, 0, 0, false, false, false) == SimdBackend::Scalar);
    }

    void test_special_values_and_ties() {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float snan = std::numeric_limits<float>::signaling_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = std::numeric_limits<float>::denorm_min();

        std::vector<float> s16_inputs = {
            0.0f,
            -0.0f,
            sub,
            -sub,
            qnan,
            -qnan,
            snan,
            inf,
            -inf,
            -40000.0f,
            -32768.5f,
            -32768.0f,
            -32767.5f,
            std::nextafter(-0.5f, 0.0f),
            -0.5f,
            std::nextafter(-0.5f, -1.0f),
            std::nextafter(0.5f, 0.0f),
            0.5f,
            std::nextafter(0.5f, 1.0f),
            32766.5f,
            32767.0f,
            32767.5f,
            40000.0f,
        };
        // Pad to 67 elements so AVX-512 (32+16+8+tail), AVX2, SSE2, and scalar all run.
        while (s16_inputs.size() < 67) {
            s16_inputs.push_back(static_cast<float>(static_cast<int>(s16_inputs.size()) * 97 - 3000) + 0.5f);
        }

        const auto& ref = scalar_table();
        std::vector<int16_t> ref_out(s16_inputs.size());
        ref.float_s16_to_s16(s16_inputs.data(), ref_out.data(), s16_inputs.size());

        // Check expected tie values explicitly
        assert(ref_out[0] == 0 && ref_out[1] == 0);
        assert(ref_out[4] == 0 && ref_out[5] == 0 && ref_out[6] == 0);
        assert(ref_out[7] == 32767 && ref_out[8] == -32768);
        assert(ref_out[13] == 0 && ref_out[14] == -1 && ref_out[15] == -1);
        assert(ref_out[16] == 0 && ref_out[17] == 1 && ref_out[18] == 1);
        assert(ref_out[19] == 32767 && ref_out[20] == 32767 && ref_out[21] == 32767);

        for (SimdBackend b : kAllBackends) {
            if (!backend_supported(b)) continue;
            const auto& ops = table_for_backend(b);

            std::vector<int16_t> got(s16_inputs.size(), 1234);
            ops.float_s16_to_s16(s16_inputs.data(), got.data(), s16_inputs.size());
            assert(got == ref_out);

            // apply_gain_f32 with NaN/Inf/subnormal inputs
            std::vector<float> ref_gain(s16_inputs.size());
            std::vector<float> got_gain(s16_inputs.size(), -999.0f);
            ref.apply_gain_f32(s16_inputs.data(), ref_gain.data(), s16_inputs.size(), 1.5f, -32768.0f, 32767.0f);
            ops.apply_gain_f32(s16_inputs.data(), got_gain.data(), s16_inputs.size(), 1.5f, -32768.0f, 32767.0f);
            for (size_t i = 0; i < s16_inputs.size(); ++i) {
                assert(got_gain[i] == ref_gain[i]);
            }

            // NaN gain must zero cleanly
            ops.apply_gain_f32(s16_inputs.data(), got_gain.data(), s16_inputs.size(), qnan, -1.0f, 1.0f);
            for (float v : got_gain) {
                assert(v == 0.0f);
            }

            // peak_abs_f32 with NaN mixed in (must ignore NaN and find finite/inf max)
            std::vector<float> peak_in = {qnan, -3.5f, snan, 12.25f, -42.5f, sub, -0.0f};
            while (peak_in.size() < 73) peak_in.push_back(1.0f);
            assert(ops.peak_abs_f32(peak_in.data(), peak_in.size()) == 42.5f);
        }

        // INT16_MIN pairs in sum_squares_s16: (-32768)^2 * 2 = 2^31 (tests uint32_t pmaddwd headroom!)
        std::vector<int16_t> min_s16(97, INT16_MIN);
        const double expected_ss = static_cast<double>(97ULL * 32768ULL * 32768ULL);
        for (SimdBackend b : kAllBackends) {
            if (!backend_supported(b)) continue;
            const auto& ops = table_for_backend(b);
            assert(ops.sum_squares_s16(min_s16.data(), min_s16.size()) == expected_ss);
        }
    }

    void test_differential_all_backends() {
        std::mt19937 rng{0xD5A01234u};
        std::uniform_real_distribution<float> dist_norm(-1.5f, 1.5f);
        std::uniform_real_distribution<float> dist_s16(-40000.0f, 40000.0f);
        std::uniform_int_distribution<int> dist_i16(INT16_MIN, INT16_MAX);

        const auto& ref = scalar_table();

        for (size_t n : kEdgeCounts) {
            std::vector<float> f_norm(n), f_s16(n), f_src(n);
            std::vector<int16_t> s16_a(n), s16_b(n);
            for (size_t i = 0; i < n; ++i) {
                f_norm[i] = dist_norm(rng);
                f_s16[i] = dist_s16(rng);
                f_src[i] = dist_norm(rng);
                s16_a[i] = static_cast<int16_t>(dist_i16(rng));
                s16_b[i] = static_cast<int16_t>(dist_i16(rng));
            }

            std::vector<int16_t> ref_i16(n);
            std::vector<float> ref_f32(n);
            std::vector<int16_t> got_i16(n);
            std::vector<float> got_f32(n);

            for (SimdBackend b : kAllBackends) {
                if (!backend_supported(b)) continue;
                const auto& ops = table_for_backend(b);

                // 1. float_to_s16 (bit-exact)
                ref.float_to_s16(f_norm.data(), ref_i16.data(), n);
                ops.float_to_s16(f_norm.data(), got_i16.data(), n);
                assert(got_i16 == ref_i16);

                // 2. float_s16_to_s16 (bit-exact)
                ref.float_s16_to_s16(f_s16.data(), ref_i16.data(), n);
                ops.float_s16_to_s16(f_s16.data(), got_i16.data(), n);
                assert(got_i16 == ref_i16);

                // 3. s16_to_float_s16 (bit-exact)
                ref.s16_to_float_s16(s16_a.data(), ref_f32.data(), n);
                ops.s16_to_float_s16(s16_a.data(), got_f32.data(), n);
                assert(got_f32 == ref_f32);

                // 4. s16_to_float_norm (bit-exact)
                ref.s16_to_float_norm(s16_a.data(), ref_f32.data(), n);
                ops.s16_to_float_norm(s16_a.data(), got_f32.data(), n);
                assert(got_f32 == ref_f32);

                // 5. apply_gain_f32 (bit-exact)
                ref.apply_gain_f32(f_s16.data(), ref_f32.data(), n, 0.75f, -32768.0f, 32767.0f);
                ops.apply_gain_f32(f_s16.data(), got_f32.data(), n, 0.75f, -32768.0f, 32767.0f);
                assert(got_f32 == ref_f32);

                // 6. mix_add_f32 (gain == 1.0f bit-exact, gain != 1.0f within FMA 1e-5)
                std::vector<float> ref_mix = f_norm;
                std::vector<float> got_mix = f_norm;
                ref.mix_add_f32(ref_mix.data(), f_src.data(), n, 1.0f);
                ops.mix_add_f32(got_mix.data(), f_src.data(), n, 1.0f);
                assert(got_mix == ref_mix);

                ref_mix = f_norm;
                got_mix = f_norm;
                ref.mix_add_f32(ref_mix.data(), f_src.data(), n, 0.37f);
                ops.mix_add_f32(got_mix.data(), f_src.data(), n, 0.37f);
                for (size_t i = 0; i < n; ++i) {
                    assert(std::fabs(got_mix[i] - ref_mix[i]) <= 1e-5f);
                }

                // 7. mix_add_s16 unscaled (bit-exact)
                std::vector<int16_t> ref_m16 = s16_a;
                std::vector<int16_t> got_m16 = s16_a;
                ref.mix_add_s16(ref_m16.data(), s16_b.data(), n);
                ops.mix_add_s16(got_m16.data(), s16_b.data(), n);
                assert(got_m16 == ref_m16);

                // 8. mix_add_s16 scaled (within 1 LSB due to FMA rounding on ties)
                ref_m16 = s16_a;
                got_m16 = s16_a;
                ref.mix_add_s16_gain(ref_m16.data(), s16_b.data(), n, 0.65f);
                ops.mix_add_s16_gain(got_m16.data(), s16_b.data(), n, 0.65f);
                for (size_t i = 0; i < n; ++i) {
                    assert(std::abs(static_cast<int>(got_m16[i]) - static_cast<int>(ref_m16[i])) <= 1);
                }

                // 9. sum_squares_f32 (double precision, relative error < 1e-12)
                const double ref_ssf = ref.sum_squares_f32(f_s16.data(), n);
                const double got_ssf = ops.sum_squares_f32(f_s16.data(), n);
                assert(std::fabs(got_ssf - ref_ssf) <= std::max(1e-9, ref_ssf * 1e-12));

                // 10. sum_squares_s16 (bit-exact integer accumulation)
                const double ref_ssi = ref.sum_squares_s16(s16_a.data(), n);
                const double got_ssi = ops.sum_squares_s16(s16_a.data(), n);
                assert(got_ssi == ref_ssi);

                // 11. peak_abs_f32 (bit-exact)
                const float ref_pk = ref.peak_abs_f32(f_s16.data(), n);
                const float got_pk = ops.peak_abs_f32(f_s16.data(), n);
                assert(got_pk == ref_pk);
            }
        }
    }

#ifdef SYSAUDIO_HAS_MMAP_GUARD
    void test_guard_pages() {
        GuardedBuffer buf_a(4);
        GuardedBuffer buf_b(4);

        for (SimdBackend b : kAllBackends) {
            if (!backend_supported(b)) continue;
            const auto& ops = table_for_backend(b);

            for (size_t n : kEdgeCounts) {
                // Flush against trailing PROT_NONE page (catches any 1-byte over-read or over-write)
                float* f_in_t = buf_a.flush_trailing<float>(n);
                float* f_out_t = buf_b.flush_trailing<float>(n);
                for (size_t i = 0; i < n; ++i) {
                    f_in_t[i] = static_cast<float>(i % 13) * 0.1f - 0.5f;
                    f_out_t[i] = 0.25f;
                }
                int16_t* s_out_t = buf_b.flush_trailing<int16_t>(n);
                ops.float_to_s16(f_in_t, s_out_t, n);
                ops.float_s16_to_s16(f_in_t, s_out_t, n);
                ops.apply_gain_f32(f_in_t, f_out_t, n, 0.5f, -1.0f, 1.0f);
                ops.mix_add_f32(f_out_t, f_in_t, n, 1.0f);
                ops.mix_add_f32(f_out_t, f_in_t, n, 0.5f);
                (void)ops.sum_squares_f32(f_in_t, n);
                (void)ops.peak_abs_f32(f_in_t, n);

                int16_t* s_in_t = buf_a.flush_trailing<int16_t>(n);
                s_out_t = buf_b.flush_trailing<int16_t>(n);
                for (size_t i = 0; i < n; ++i) {
                    s_in_t[i] = static_cast<int16_t>((i * 31) - 1000);
                    s_out_t[i] = static_cast<int16_t>((i * 17) - 500);
                }
                ops.s16_to_float_s16(s_in_t, f_out_t, n);
                ops.s16_to_float_norm(s_in_t, f_out_t, n);
                ops.mix_add_s16(s_out_t, s_in_t, n);
                ops.mix_add_s16_gain(s_out_t, s_in_t, n, 0.75f);
                (void)ops.sum_squares_s16(s_in_t, n);

                // Flush against leading PROT_NONE page (catches any negative-index under-read)
                float* f_in_l = buf_a.flush_leading<float>();
                float* f_out_l = buf_b.flush_leading<float>();
                for (size_t i = 0; i < n; ++i) {
                    f_in_l[i] = 0.25f;
                    f_out_l[i] = 0.5f;
                }
                int16_t* s_out_l = buf_b.flush_leading<int16_t>();
                ops.float_to_s16(f_in_l, s_out_l, n);
                ops.float_s16_to_s16(f_in_l, s_out_l, n);
                ops.apply_gain_f32(f_in_l, f_out_l, n, 0.5f, -1.0f, 1.0f);
                ops.mix_add_f32(f_out_l, f_in_l, n, 0.5f);
                (void)ops.sum_squares_f32(f_in_l, n);
                (void)ops.peak_abs_f32(f_in_l, n);
            }
        }
    }
#endif

    void test_public_api_and_threads() {
        // Multi-threaded cold-start RTCD check
        std::array<std::thread, 8> threads;
        std::array<SimdBackend, 8> seen{};
        for (size_t t = 0; t < threads.size(); ++t) {
            threads[t] = std::thread([t, &seen] {
                seen[t] = active_simd_backend();
                std::array<float, 480> f{};
                f.fill(16384.0f);
                assert(std::fabs(rms_dbfs(std::span<const float>(f)) - (-6.0205999f)) < 1e-3f);
            });
        }
        for (auto& th : threads) th.join();
        for (SimdBackend s : seen) assert(s == active_simd_backend());

        // Silence RMS
        assert(rms_dbfs(std::span<const float>{}) == kSilenceDbfs);
        assert(rms_dbfs(std::span<const int16_t>{}) == kSilenceDbfs);
        std::array<int16_t, 64> zeros{};
        assert(rms_dbfs(std::span<const int16_t>(zeros)) == kSilenceDbfs);

        // Full-scale s16 RMS
        std::array<int16_t, 64> full{};
        full.fill(INT16_MIN);
        assert(std::fabs(rms_dbfs(std::span<const int16_t>(full)) - 0.0f) < 1e-5f);

        // Public convenience wrappers
        std::array<float, 16> a{};
        std::array<float, 16> b{};
        a.fill(1000.0f);
        b.fill(2000.0f);
        scale_float_s16(a, 2.0f);
        assert(a[0] == 2000.0f && a[15] == 2000.0f);
        mix_add_f32(a, b, 0.5f);
        assert(a[0] == 3000.0f && a[15] == 3000.0f);
        assert(peak_abs_f32(a) == 3000.0f);
    }
} // namespace

int main() {
    std::printf("sysaudio DSP test: active backend = %s\n", simd_backend_name(active_simd_backend()));
    test_rtcd_classifier();
    test_special_values_and_ties();
    test_differential_all_backends();
#ifdef SYSAUDIO_HAS_MMAP_GUARD
    test_guard_pages();
#endif
    test_public_api_and_threads();
    std::printf("sysaudio DSP test: ALL PASSED\n");
    return 0;
}
