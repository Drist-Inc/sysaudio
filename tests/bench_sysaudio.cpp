#include "pcm_internal.hpp"
#include "sysaudio/pcm.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <time.h>
#include <vector>

using namespace sysaudio;
using namespace sysaudio::detail;

namespace {
    uint64_t now_ns() noexcept {
        timespec ts{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

    template<typename Fn>
    double measure_median_ns_per_call(Fn&& fn, int warmup, int iters, int trials) {
        for (int i = 0; i < warmup; ++i) fn();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(trials));
        for (int t = 0; t < trials; ++t) {
            const uint64_t t0 = now_ns();
            for (int i = 0; i < iters; ++i) fn();
            const uint64_t t1 = now_ns();
            samples.push_back(static_cast<double>(t1 - t0) / static_cast<double>(iters));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    volatile double g_sink = 0.0;

    void bench_kernel_suite(const char* label, size_t n, int iters) {
        alignas(64) std::vector<float> f_in(n), f_out(n), f_dst(n);
        alignas(64) std::vector<int16_t> s_in(n), s_out(n), s_dst(n);

        std::mt19937 rng{0xBEEF};
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::uniform_int_distribution<int> idist(-30000, 30000);
        for (size_t i = 0; i < n; ++i) {
            f_in[i] = dist(rng);
            f_dst[i] = dist(rng);
            s_in[i] = static_cast<int16_t>(idist(rng));
            s_dst[i] = static_cast<int16_t>(idist(rng));
        }

        constexpr std::array<SimdBackend, 4> backends = {
            SimdBackend::Scalar,
            SimdBackend::Baseline,
            SimdBackend::Avx2,
            SimdBackend::Avx512,
        };

        std::printf("\n=== %s (N=%zu) ===\n", label, n);
        std::printf("%-20s", "kernel");
        for (SimdBackend b : backends) {
            if (backend_supported(b)) {
                std::printf(" | %10s", simd_backend_name(b));
            }
        }
        std::printf(" | best/scalar\n");

        auto run_row = [&](const char* name, auto&& invoke) {
            double scalar_ns = 0.0;
            double best_ns = 1e30;
            std::printf("%-20s", name);
            for (SimdBackend b : backends) {
                if (!backend_supported(b)) continue;
                const auto& ops = table_for_backend(b);
                const double ns = measure_median_ns_per_call([&] { invoke(ops); }, 200, iters, 9);
                if (b == SimdBackend::Scalar) scalar_ns = ns;
                if (ns < best_ns) best_ns = ns;
                std::printf(" | %7.1f ns", ns);
            }
            std::printf(" | %6.2fx\n", scalar_ns / best_ns);
        };

        run_row("float_to_s16", [&](const DspTable& ops) {
            ops.float_to_s16(f_in.data(), s_out.data(), n);
            g_sink = s_out[0];
        });
        run_row("float_s16_to_s16", [&](const DspTable& ops) {
            ops.float_s16_to_s16(f_in.data(), s_out.data(), n);
            g_sink = s_out[0];
        });
        run_row("s16_to_float_norm", [&](const DspTable& ops) {
            ops.s16_to_float_norm(s_in.data(), f_out.data(), n);
            g_sink = f_out[0];
        });
        run_row("scale_float_s16", [&](const DspTable& ops) {
            ops.apply_gain_f32(f_in.data(), f_out.data(), n, 0.85f, -32768.0f, 32767.0f);
            g_sink = f_out[0];
        });
        run_row("mix_add_f32(gain)", [&](const DspTable& ops) {
            ops.mix_add_f32(f_dst.data(), f_in.data(), n, 0.75f);
            g_sink = f_dst[0];
        });
        run_row("mix_add_s16", [&](const DspTable& ops) {
            ops.mix_add_s16(s_dst.data(), s_in.data(), n);
            g_sink = s_dst[0];
        });
        run_row("mix_add_s16(gain)", [&](const DspTable& ops) {
            ops.mix_add_s16_gain(s_dst.data(), s_in.data(), n, 0.75f);
            g_sink = s_dst[0];
        });
        run_row("sum_squares_f32", [&](const DspTable& ops) {
            g_sink = ops.sum_squares_f32(f_in.data(), n);
        });
        run_row("sum_squares_s16", [&](const DspTable& ops) {
            g_sink = ops.sum_squares_s16(s_in.data(), n);
        });
        run_row("peak_abs_f32", [&](const DspTable& ops) {
            g_sink = ops.peak_abs_f32(f_in.data(), n);
        });
    }

    void bench_20_speaker_mix() {
        constexpr size_t kSpeakers = 20;
        constexpr size_t kFrame = 480; // 10 ms mono @ 48 kHz
        std::array<std::array<float, kFrame>, kSpeakers> speakers{};
        alignas(64) std::array<float, kFrame> mixed{};
        alignas(64) std::array<int16_t, kFrame> pcm{};
        std::array<float, kSpeakers> gains{};

        std::mt19937 rng{0x205A};
        std::uniform_real_distribution<float> dist(-2000.0f, 2000.0f);
        for (size_t s = 0; s < kSpeakers; ++s) {
            gains[s] = 0.5f + 0.05f * static_cast<float>(s);
            for (size_t i = 0; i < kFrame; ++i) speakers[s][i] = dist(rng);
        }

        constexpr std::array<SimdBackend, 4> backends = {
            SimdBackend::Scalar,
            SimdBackend::Baseline,
            SimdBackend::Avx2,
            SimdBackend::Avx512,
        };

        std::printf("\n=== 20-speaker 48kHz 10ms mix + float_s16_to_s16 + sum_squares_f32 ===\n");
        double scalar_ns = 0.0;
        double best_ns = 1e30;
        for (SimdBackend b : backends) {
            if (!backend_supported(b)) continue;
            const auto& ops = table_for_backend(b);
            const double ns = measure_median_ns_per_call(
                [&] {
                    std::memset(mixed.data(), 0, sizeof(mixed));
                    for (size_t s = 0; s < kSpeakers; ++s) {
                        ops.mix_add_f32(mixed.data(), speakers[s].data(), kFrame, gains[s]);
                    }
                    ops.float_s16_to_s16(mixed.data(), pcm.data(), kFrame);
                    g_sink = ops.sum_squares_f32(mixed.data(), kFrame) + pcm[0];
                },
                100,
                5000,
                9);
            if (b == SimdBackend::Scalar) scalar_ns = ns;
            if (ns < best_ns) best_ns = ns;
            std::printf("  %-8s: %7.1f ns/frame (%.2fx vs scalar)\n", simd_backend_name(b), ns, scalar_ns / ns);
        }
    }
} // namespace

int main() {
    std::printf("sysaudio benchmark (active=%s)\n", simd_backend_name(active_simd_backend()));
    bench_kernel_suite("48kHz 10ms mono", 480, 20000);
    bench_kernel_suite("48kHz 10ms stereo", 960, 15000);
    bench_20_speaker_mix();
    return 0;
}
