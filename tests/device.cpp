#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <new>
#include <span>
#include <sysaudio/capture.hpp>
#include <sysaudio/device.hpp>
#include <thread>
#include <vector>

#include "../src/callback_gate.hpp"
#include "../src/capture_ring.hpp"

using namespace sysaudio;

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SYSAUDIO_HAS_ALLOC_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define SYSAUDIO_HAS_ALLOC_SANITIZER 1
#endif
#endif

#ifndef SYSAUDIO_HAS_ALLOC_SANITIZER
namespace {
    thread_local bool g_count_allocs = false;
    thread_local size_t g_alloc_count = 0;

    struct ScopedAllocCounter {
        ScopedAllocCounter() noexcept {
            g_alloc_count = 0;
            g_count_allocs = true;
        }
        ~ScopedAllocCounter() noexcept { g_count_allocs = false; }
        [[nodiscard]] size_t count() const noexcept { return g_alloc_count; }
    };
} // namespace

void* operator new(size_t size) {
    if (g_count_allocs) {
        ++g_alloc_count;
    }
    void* ptr = std::malloc(size == 0 ? 1 : size);
    if (!ptr) {
        std::abort();
    }
    return ptr;
}

void* operator new[](size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, size_t) noexcept { std::free(ptr); }
#else
namespace {
    struct ScopedAllocCounter {
        [[nodiscard]] size_t count() const noexcept { return 0; }
    };
} // namespace
#endif

namespace {

    void test_callback_gate() {
        detail::CallbackGate gate;
        {
            std::lock_guard control(gate);
            std::thread audio([&] {
                ScopedAllocCounter allocs;
                std::unique_lock attempt(gate, std::try_to_lock);
                assert(!attempt);
                assert(allocs.count() == 0);
            });
            audio.join();
        }
        std::atomic<bool> entered{false};
        bool finished = false;
        std::thread render([&] {
            std::unique_lock attempt(gate, std::try_to_lock);
            assert(attempt);
            entered = true;
            finished = true;
        });
        while (!entered)
            std::this_thread::yield();
        {
            std::lock_guard drain(gate);
            assert(finished);
        }
        render.join();
    }

    void test_capture_ring() {
        detail::CaptureRing ring;
        constexpr auto frame = SystemAudioFramer::kSamplesPerFrame;
        std::array<float, frame> samples{}, out{};
        samples.fill(0.25f);
        ScopedAllocCounter allocs;
        ring.push(samples);
        ring.mix(out);
        assert(out.front() == 0.f);
        ring.push(samples);
        ring.mix(out);
        assert(out.front() == 0.25f && out.back() == 0.25f);
        ring.mix(out);
        assert(out.front() == 0.5f && out.back() == 0.5f);
        ring.mix(out);
        assert(out.front() == 0.5f);

        // Overflow across the wrap point must keep the newest samples in order.
        constexpr auto capacity = kSystemMaxBufferedFrames * kSystemAudioChannels;
        std::array<float, capacity> full{};
        for (size_t i = 0; i < capacity; ++i)
            full[i] = static_cast<float>(i);
        ring.push(full);
        ring.push(samples);
        std::array<float, capacity> result{};
        ring.mix(result);
        assert(std::ranges::equal(std::span(result).first(capacity - frame), std::span(full).subspan(frame)));
        assert(std::ranges::equal(std::span(result).last(frame), samples));

        std::array<float, capacity + 2> oversized{};
        for (size_t i = 0; i < oversized.size(); ++i)
            oversized[i] = static_cast<float>(i);
        ring.push(samples);
        ring.push(oversized);
        result.fill(0.f);
        ring.mix(result);
        assert(std::ranges::equal(result, std::span(oversized).last(capacity)));
        assert(allocs.count() == 0);
    }

    void test_capture_ring_concurrent() {
        detail::CaptureRing ring;
        constexpr auto frame = SystemAudioFramer::kSamplesPerFrame;
        std::atomic<int> consumed{0};
        std::thread producer([&] {
            std::array<float, frame> samples{};
            // Leave an extra frame so the last read can always re-prime.
            for (int i = 1; i <= 501; ++i) {
                while (i > consumed + 4)
                    std::this_thread::yield();
                samples.fill(static_cast<float>(i));
                ring.push(samples);
            }
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (consumed < 500) {
            std::array<float, frame> out{};
            ring.mix(out);
            if (!out.front()) {
                assert(std::chrono::steady_clock::now() < deadline);
                std::this_thread::yield();
                continue;
            }
            const float expected = static_cast<float>(consumed + 1);
            assert(std::ranges::all_of(out, [expected](float sample) { return sample == expected; }));
            ++consumed;
        }
        producer.join();
    }

    void test_capture_ring_concurrent_overflow() {
        detail::CaptureRing ring;
        constexpr auto frame = SystemAudioFramer::kSamplesPerFrame;
        constexpr int writes = 500;
        std::atomic<bool> done{false};
        std::thread producer([&] {
            // Publish two frames at a time so even the last write can re-prime the ring.
            std::array<float, frame * 2> samples{};
            for (int i = 1; i < writes; i += 2) {
                std::fill_n(samples.begin(), frame, static_cast<float>(i));
                std::fill_n(samples.begin() + frame, frame, static_cast<float>(i + 1));
                ring.push(samples);
            }
            done = true;
        });
        float last = 0.f;
        auto consume = [&] {
            std::array<float, frame> out{};
            ring.mix(out);
            assert(std::ranges::all_of(out, [&](float sample) { return sample == out.front(); }));
            if (out.front() != 0.f) {
                assert(out.front() > last);
                last = out.front();
            }
        };
        while (!done)
            consume();
        producer.join();
        for (size_t i = 0; i < kSystemMaxBufferedFrames / kFramesPer10ms; ++i)
            consume();
        assert(last == writes);
    }

    void test_config_validation() {
        assert((AudioStreamConfig{48000, 1}).valid());
        assert((AudioStreamConfig{48000, 2}).valid());
        assert((AudioStreamConfig{16000, 1}).valid());
        assert((AudioStreamConfig{44100, 2}).valid());
        assert((AudioStreamConfig{48000, 2}).frames_per_10ms() == 480);
        assert((AudioStreamConfig{48000, 2}).samples_per_10ms() == 960);

        assert(!(AudioStreamConfig{0, 1}).valid());
        assert(!(AudioStreamConfig{48000, 0}).valid());
        assert(!(AudioStreamConfig{48000, 9}).valid());
        assert(!(AudioStreamConfig{44150, 2}).valid());
        assert(!(AudioStreamConfig{4000, 1}).valid());
    }

    void test_input_framer_chunk_sizes() {
        constexpr std::array<size_t, 7> kChunkFrames = {64, 128, 256, 480, 512, 960, 1024};

        for (size_t channels : {size_t{1}, size_t{2}}) {
            for (int rate : {16000, 48000}) {
                const AudioStreamConfig cfg{rate, channels};
                const size_t expected_frame_samples = cfg.samples_per_10ms();
                Pcm10msInputFramer framer;
                assert(framer.configure(cfg));

                for (size_t chunk_frames : kChunkFrames) {
                    framer.reset();
                    const size_t total_frames = cfg.frames_per_10ms() * 12;
                    std::vector<int16_t> source(total_frames * channels);
                    for (size_t i = 0; i < source.size(); ++i) {
                        source[i] = static_cast<int16_t>((i * 17 + 3) & 0x7fff);
                    }

                    std::vector<int16_t> out;
                    out.reserve(source.size());
                    size_t callbacks = 0;
                    size_t pos = 0;

                    {
                        ScopedAllocCounter allocs;
                        while (pos < source.size()) {
                            const size_t take = std::min(chunk_frames * channels, source.size() - pos);
                            framer.push(std::span<const int16_t>(source.data() + pos, take),
                                        [&](std::span<const int16_t> frame) {
                                            assert(frame.size() == expected_frame_samples);
                                            out.insert(out.end(), frame.begin(), frame.end());
                                            ++callbacks;
                                        });
                            pos += take;
                        }
                        assert(allocs.count() == 0);
                    }

                    assert(callbacks == 12);
                    assert(framer.buffered_frames() == 0);
                    assert(out == source);
                }
            }
        }

        // Mixed chunk sizes + silence + reset
        Pcm10msInputFramer framer;
        assert(framer.configure(AudioStreamConfig{48000, 2}));
        std::array<int16_t, 200 * 2> partial{};
        partial.fill(1234);
        size_t calls = 0;
        framer.push(partial, [&](std::span<const int16_t>) { ++calls; });
        assert(calls == 0 && framer.buffered_frames() == 200);
        framer.push_silence(280, [&](std::span<const int16_t> frame) {
            ++calls;
            assert(frame.size() == 960);
            for (size_t i = 0; i < 400; ++i) {
                assert(frame[i] == 1234);
            }
            for (size_t i = 400; i < 960; ++i) {
                assert(frame[i] == 0);
            }
        });
        assert(calls == 1 && framer.buffered_frames() == 0);
        framer.push(partial, [&](std::span<const int16_t>) { ++calls; });
        assert(framer.buffered_frames() == 200);
        framer.reset();
        assert(framer.buffered_frames() == 0);
    }

    void test_output_framer_chunk_sizes_and_zero_fill() {
        constexpr std::array<size_t, 7> kChunkFrames = {64, 128, 256, 480, 512, 960, 1024};

        for (size_t channels : {size_t{1}, size_t{2}}) {
            for (int rate : {16000, 48000}) {
                const AudioStreamConfig cfg{rate, channels};
                const size_t frame_frames = cfg.frames_per_10ms();
                const size_t frame_samples = cfg.samples_per_10ms();
                Pcm10msOutputFramer framer;
                assert(framer.configure(cfg));

                for (size_t chunk_frames : kChunkFrames) {
                    framer.reset();
                    const size_t total_frames = frame_frames * 10;
                    std::vector<int16_t> rendered;
                    rendered.reserve((total_frames + chunk_frames) * channels);
                    std::vector<int16_t> chunk(chunk_frames * channels);

                    size_t next_sample = 0;
                    size_t callbacks = 0;
                    auto source = [&](std::span<int16_t> dst) -> size_t {
                        assert(dst.size() == frame_samples);
                        for (size_t i = 0; i < dst.size(); ++i) {
                            dst[i] = static_cast<int16_t>((next_sample++ * 13 + 7) & 0x7fff);
                        }
                        ++callbacks;
                        return frame_frames;
                    };

                    {
                        ScopedAllocCounter allocs;
                        while (rendered.size() < total_frames * channels) {
                            const auto res = framer.pull(chunk, source);
                            assert(res.frames_written == chunk_frames);
                            assert(res.short_fills == 0);
                            rendered.insert(rendered.end(), chunk.begin(), chunk.end());
                        }
                        assert(allocs.count() == 0);
                    }

                    assert(callbacks >= 10);
                    for (size_t i = 0; i < rendered.size(); ++i) {
                        const int16_t expected = static_cast<int16_t>((i * 13 + 7) & 0x7fff);
                        assert(rendered[i] == expected);
                    }
                }
            }
        }

        // Partial write and zero write must zero-fill remainder.
        Pcm10msOutputFramer framer;
        assert(framer.configure(AudioStreamConfig{48000, 2}));
        std::array<int16_t, 960> out{};
        out.fill(0x5555);
        auto res_partial = framer.pull(out, [](std::span<int16_t> dst) -> size_t {
            assert(dst.size() == 960);
            for (size_t i = 0; i < 100 * 2; ++i) {
                dst[i] = 42;
            }
            return 100;
        });
        assert(res_partial.callbacks == 1 && res_partial.short_fills == 1 && res_partial.frames_written == 480);
        for (size_t i = 0; i < 200; ++i) {
            assert(out[i] == 42);
        }
        for (size_t i = 200; i < 960; ++i) {
            assert(out[i] == 0);
        }

        // Over-reporting callback return is clamped safely.
        out.fill(0x5555);
        auto res_over = framer.pull(out, [](std::span<int16_t> dst) -> size_t {
            std::ranges::fill(dst, int16_t{99});
            return 99999;
        });
        assert(res_over.callbacks == 1 && res_over.short_fills == 0);
        assert(std::ranges::all_of(out, [](int16_t v) { return v == 99; }));
    }

    void benchmark_10ms_framing() {
        constexpr size_t kIterations = 100000; // 1000 seconds of 48 kHz stereo audio
        const AudioStreamConfig cfg{48000, 2};

        Pcm10msInputFramer in_framer;
        Pcm10msOutputFramer out_framer;
        assert(in_framer.configure(cfg));
        assert(out_framer.configure(cfg));

        std::array<int16_t, 512 * 2> in_chunk{};
        for (size_t i = 0; i < in_chunk.size(); ++i) {
            in_chunk[i] = static_cast<int16_t>(i);
        }
        std::array<int16_t, 512 * 2> out_chunk{};

        uint64_t checksum = 0;
        size_t in_frames = 0;
        auto t0 = std::chrono::steady_clock::now();
        {
            ScopedAllocCounter allocs;
            for (size_t i = 0; i < kIterations; ++i) {
                in_framer.push(in_chunk, [&](std::span<const int16_t> frame) {
                    checksum += static_cast<uint16_t>(frame.front());
                    ++in_frames;
                });
            }
            assert(allocs.count() == 0);
        }
        auto t1 = std::chrono::steady_clock::now();

        size_t out_callbacks = 0;
        auto t2 = std::chrono::steady_clock::now();
        {
            ScopedAllocCounter allocs;
            for (size_t i = 0; i < kIterations; ++i) {
                const auto res = out_framer.pull(out_chunk, [&](std::span<int16_t> dst) -> size_t {
                    dst[0] = static_cast<int16_t>(out_callbacks);
                    return 480;
                });
                out_callbacks += res.callbacks;
                checksum += static_cast<uint16_t>(out_chunk[0]);
            }
            assert(allocs.count() == 0);
        }
        auto t3 = std::chrono::steady_clock::now();

        const double in_ns =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(in_frames);
        const double out_ns =
            std::chrono::duration<double, std::nano>(t3 - t2).count() / static_cast<double>(out_callbacks);
        std::cout << "bench 10ms framing (48kHz stereo, 512-frame chunks, 0 heap allocs): "
                  << "input=" << in_ns << " ns/frame (" << in_frames << " frames), "
                  << "output=" << out_ns << " ns/frame (" << out_callbacks << " callbacks), "
                  << "checksum=" << checksum << "\n";
    }

    void test_engine_lifecycle() {
        auto engine = AudioDeviceEngine::create();
        assert(engine != nullptr);
        assert(!engine->backend_name().empty());
        assert(!engine->input_running());
        assert(!engine->output_running());
        assert(!engine->output_on_default_device());
        assert(engine->capture_delay_ms() == 0);
        assert(engine->playout_delay_ms() == 0);

        // Invalid parameters always fail cleanly without touching the audio server.
        assert(!engine->start_input("", AudioStreamConfig{48000, 1}, {}));
        assert(!engine->start_input("", AudioStreamConfig{0, 1}, [](const AudioCaptureFrame&) {}));
        assert(!engine->start_input("", AudioStreamConfig{48000, 0}, [](const AudioCaptureFrame&) {}));
        assert(!engine->start_output("", AudioStreamConfig{48000, 2}, {}));
        assert(!engine->start_output("", AudioStreamConfig{12345, 2}, [](AudioPlayoutRequest) { return size_t{0}; }));
        engine->stop_input();
        engine->stop_output();

        const auto inputs = engine->list_devices(AudioDirection::Input);
        const auto outputs = engine->list_devices(AudioDirection::Output);

#ifdef SYSAUDIO_STUB
        assert(engine->backend_name() == "stub");
        assert(inputs.empty() && outputs.empty());
        assert(!engine->set_input_device("default"));
        assert(!engine->set_output_device("default"));
        assert(!engine->start_input("", AudioStreamConfig{48000, 1}, [](const AudioCaptureFrame&) {}));
        assert(!engine->start_output("", AudioStreamConfig{48000, 2}, [](AudioPlayoutRequest) { return size_t{0}; }));
#elif defined(__linux__) && !defined(__ANDROID__)
        assert(engine->backend_name() == "pulseaudio");
        assert(engine->set_input_device("default"));
        assert(engine->set_output_device("default"));

        const auto server_state = probe_pulse_server(std::chrono::milliseconds(500));
        if (server_state == PulseServerState::Ready) {
            std::cout << "live PulseAudio server detected: inputs=" << inputs.size()
                      << " outputs=" << outputs.size() << "\n";

            auto capture = SystemAudioCapture::create();
            auto owner = std::make_shared<int>(0);
            for (int i = 0; i < 3; ++i) {
                std::atomic<int> calls{0};
                auto on_frame = [owner, &calls](auto samples) {
                    assert(samples.size() == SystemAudioFramer::kSamplesPerFrame);
                    ++calls;
                };
                assert(capture->start(AudioCaptureScope::Application, "name:sysaudio.test", std::move(on_frame)));
                for (int tick = 0; tick < 100 && calls < 2; ++tick)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                std::thread stopper([&] { capture->stop(); });
                capture->stop();
                stopper.join();
                assert(calls >= 2);
                assert(owner.use_count() == 1);
            }

            // Rapid start/stop/hot-switch output lifecycle
            for (int iter = 0; iter < 3; ++iter) {
                std::atomic<size_t> play_calls{0};
                const bool started = engine->start_output(
                    "default",
                    AudioStreamConfig{48000, 2},
                    [&](AudioPlayoutRequest req) -> size_t {
                        assert(req.sample_rate_hz == 48000);
                        assert(req.channels == 2);
                        assert(req.samples.size() == 960);
                        std::ranges::fill(req.samples, int16_t{0});
                        play_calls.fetch_add(1, std::memory_order_relaxed);
                        return 480;
                    });
                if (!outputs.empty()) {
                    assert(started);
                    assert(engine->output_running());
                    std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    assert(engine->set_output_device("default"));
                    assert(engine->output_running());
                    assert(play_calls.load(std::memory_order_relaxed) > 0);
                    assert(engine->output_stats().callbacks > 0);
                    engine->stop_output();
                    assert(!engine->output_running());
                    assert(!engine->output_on_default_device());
                } else if (started) {
                    engine->stop_output();
                }
            }

            if (!inputs.empty()) {
                std::atomic<size_t> cap_calls{0};
                const bool started = engine->start_input(
                    "default",
                    AudioStreamConfig{48000, 1},
                    [&](const AudioCaptureFrame& frame) {
                        assert(frame.sample_rate_hz == 48000);
                        assert(frame.channels == 1);
                        assert(frame.samples.size() == 480);
                        assert(frame.capture_time_ns > 0);
                        cap_calls.fetch_add(1, std::memory_order_relaxed);
                    });
                assert(started);
                assert(engine->input_running());
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                assert(engine->set_input_device("default"));
                assert(engine->input_running());
                engine->stop_input();
                assert(!engine->input_running());
            }

            if (!outputs.empty()) {
                struct Source {
                    int& copies;
                    explicit Source(int& count) : copies(count) {}
                    Source(const Source& other) : copies(other.copies) { ++copies; }
                    size_t operator()(AudioPlayoutRequest) { return 0; }
                };
                int copies = 0;
                assert(engine->start_output("default", {48000, 2}, Source(copies)));
                assert(!engine->start_output("", {0, 2}, Source(copies)));
                assert(engine->output_running());
                const int before = copies;
                // A server may reroute the reopened stream to its default sink.
                const bool switched = engine->set_output_device("sysaudio.nonexistent.sink");
                assert(engine->output_running() == switched);
                assert(copies == before);
                engine->stop_output();
            }
        } else {
            std::cout << "PulseAudio server absent/stalled; verifying graceful failure\n";
            for (int iter = 0; iter < 3; ++iter) {
                assert(!engine->start_input("", AudioStreamConfig{48000, 1}, [](const AudioCaptureFrame&) {}));
                assert(!engine->input_running());
                assert(!engine->start_output(
                    "", AudioStreamConfig{48000, 2}, [](AudioPlayoutRequest) { return size_t{0}; }));
                assert(!engine->output_running());
                assert(!engine->output_on_default_device());
                engine->stop_input();
                engine->stop_output();
            }
        }
#endif
    }

} // namespace

int main() {
    test_callback_gate();
    test_capture_ring();
    test_capture_ring_concurrent();
    test_capture_ring_concurrent_overflow();
    test_config_validation();
    test_input_framer_chunk_sizes();
    test_output_framer_chunk_sizes_and_zero_fill();
    benchmark_10ms_framing();
    test_engine_lifecycle();
    return 0;
}
