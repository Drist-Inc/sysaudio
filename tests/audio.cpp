#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <sysaudio/capture.hpp>
#include <sysaudio/mixer.hpp>
#include <thread>

using namespace sysaudio;

static void test_float_to_s16() {
    constexpr int batch = 256;
    for (int base = INT16_MIN; base <= INT16_MAX; base += batch) {
        float samples[3 * batch];
        for (int i = 0; i < batch; ++i) {
            const float half = (base + i + 0.5f) / 32768.f;
            samples[3 * i] = std::nextafter(half, -INFINITY);
            samples[3 * i + 1] = half;
            samples[3 * i + 2] = std::nextafter(half, INFINITY);
        }

        int16_t pcm[3 * batch]{};
        float_to_s16(samples, pcm);
        for (int i = 0; i < 3 * batch; ++i)
            assert(pcm[i] == std::round(std::clamp(samples[i] * 32768.f, -32768.f, 32767.f)));

        const float* channels[] = {samples, samples + 1};
        int16_t interleaved[3 * batch]{};
        float_to_s16(channels, 2, 0, interleaved);
        assert(std::ranges::equal(pcm, interleaved));
    }

    const float limits[] = {NAN, -NAN, INFINITY, -INFINITY, 2.f, -2.f, 1.f};
    int16_t pcm[] = {7, 7, 7, 7, 7, 7, 7};
    float_to_s16(limits, std::span(pcm).first(6));
    assert(pcm[0] == 0 && pcm[1] == 0 && pcm[2] == 32767 && pcm[3] == -32768);
    assert(pcm[4] == 32767 && pcm[5] == -32768 && pcm[6] == 7);

    const float short_input[] = {std::numeric_limits<float>::signaling_NaN(), -1.f};
    int16_t longer[] = {7, 7, 7};
    float_to_s16(short_input, longer);
    assert(longer[0] == 0 && longer[1] == -32768 && longer[2] == 7);

    const float* channels[] = {limits, limits + 1};
    int16_t partial[] = {7, 7, 7};
    float_to_s16(channels, 2, 1, partial);
    assert(partial[0] == 32767 && partial[1] == -32768 && partial[2] == 7);
}

int main() {
    test_float_to_s16();

    SystemAudioFramer framer;
    int calls = 0;
    auto sink = [&](std::span<const int16_t> pcm) {
        ++calls;
        assert(pcm.size() == 960 && pcm[0] == -32768 && pcm[1] == 32767);
        assert(pcm[2] == 0 && pcm[3] == -1 && pcm.back() == 0);
    };
    framer.push_silence(479, sink);
    framer.reset();
    framer.push(SystemAudioFramer::Channels{}, 1, 480, sink);
    const float samples[] = {-2, 1, NAN, -0.5f / 32768};
    framer.push({samples, samples + 1}, 2, 2, sink);
    framer.push_silence(478, sink);
    assert(calls == 1);

    SystemAudioMixer mixer(2, 3);
    int16_t pcm[4]{};
    const float loud[] = {1, -1, 1, -1};
    mixer.push(1, loud, 1);
    mixer.pull(pcm);
    assert(pcm[0] == 0);
    mixer.push(1, loud, 1);
    mixer.push(2, loud, 2);
    mixer.pull(pcm);
    assert(pcm[0] == 32767 && pcm[3] == -32768);
    const float extra[] = {1, 1, .25f, .5f, .25f, .5f, .25f, .5f};
    mixer.push(1, extra, 4);
    mixer.remove(2);
    mixer.pull(pcm);
    assert(pcm[0] == 8192 && pcm[1] == 16384);
    std::thread producer([&] {
        for (int i = 0; i < 1000; ++i) mixer.push(3, loud, 2);
    });
    for (int i = 0; i < 1000; ++i) {
        mixer.pull(pcm);
        mixer.remove(3);
    }
    producer.join();
    auto capture = SystemAudioCapture::create();
    assert(capture && !capture->start(AudioCaptureScope::Everything, "", {}));
#ifdef SYSAUDIO_STUB
    assert(!capture->start(AudioCaptureScope::Everything, "", sink));
#endif
    capture->stop();
}
