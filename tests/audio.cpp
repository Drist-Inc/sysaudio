#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <sysaudio/capture.hpp>
#include <sysaudio/mixer.hpp>
#include <thread>

using namespace sysaudio;

int main() {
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
