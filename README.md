# sysaudio

Native desktop audio capture and microphone/speaker audio I/O in C++20.
No Qt or WebRTC dependency. Extracted from Driscord under the MIT license.

| Platform | Desktop Capture | Microphone / Speaker I/O |
| --- | --- | --- |
| Linux | libpulse (PulseAudio / PipeWire-Pulse) | libpulse (`pa_threaded_mainloop`) |
| Windows | WASAPI process loopback | WASAPI event-driven (`IAudioClient`) |
| macOS 13+ | ScreenCaptureKit and CoreAudio process taps | CoreAudio `HALOutput` AudioUnit |
| Android | Unsupported | NDK AAudio low-latency streams |

Use a recent macOS SDK with CoreAudio process taps or Windows SDK 10.0.20348 or later.
Windows process capture requires OS support for process loopback. Grant the host
application the required macOS recording permissions. Linux needs libpulse headers.

## Build and test

```sh
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

On x86, the PCM converter selects an AVX2 implementation once at runtime and
uses the scalar implementation on older CPUs. To build and test that fallback
path explicitly, configure a second tree with `-DSYSAUDIO_ENABLE_AVX2=OFF`.
Only the AVX2 source is compiled with AVX2 instructions.

Use `find_package(sysaudio CONFIG REQUIRED)` with the install prefix on
`CMAKE_PREFIX_PATH`, or use `add_subdirectory(sysaudio)`. Link `sysaudio::sysaudio`.
Set `SYSAUDIO_ENABLE_CAPTURE=OFF` for the mixer, framers, and stub backends.

## Device I/O (`AudioDeviceEngine`)

```cpp
#include <sysaudio/device.hpp>

auto engine = sysaudio::AudioDeviceEngine::create();
auto mics = engine->list_devices(sysaudio::AudioDirection::Input);
engine->start_input("", {48000, 1}, [](const sysaudio::AudioCaptureFrame& frame) {
    // Exact 10 ms int16 frames (480 mono samples at 48 kHz).
});
engine->start_output("", {48000, 2}, [](sysaudio::AudioPlayoutRequest req) -> size_t {
    // Fill up to 480 stereo frames (960 int16 samples); engine zero-fills any remainder.
    return 0;
});
engine->set_output_device("default"); // Hot-switches while running.
engine->stop_input();
engine->stop_output();
```

Callbacks run on audio threads with zero per-frame heap allocations and may start
before `start_input` / `start_output` returns. Do not block, throw, retain the span,
or stop/destroy the engine from inside a callback.

## Desktop Capture (`SystemAudioCapture`)

```cpp
#include <sysaudio/capture.hpp>

auto capture = sysaudio::SystemAudioCapture::create();
bool started = capture->start(sysaudio::AudioCaptureScope::Everything, "",
    [](std::span<const int16_t> pcm) {
        // Copy or consume 480 stereo frames (10 ms at 48 kHz) here.
    });
capture->stop();
```

For per-app capture, pass the scope and opaque ID returned by
`sysaudio::SystemAudioCapture::list_targets()`. Process IDs are decimal strings.
macOS may match a whole application for a process. A failed selection never requests
a fallback to whole-desktop capture. EchoReference is for local echo cancellation
and can include your own playback. An empty span signals an echo route change.
