# sysaudio

Capture desktop or application playback as interleaved stereo PCM in C++20.
No Qt or WebRTC dependency. Extracted from Driscord under the MIT license.

| Platform | Backend | Selection |
| --- | --- | --- |
| Linux | libpulse, including PipeWire's PulseAudio server | All other streams, process tree, application or sink |
| Windows | WASAPI process loopback | Other process trees or one process tree |
| macOS 13+ | ScreenCaptureKit and CoreAudio process taps | System, process or application |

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
Set `SYSAUDIO_ENABLE_CAPTURE=OFF` for the mixer and framer with an unavailable capture backend.

## Capture

```cpp
#include <sysaudio/capture.hpp>

auto capture = sysaudio::SystemAudioCapture::create();
bool started = capture->start(sysaudio::AudioCaptureScope::Everything, "",
    [](std::span<const int16_t> pcm) {
        // Copy or consume 480 stereo frames (10 ms at 48 kHz) here.
    });
// Keep capture alive while recording.
capture->stop();
```

For per-app capture, pass the scope and opaque ID returned by
`sysaudio::SystemAudioCapture::list_targets()`. Process IDs are decimal strings.
macOS may match a whole application for a process. A failed selection never requests
a fallback to whole-desktop capture. EchoReference is for local echo cancellation
and can include your own playback. An empty span signals an echo route change.

Serialize start and stop on the same thread. Stop before changing targets.
Callbacks run on audio threads and may start before start returns. Do not block,
throw, retain the span, or stop or destroy the capture object from a callback.
