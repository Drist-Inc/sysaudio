#include <sysaudio/capture.hpp>
#include <sysaudio/device.hpp>

int main() { return (sysaudio::SystemAudioCapture::create() && sysaudio::AudioDeviceEngine::create()) ? 0 : 1; }
