#include <sysaudio/capture.hpp>
int main() { return sysaudio::SystemAudioCapture::create() ? 0 : 1; }
