#include "sysaudio/capture.hpp"

using namespace sysaudio;

void SystemAudioFramer::reset() noexcept { position_ = 0; }
