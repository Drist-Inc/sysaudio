#include "media/audio/system/capture.hpp"

void SystemAudioFramer::reset() noexcept
{
    position_ = 0;
}
