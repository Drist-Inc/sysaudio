#include "sysaudio/capture.hpp"

using namespace sysaudio;
#include "platform.hpp"

namespace {
    class UnsupportedSystemAudioCapture final : public SystemAudioCapture {
    public:
        bool start(AudioCaptureScope, const std::string&, AudioCallback) override {
            LOG_WARNING() << "System audio sharing is unavailable on this platform";
            return false;
        }

        bool own_audio_excluded() const override { return false; }

        void stop() override {}
    };
} // namespace

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create() {
    return std::make_unique<UnsupportedSystemAudioCapture>();
}

std::vector<AudioCaptureTarget> SystemAudioCapture::list_targets() { return {}; }
