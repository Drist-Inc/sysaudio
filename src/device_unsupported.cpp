#include "sysaudio/device.hpp"

#include "platform.hpp"

namespace {
    class UnsupportedAudioDeviceEngine final : public sysaudio::AudioDeviceEngine {
    public:
        std::vector<sysaudio::AudioDeviceInfo> list_devices(sysaudio::AudioDirection) override { return {}; }

        bool start_input(std::string_view, sysaudio::AudioStreamConfig, CaptureCallback) override {
            LOG_WARNING() << "Native audio input is unavailable on this platform";
            return false;
        }

        void stop_input() override {}

        bool input_running() const override { return false; }

        bool set_input_device(std::string_view) override { return false; }

        bool start_output(std::string_view, sysaudio::AudioStreamConfig, PlayoutCallback) override {
            LOG_WARNING() << "Native audio output is unavailable on this platform";
            return false;
        }

        void stop_output() override {}

        bool output_running() const override { return false; }

        bool set_output_device(std::string_view) override { return false; }

        uint32_t capture_delay_ms() const override { return 0; }
        uint32_t playout_delay_ms() const override { return 0; }
        sysaudio::AudioDeviceStats input_stats() const override { return {}; }
        sysaudio::AudioDeviceStats output_stats() const override { return {}; }
        bool output_on_default_device() const override { return false; }
        std::string backend_name() const override { return "stub"; }
    };
} // namespace

std::unique_ptr<sysaudio::AudioDeviceEngine> sysaudio::AudioDeviceEngine::create() {
    return std::make_unique<UnsupportedAudioDeviceEngine>();
}
