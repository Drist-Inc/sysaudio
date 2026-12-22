#pragma once
#include "sysaudio/pcm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sysaudio {
    enum class AudioCaptureScope
    {
        Everything,
        Process,
        Application,
        Device,
        EchoReference,
    };

    struct AudioCaptureTarget {
        AudioCaptureScope scope = AudioCaptureScope::Everything;
        std::string id;
        std::string name;
    };

    class SystemAudioCapture {
    public:
        using AudioCallback = std::function<void(std::span<const int16_t> frame)>;

        static std::unique_ptr<SystemAudioCapture> create();

        static std::vector<AudioCaptureTarget> list_targets();

        virtual ~SystemAudioCapture() = default;
        virtual bool start(AudioCaptureScope scope, const std::string& id, AudioCallback cb) = 0;
        [[nodiscard]] virtual bool own_audio_excluded() const = 0;
        virtual void stop() = 0;
    };

#if defined(__linux__) && !defined(__ANDROID__) && !defined(SYSAUDIO_STUB)
    enum class PulseServerState
    {
        Ready,
        Absent,
        Stalled,
    };

    PulseServerState probe_pulse_server(std::chrono::milliseconds timeout);
    [[nodiscard]] bool pulse_playout_on_default_sink();
#endif

    class SystemAudioFramer final {
    public:
        static constexpr size_t kChannels = sysaudio::kSystemAudioChannels;
        static constexpr size_t kSamplesPerFrame = sysaudio::kFramesPer10ms * kChannels;
        using Channels = std::array<const float*, kChannels>;

        template<typename Sink>
        void push(const float* samples, size_t frames, size_t channels, Sink&& sink) {
            if (!samples || channels != kChannels) {
                return;
            }
            fill(
                frames,
                [samples](std::span<int16_t> out, size_t done) {
                    sysaudio::float_to_s16(std::span<const float>(samples + done * kChannels, out.size()), out);
                },
                sink);
        }

        template<typename Sink>
        void push(const Channels& channels, size_t stride, size_t frames, Sink&& sink) {
            if (!stride || !channels[0] || !channels[1])
                return;
            fill(
                frames,
                [&channels, stride](std::span<int16_t> out, size_t done) {
                    sysaudio::float_to_s16(channels, stride, done, out);
                },
                sink);
        }

        template<typename Sink>
        void push_silence(size_t frames, Sink&& sink) {
            fill(frames, [](std::span<int16_t> out, size_t) { std::ranges::fill(out, int16_t{0}); }, sink);
        }

        void reset() noexcept;

    private:
        template<typename Write, typename Sink>
        void fill(size_t frames, const Write& write, Sink& sink) {
            for (size_t done = 0; done < frames;) {
                const size_t take = std::min(frames - done, sysaudio::kFramesPer10ms - position_);
                write(std::span<int16_t>(frame_).subspan(position_ * kChannels, take * kChannels), done);
                done += take;
                position_ += take;
                if (position_ == sysaudio::kFramesPer10ms) {
                    sink(std::span<const int16_t>(frame_));
                    position_ = 0;
                }
            }
        }

        std::array<int16_t, kSamplesPerFrame> frame_{};
        size_t position_ = 0;
    };

} // namespace sysaudio
