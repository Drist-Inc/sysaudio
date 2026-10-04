#pragma once

#include "media/audio/format.hpp"
#include "media/audio/pcm.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

struct AudioCaptureTarget {
    std::string id;
    std::string name;
};

class SystemAudioCapture {
public:
    using AudioCallback = std::function<
        void(const float* samples, size_t frame_count, size_t channels)>;

    static std::unique_ptr<SystemAudioCapture> create();
    static bool available();

    static std::vector<AudioCaptureTarget> list_sinks();

    virtual ~SystemAudioCapture() = default;
    virtual bool start(const std::string& target_id, AudioCallback cb) = 0;
    virtual void stop() = 0;
    virtual bool running() const = 0;
};

class SystemAudioFramer final {
public:
    static constexpr size_t kSamplesPerFrame
        = driscord::media::kFramesPer10ms * driscord::media::kSystemAudioChannels;

    template <typename Sink>
    void push(const float* samples, size_t frames, size_t channels, Sink&& sink)
    {
        if (!samples || channels != driscord::media::kSystemAudioChannels) {
            return;
        }
        std::span<const float> in(samples, frames * channels);
        while (!in.empty()) {
            const size_t take = std::min(in.size(), kSamplesPerFrame - position_);
            driscord::media::float_to_s16(in.first(take),
                std::span<int16_t>(frame_).subspan(position_, take));
            position_ += take;
            in = in.subspan(take);
            if (position_ == kSamplesPerFrame) {
                sink(std::span<const int16_t>(frame_));
                position_ = 0;
            }
        }
    }

    void reset() noexcept { position_ = 0; }

private:
    std::array<int16_t, kSamplesPerFrame> frame_ { };
    size_t position_ = 0;
};
