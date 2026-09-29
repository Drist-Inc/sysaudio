#pragma once

#include "audio/capture/system_audio_capture.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>

// Mixes several interleaved float streams of the capture format that arrive
// on their own schedules — one per application whose audio is shared — into
// one stream pulled at a steady rate.
//
// Each source buffers until it holds `prebuffer_frames`, so the jitter of
// its deliveries does not reach the mix, and keeps at most `max_frames`
// (the oldest are dropped) so a source whose clock runs ahead cannot build
// up delay. A source that runs dry contributes silence and buffers anew.
// Thread-safe: sources push from their own threads, one reader pulls.
class SystemAudioMixer final {
public:
    using SourceId = uint32_t;
    static constexpr size_t kChannels
        = static_cast<size_t>(SystemAudioCapture::kChannels);

    SystemAudioMixer(size_t prebuffer_frames, size_t max_frames)
        : prebuffer_samples_(prebuffer_frames * kChannels)
        , max_samples_(std::max(max_frames, prebuffer_frames) * kChannels)
    {
    }

    void push(SourceId source, const float* samples, size_t frames)
    {
        if (!samples || frames == 0) {
            return;
        }
        std::scoped_lock lock(mutex_);
        auto& buffer = sources_[source];
        buffer.samples.insert(
            buffer.samples.end(), samples, samples + frames * kChannels);
        if (buffer.samples.size() > max_samples_) {
            buffer.samples.erase(buffer.samples.begin(),
                buffer.samples.begin()
                    + static_cast<std::ptrdiff_t>(
                        buffer.samples.size() - max_samples_));
        }
        if (buffer.samples.size() >= prebuffer_samples_) {
            buffer.playing = true;
        }
    }

    void remove(SourceId source)
    {
        std::scoped_lock lock(mutex_);
        sources_.erase(source);
    }

    [[nodiscard]] size_t source_count() const
    {
        std::scoped_lock lock(mutex_);
        return sources_.size();
    }

    // Writes `frames` mixed frames to `out`, silence where no source plays.
    void pull(float* out, size_t frames)
    {
        const size_t samples = frames * kChannels;
        std::fill(out, out + samples, 0.0f);
        std::scoped_lock lock(mutex_);
        for (auto& [_, buffer] : sources_) {
            if (!buffer.playing) {
                continue;
            }
            const size_t take = std::min(samples, buffer.samples.size());
            for (size_t i = 0; i < take; ++i) {
                out[i] += buffer.samples[i];
            }
            buffer.samples.erase(buffer.samples.begin(),
                buffer.samples.begin() + static_cast<std::ptrdiff_t>(take));
            if (take < samples) {
                buffer.playing = false;
            }
        }
        for (size_t i = 0; i < samples; ++i) {
            out[i] = std::clamp(out[i], -1.0f, 1.0f);
        }
    }

private:
    struct Source {
        std::deque<float> samples;
        bool playing = false;
    };

    const size_t prebuffer_samples_;
    const size_t max_samples_;
    mutable std::mutex mutex_;
    std::unordered_map<SourceId, Source> sources_;
};
