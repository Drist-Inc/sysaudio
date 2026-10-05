#pragma once

#include "media/audio/format.hpp"
#include "media/audio/primed_ring.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>

class SystemAudioMixer final {
public:
    using SourceId = uint32_t;

    SystemAudioMixer(size_t prebuffer_frames, size_t max_frames);

    void push(SourceId source, const float* samples, size_t frames);

    void remove(SourceId source);

    [[nodiscard]] size_t source_count() const;

    void pull(float* out, size_t frames);

private:
    const size_t prebuffer_samples_;
    const size_t max_samples_;
    mutable std::mutex mutex_;
    std::unordered_map<SourceId, driscord::media::PrimedRing<float>> sources_;
};
