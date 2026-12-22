#pragma once
#include "sysaudio/pcm.hpp"

#include "sysaudio/primed_ring.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace sysaudio {
    class SystemAudioMixer final {
    public:
        using SourceId = uint32_t;

        SystemAudioMixer(size_t prebuffer_frames, size_t max_frames);

        void push(SourceId source, const float* samples, size_t frames);

        void remove(SourceId source);

        void pull(std::span<int16_t> out);

    private:
        const size_t prebuffer_samples_;
        const size_t max_samples_;
        mutable std::mutex mutex_;
        std::unordered_map<SourceId, sysaudio::PrimedRing<float>> sources_;
        std::vector<float> mixed_;
    };

} // namespace sysaudio
