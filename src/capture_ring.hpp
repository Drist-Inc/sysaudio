#pragma once

#include "sysaudio/pcm.hpp"
#include "platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <span>

namespace sysaudio::detail {
    // One PulseAudio producer and one mixer consumer. Positions count samples across wraps.
    class CaptureRing final {
    public:
        void push(std::span<const float> samples) noexcept {
            const uint64_t end = published_.load(std::memory_order_relaxed) + samples.size();
            samples = samples.last(std::min(samples.size(), data_.size()));
            // Invalidate old positions before any replacement sample becomes visible.
            if (end > data_.size())
                oldest_.store(end - data_.size(), std::memory_order_relaxed);
            size_t pos = (end - samples.size()) % data_.size();
            for (float sample : samples) {
                data_[pos].store(sample, std::memory_order_release);
                if (++pos == data_.size())
                    pos = 0;
            }
            published_.store(end, std::memory_order_release);
        }

        void mix(std::span<float> out) noexcept {
            const uint64_t end = published_.load(std::memory_order_acquire);
            head_ = std::max(head_, oldest_.load(std::memory_order_relaxed));
            if (head_ >= end) {
                primed_ = false;
                return;
            }
            const size_t ready = end - head_;
            if (!primed_ && ready < kSystemPrebufferFrames * kSystemAudioChannels)
                return;
            primed_ = ready >= out.size();
            out = out.first(std::min(ready, out.size()));
            std::array<float, kFramesPer10ms * kSystemAudioChannels> block;
            size_t pos = head_ % data_.size();
            while (!out.empty()) {
                const size_t count = std::min(out.size(), block.size());
                for (size_t i = 0; i < count; ++i) {
                    block[i] = data_[pos].load(std::memory_order_acquire);
                    if (++pos == data_.size())
                        pos = 0;
                }
                // A concurrent overwrite invalidates this copy. Never mix a torn block.
                if (head_ < oldest_.load(std::memory_order_relaxed))
                    return;
                mix_add_f32(out.first(count), std::span(block).first(count));
                head_ += count;
                out = out.subspan(count);
            }
        }

    private:
        static_assert(std::atomic<float>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free);
        std::array<std::atomic<float>, kSystemMaxBufferedFrames * kSystemAudioChannels> data_{};
        std::atomic<uint64_t> oldest_{0};
        std::atomic<uint64_t> published_{0};
        uint64_t head_ = 0;
        bool primed_ = false;
    };
} // namespace sysaudio::detail
