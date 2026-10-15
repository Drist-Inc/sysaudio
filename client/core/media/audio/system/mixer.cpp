#include "media/audio/system/mixer.hpp"
#include "media/audio/pcm.hpp"

SystemAudioMixer::SystemAudioMixer(size_t prebuffer_frames, size_t max_frames)
    : prebuffer_samples_(prebuffer_frames * driscord::media::kSystemAudioChannels)
    , max_samples_(std::max(max_frames, prebuffer_frames) * driscord::media::kSystemAudioChannels) {}

void SystemAudioMixer::push(SourceId source, const float* samples, size_t frames) {
    if (!samples || frames == 0) {
        return;
    }
    std::scoped_lock lock(mutex_);
    const auto [found, _] = sources_.try_emplace(source, max_samples_, max_samples_, prebuffer_samples_);
    found->second.push(std::span<const float>(samples, frames * driscord::media::kSystemAudioChannels));
}

void SystemAudioMixer::remove(SourceId source) {
    std::scoped_lock lock(mutex_);
    sources_.erase(source);
}

void SystemAudioMixer::pull(std::span<int16_t> out) {
    std::scoped_lock lock(mutex_);
    if (sources_.empty()) {
        std::ranges::fill(out, int16_t{0});
        return;
    }
    if (sources_.size() == 1) {
        size_t written = 0;
        sources_.begin()->second.pop(out.size(), [&out, &written](std::span<const float> run) {
            driscord::media::float_to_s16(run, out.subspan(written, run.size()));
            written += run.size();
        });
        std::ranges::fill(out.subspan(written), int16_t{0});
        return;
    }
    mixed_.assign(out.size(), 0.0f);
    for (auto& [_, buffer] : sources_) {
        float* next = mixed_.data();
        buffer.pop(out.size(), [&next](std::span<const float> run) {
            for (const float sample : run) {
                *next++ += sample;
            }
        });
    }
    driscord::media::float_to_s16(mixed_, out);
}
