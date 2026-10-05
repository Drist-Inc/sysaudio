#include "media/audio/system/mixer.hpp"

SystemAudioMixer::SystemAudioMixer(size_t prebuffer_frames, size_t max_frames)
    : prebuffer_samples_(prebuffer_frames * driscord::media::kSystemAudioChannels)
    , max_samples_(std::max(max_frames, prebuffer_frames)
          * driscord::media::kSystemAudioChannels)
{
}

void SystemAudioMixer::push(SourceId source, const float* samples, size_t frames)
{
    if (!samples || frames == 0) {
        return;
    }
    std::scoped_lock lock(mutex_);
    const auto [found, _] = sources_.try_emplace(
        source, max_samples_, max_samples_, prebuffer_samples_);
    found->second.push(std::span<const float>(
        samples, frames * driscord::media::kSystemAudioChannels));
}

void SystemAudioMixer::remove(SourceId source)
{
    std::scoped_lock lock(mutex_);
    sources_.erase(source);
}

size_t SystemAudioMixer::source_count() const
{
    std::scoped_lock lock(mutex_);
    return sources_.size();
}

void SystemAudioMixer::pull(float* out, size_t frames)
{
    const size_t samples = frames * driscord::media::kSystemAudioChannels;
    std::fill(out, out + samples, 0.0f);
    std::scoped_lock lock(mutex_);
    for (auto& [_, buffer] : sources_) {
        float* next = out;
        buffer.pop(samples, [&next](std::span<const float> run) {
            for (const float sample : run) {
                *next++ += sample;
            }
        });
    }
}
