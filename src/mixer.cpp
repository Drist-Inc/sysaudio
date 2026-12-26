#include "sysaudio/mixer.hpp"

using namespace sysaudio;

SystemAudioMixer::SystemAudioMixer(size_t prebuffer_frames, size_t max_frames)
    : prebuffer_samples_(prebuffer_frames * sysaudio::kSystemAudioChannels)
    , max_samples_(std::max(max_frames, prebuffer_frames) * sysaudio::kSystemAudioChannels) {}

void SystemAudioMixer::push(SourceId source, const float* samples, size_t frames) {
    if (!samples || frames == 0) {
        return;
    }
    std::scoped_lock lock(mutex_);
    const auto [found, _] = sources_.try_emplace(source, max_samples_, max_samples_, prebuffer_samples_);
    found->second.push(std::span<const float>(samples, frames * sysaudio::kSystemAudioChannels));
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
            sysaudio::float_to_s16(run, out.subspan(written, run.size()));
            written += run.size();
        });
        std::ranges::fill(out.subspan(written), int16_t{0});
        return;
    }
    mixed_.assign(out.size(), 0.0f);
    for (auto& [_, buffer] : sources_) {
        float* next = mixed_.data();
        buffer.pop(out.size(), [&next](std::span<const float> run) {
            sysaudio::mix_add_f32(std::span<float>(next, run.size()), run);
            next += run.size();
        });
    }
    sysaudio::float_to_s16(mixed_, out);
}
