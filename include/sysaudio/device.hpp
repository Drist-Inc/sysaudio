#pragma once
#include "sysaudio/pcm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sysaudio {

    enum class AudioDirection
    {
        Input,
        Output,
    };

    struct AudioDeviceInfo {
        std::string id;
        std::string name;
        bool is_default = false;
    };

    struct AudioStreamConfig {
        int sample_rate_hz = kSampleRateHz;
        size_t channels = 1;

        [[nodiscard]] constexpr size_t frames_per_10ms() const noexcept {
            return sample_rate_hz > 0 ? static_cast<size_t>(sample_rate_hz) / 100 : 0;
        }

        [[nodiscard]] constexpr size_t samples_per_10ms() const noexcept { return frames_per_10ms() * channels; }

        [[nodiscard]] constexpr bool valid() const noexcept {
            return sample_rate_hz >= 8000 && sample_rate_hz <= 384000 && (sample_rate_hz % 100) == 0 && channels >= 1 &&
                   channels <= 8;
        }
    };

    struct AudioCaptureFrame {
        std::span<const int16_t> samples;
        int sample_rate_hz = kSampleRateHz;
        size_t channels = 1;
        uint32_t delay_ms = 0;
        int64_t capture_time_ns = 0;
    };

    struct AudioPlayoutRequest {
        std::span<int16_t> samples;
        int sample_rate_hz = kSampleRateHz;
        size_t channels = 2;
    };

    struct AudioDeviceStats {
        uint64_t callbacks = 0;
        uint64_t frames = 0;
        uint64_t underruns = 0;
        uint64_t overruns = 0;
        uint32_t delay_ms = 0;
    };

    // Frames arbitrary interleaved int16 capture chunks into exact 10 ms frames.
    // Allocates once in configure(); steady-state push() performs zero heap allocations.
    class Pcm10msInputFramer final {
    public:
        bool configure(AudioStreamConfig config) {
            if (!config.valid()) {
                frame_frames_ = 0;
                channels_ = 0;
                frame_samples_ = 0;
                buffered_samples_ = 0;
                staging_.clear();
                return false;
            }
            frame_frames_ = config.frames_per_10ms();
            channels_ = config.channels;
            frame_samples_ = config.samples_per_10ms();
            staging_.assign(frame_samples_, int16_t{0});
            buffered_samples_ = 0;
            return true;
        }

        void reset() noexcept { buffered_samples_ = 0; }

        template<typename Sink>
        size_t push(std::span<const int16_t> samples, Sink&& sink) {
            if (frame_samples_ == 0 || samples.empty()) {
                return 0;
            }
            const size_t usable = (samples.size() / channels_) * channels_;
            samples = samples.first(usable);
            size_t emitted = 0;
            while (!samples.empty()) {
                if (buffered_samples_ == 0 && samples.size() >= frame_samples_) {
                    sink(samples.first(frame_samples_));
                    samples = samples.subspan(frame_samples_);
                    ++emitted;
                    continue;
                }
                const size_t take = std::min(samples.size(), frame_samples_ - buffered_samples_);
                std::ranges::copy(samples.first(take), staging_.begin() + static_cast<std::ptrdiff_t>(buffered_samples_));
                buffered_samples_ += take;
                samples = samples.subspan(take);
                if (buffered_samples_ == frame_samples_) {
                    sink(std::span<const int16_t>(staging_));
                    buffered_samples_ = 0;
                    ++emitted;
                }
            }
            return emitted;
        }

        template<typename Sink>
        size_t push_silence(size_t frames, Sink&& sink) {
            if (frame_samples_ == 0 || frames == 0) {
                return 0;
            }
            size_t remaining = frames * channels_;
            size_t emitted = 0;
            while (remaining > 0) {
                const size_t take = std::min(remaining, frame_samples_ - buffered_samples_);
                std::fill_n(staging_.begin() + static_cast<std::ptrdiff_t>(buffered_samples_), take, int16_t{0});
                buffered_samples_ += take;
                remaining -= take;
                if (buffered_samples_ == frame_samples_) {
                    sink(std::span<const int16_t>(staging_));
                    buffered_samples_ = 0;
                    ++emitted;
                }
            }
            return emitted;
        }

        [[nodiscard]] size_t frame_frames() const noexcept { return frame_frames_; }
        [[nodiscard]] size_t frame_samples() const noexcept { return frame_samples_; }
        [[nodiscard]] size_t channels() const noexcept { return channels_; }
        [[nodiscard]] size_t buffered_frames() const noexcept {
            return channels_ > 0 ? buffered_samples_ / channels_ : 0;
        }

    private:
        std::vector<int16_t> staging_;
        size_t frame_frames_ = 0;
        size_t channels_ = 0;
        size_t frame_samples_ = 0;
        size_t buffered_samples_ = 0;
    };

    // Pulls exact 10 ms interleaved int16 playout frames to satisfy arbitrary OS render buffer sizes.
    // Allocates once in configure(); steady-state pull() performs zero heap allocations.
    class Pcm10msOutputFramer final {
    public:
        struct PullResult {
            size_t callbacks = 0;
            size_t frames_written = 0;
            size_t short_fills = 0;
        };

        bool configure(AudioStreamConfig config) {
            if (!config.valid()) {
                frame_frames_ = 0;
                channels_ = 0;
                frame_samples_ = 0;
                read_pos_ = 0;
                avail_samples_ = 0;
                staging_.clear();
                return false;
            }
            frame_frames_ = config.frames_per_10ms();
            channels_ = config.channels;
            frame_samples_ = config.samples_per_10ms();
            staging_.assign(frame_samples_, int16_t{0});
            read_pos_ = 0;
            avail_samples_ = 0;
            return true;
        }

        void reset() noexcept {
            read_pos_ = 0;
            avail_samples_ = 0;
        }

        template<typename Source>
        PullResult pull(std::span<int16_t> out, Source&& source) {
            PullResult result{};
            if (frame_samples_ == 0 || out.empty()) {
                std::ranges::fill(out, int16_t{0});
                return result;
            }
            const size_t usable = (out.size() / channels_) * channels_;
            if (usable < out.size()) {
                std::ranges::fill(out.subspan(usable), int16_t{0});
                out = out.first(usable);
            }
            const size_t total_frames = out.size() / channels_;
            auto invoke_source = [&](std::span<int16_t> dst) {
                const size_t written = std::min(source(dst), frame_frames_);
                ++result.callbacks;
                if (written < frame_frames_) {
                    std::ranges::fill(dst.subspan(written * channels_), int16_t{0});
                    ++result.short_fills;
                }
            };

            if (read_pos_ < avail_samples_) {
                const size_t take = std::min(out.size(), avail_samples_ - read_pos_);
                std::copy_n(staging_.begin() + static_cast<std::ptrdiff_t>(read_pos_), take, out.begin());
                read_pos_ += take;
                if (read_pos_ == avail_samples_) {
                    read_pos_ = 0;
                    avail_samples_ = 0;
                }
                out = out.subspan(take);
            }

            while (out.size() >= frame_samples_) {
                invoke_source(out.first(frame_samples_));
                out = out.subspan(frame_samples_);
            }

            if (!out.empty()) {
                invoke_source(std::span<int16_t>(staging_));
                std::copy_n(staging_.begin(), out.size(), out.begin());
                read_pos_ = out.size();
                avail_samples_ = frame_samples_;
            }

            result.frames_written = total_frames;
            return result;
        }

        [[nodiscard]] size_t frame_frames() const noexcept { return frame_frames_; }
        [[nodiscard]] size_t frame_samples() const noexcept { return frame_samples_; }
        [[nodiscard]] size_t channels() const noexcept { return channels_; }
        [[nodiscard]] size_t buffered_frames() const noexcept {
            return channels_ > 0 ? (avail_samples_ - read_pos_) / channels_ : 0;
        }

    private:
        std::vector<int16_t> staging_;
        size_t frame_frames_ = 0;
        size_t channels_ = 0;
        size_t frame_samples_ = 0;
        size_t read_pos_ = 0;
        size_t avail_samples_ = 0;
    };

    class AudioDeviceEngine {
    public:
        using CaptureCallback = std::function<void(const AudioCaptureFrame&)>;
        using PlayoutCallback = std::function<size_t(AudioPlayoutRequest)>;

        static std::unique_ptr<AudioDeviceEngine> create();

        virtual ~AudioDeviceEngine() = default;

        virtual std::vector<AudioDeviceInfo> list_devices(AudioDirection direction) = 0;

        virtual bool start_input(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) = 0;
        virtual void stop_input() = 0;
        [[nodiscard]] virtual bool input_running() const = 0;
        virtual bool set_input_device(std::string_view device_id) = 0;

        virtual bool start_output(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) = 0;
        virtual void stop_output() = 0;
        [[nodiscard]] virtual bool output_running() const = 0;
        virtual bool set_output_device(std::string_view device_id) = 0;

        [[nodiscard]] virtual uint32_t capture_delay_ms() const = 0;
        [[nodiscard]] virtual uint32_t playout_delay_ms() const = 0;
        [[nodiscard]] virtual AudioDeviceStats input_stats() const = 0;
        [[nodiscard]] virtual AudioDeviceStats output_stats() const = 0;
        [[nodiscard]] virtual bool output_on_default_device() const = 0;
        [[nodiscard]] virtual std::string backend_name() const = 0;
    };

} // namespace sysaudio
