#include "sysaudio/device.hpp"

#ifdef __ANDROID__

#include "platform.hpp"

#include <aaudio/AAudio.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
    using Clock = std::chrono::steady_clock;
    using sysaudio::AudioCaptureFrame;
    using sysaudio::AudioDeviceEngine;
    using sysaudio::AudioDeviceInfo;
    using sysaudio::AudioDeviceStats;
    using sysaudio::AudioDirection;
    using sysaudio::AudioPlayoutRequest;
    using sysaudio::AudioStreamConfig;
    using sysaudio::Pcm10msInputFramer;
    using sysaudio::Pcm10msOutputFramer;

    constexpr uint32_t kMaxDelayMs = 10000;

    bool is_default_id(std::string_view id) noexcept { return id.empty() || id == sysaudio::kDefaultAudioDeviceId; }

    int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    int32_t parse_android_device_id(std::string_view id) noexcept {
        if (is_default_id(id)) {
            return AAUDIO_UNSPECIFIED;
        }
        int32_t parsed = AAUDIO_UNSPECIFIED;
        const auto [end, ec] = std::from_chars(id.data(), id.data() + id.size(), parsed);
        if (ec != std::errc{} || end != id.data() + id.size() || parsed <= 0) {
            return AAUDIO_UNSPECIFIED;
        }
        return parsed;
    }

    uint32_t estimate_aaudio_delay_ms(AAudioStream* stream, int sample_rate_hz) noexcept {
        if (!stream || sample_rate_hz <= 0) {
            return 0;
        }
        const int32_t buffer_frames = AAudioStream_getBufferSizeInFrames(stream);
        if (buffer_frames <= 0) {
            return 0;
        }
        const uint64_t ms = (static_cast<uint64_t>(buffer_frames) * 1000) / static_cast<uint64_t>(sample_rate_hz);
        return static_cast<uint32_t>(std::min<uint64_t>(ms, kMaxDelayMs));
    }

    class AAudioDeviceEngine final : public AudioDeviceEngine {
    public:
        AAudioDeviceEngine() {
            recovery_thread_ = std::thread([this] { recovery_loop(); });
        }

        ~AAudioDeviceEngine() override {
            {
                std::lock_guard lock(recovery_mutex_);
                recovery_stop_ = true;
            }
            recovery_cv_.notify_all();
            if (recovery_thread_.joinable()) {
                recovery_thread_.join();
            }
            std::lock_guard lock(control_mutex_);
            stop_input_locked();
            stop_output_locked();
        }

        std::vector<AudioDeviceInfo> list_devices(AudioDirection direction) override {
            return {AudioDeviceInfo{
                .id = std::string(sysaudio::kDefaultAudioDeviceId),
                .name = (direction == AudioDirection::Input) ? "Default Android Microphone" : "Default Android Speaker",
                .is_default = true,
            }};
        }

        bool start_input(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) override {
            std::lock_guard lock(control_mutex_);
            return start_input_locked(device_id, config, std::move(cb));
        }

        void stop_input() override {
            std::lock_guard lock(control_mutex_);
            stop_input_locked();
        }

        bool input_running() const override { return input_running_.load(std::memory_order_acquire); }

        bool set_input_device(std::string_view device_id) override {
            std::lock_guard lock(control_mutex_);
            const std::string normalized = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_device_id_ = normalized;
            if (!input_running_.load(std::memory_order_acquire)) {
                return true;
            }
            auto saved_cb = input_callback_;
            const auto saved_cfg = input_config_;
            return start_input_locked(normalized, saved_cfg, std::move(saved_cb));
        }

        bool start_output(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) override {
            std::lock_guard lock(control_mutex_);
            return start_output_locked(device_id, config, std::move(cb));
        }

        void stop_output() override {
            std::lock_guard lock(control_mutex_);
            stop_output_locked();
        }

        bool output_running() const override { return output_running_.load(std::memory_order_acquire); }

        bool set_output_device(std::string_view device_id) override {
            std::lock_guard lock(control_mutex_);
            const std::string normalized = is_default_id(device_id) ? std::string{} : std::string(device_id);
            output_device_id_ = normalized;
            if (!output_running_.load(std::memory_order_acquire)) {
                return true;
            }
            auto saved_cb = output_callback_;
            const auto saved_cfg = output_config_;
            return start_output_locked(normalized, saved_cfg, std::move(saved_cb));
        }

        uint32_t capture_delay_ms() const override { return input_delay_ms_.load(std::memory_order_relaxed); }

        uint32_t playout_delay_ms() const override { return output_delay_ms_.load(std::memory_order_relaxed); }

        AudioDeviceStats input_stats() const override {
            return AudioDeviceStats{
                .callbacks = input_callbacks_.load(std::memory_order_relaxed),
                .frames = input_frames_.load(std::memory_order_relaxed),
                .underruns = 0,
                .overruns = input_overruns_.load(std::memory_order_relaxed),
                .delay_ms = input_delay_ms_.load(std::memory_order_relaxed),
            };
        }

        AudioDeviceStats output_stats() const override {
            return AudioDeviceStats{
                .callbacks = output_callbacks_.load(std::memory_order_relaxed),
                .frames = output_frames_.load(std::memory_order_relaxed),
                .underruns = output_underruns_.load(std::memory_order_relaxed),
                .overruns = 0,
                .delay_ms = output_delay_ms_.load(std::memory_order_relaxed),
            };
        }

        bool output_on_default_device() const override {
            return output_running_.load(std::memory_order_acquire) &&
                   output_on_default_.load(std::memory_order_acquire);
        }

        std::string backend_name() const override { return "aaudio"; }

    private:
        bool start_input_locked(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) {
            if (!cb || !config.valid()) {
                return false;
            }
            stop_input_locked();

            if (!input_framer_.configure(config)) {
                return false;
            }

            AAudioStreamBuilder* builder = nullptr;
            if (AAudio_createStreamBuilder(&builder) != AAUDIO_OK || !builder) {
                return false;
            }

            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_INPUT);
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
            AAudioStreamBuilder_setSampleRate(builder, config.sample_rate_hz);
            AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(config.channels));
            AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
#if __ANDROID_API__ >= 28
            AAudioStreamBuilder_setInputPreset(builder, AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION);
#endif
            const int32_t dev_num = parse_android_device_id(device_id);
            if (dev_num != AAUDIO_UNSPECIFIED) {
                AAudioStreamBuilder_setDeviceId(builder, dev_num);
            }
            AAudioStreamBuilder_setDataCallback(builder, &on_input_data, this);
            AAudioStreamBuilder_setErrorCallback(builder, &on_input_error, this);

            input_config_ = config;
            input_callback_ = std::move(cb);
            input_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_callbacks_.store(0, std::memory_order_relaxed);
            input_frames_.store(0, std::memory_order_relaxed);
            input_overruns_.store(0, std::memory_order_relaxed);
            input_delay_ms_.store(0, std::memory_order_relaxed);

            AAudioStream* stream = nullptr;
            const aaudio_result_t open_res = AAudioStreamBuilder_openStream(builder, &stream);
            AAudioStreamBuilder_delete(builder);
            if (open_res != AAUDIO_OK || !stream) {
                input_callback_ = nullptr;
                return false;
            }

            input_stream_ = stream;
            input_delay_ms_.store(estimate_aaudio_delay_ms(stream, config.sample_rate_hz), std::memory_order_relaxed);
            input_running_.store(true, std::memory_order_release);

            if (AAudioStream_requestStart(stream) != AAUDIO_OK) {
                stop_input_locked();
                return false;
            }
            return true;
        }

        void stop_input_locked() {
            input_running_.store(false, std::memory_order_release);
            if (input_stream_) {
                AAudioStream_requestStop(input_stream_);
                AAudioStream_close(input_stream_);
                input_stream_ = nullptr;
            }
            input_framer_.reset();
            input_callback_ = nullptr;
            input_delay_ms_.store(0, std::memory_order_relaxed);
        }

        bool start_output_locked(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) {
            if (!cb || !config.valid()) {
                return false;
            }
            stop_output_locked();

            if (!output_framer_.configure(config)) {
                return false;
            }

            AAudioStreamBuilder* builder = nullptr;
            if (AAudio_createStreamBuilder(&builder) != AAUDIO_OK || !builder) {
                return false;
            }

            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
            AAudioStreamBuilder_setSampleRate(builder, config.sample_rate_hz);
            AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(config.channels));
            AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
#if __ANDROID_API__ >= 28
            AAudioStreamBuilder_setUsage(builder, AAUDIO_USAGE_VOICE_COMMUNICATION);
            AAudioStreamBuilder_setContentType(builder, AAUDIO_CONTENT_TYPE_SPEECH);
#endif
            const int32_t dev_num = parse_android_device_id(device_id);
            if (dev_num != AAUDIO_UNSPECIFIED) {
                AAudioStreamBuilder_setDeviceId(builder, dev_num);
            }
            AAudioStreamBuilder_setDataCallback(builder, &on_output_data, this);
            AAudioStreamBuilder_setErrorCallback(builder, &on_output_error, this);

            output_config_ = config;
            output_callback_ = std::move(cb);
            output_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            output_callbacks_.store(0, std::memory_order_relaxed);
            output_frames_.store(0, std::memory_order_relaxed);
            output_underruns_.store(0, std::memory_order_relaxed);
            output_delay_ms_.store(0, std::memory_order_relaxed);
            output_on_default_.store(dev_num == AAUDIO_UNSPECIFIED, std::memory_order_release);

            AAudioStream* stream = nullptr;
            const aaudio_result_t open_res = AAudioStreamBuilder_openStream(builder, &stream);
            AAudioStreamBuilder_delete(builder);
            if (open_res != AAUDIO_OK || !stream) {
                output_callback_ = nullptr;
                output_on_default_.store(false, std::memory_order_release);
                return false;
            }

            output_stream_ = stream;
            output_delay_ms_.store(estimate_aaudio_delay_ms(stream, config.sample_rate_hz), std::memory_order_relaxed);
            output_running_.store(true, std::memory_order_release);

            if (AAudioStream_requestStart(stream) != AAUDIO_OK) {
                stop_output_locked();
                return false;
            }
            return true;
        }

        void stop_output_locked() {
            output_running_.store(false, std::memory_order_release);
            output_on_default_.store(false, std::memory_order_release);
            if (output_stream_) {
                AAudioStream_requestStop(output_stream_);
                AAudioStream_close(output_stream_);
                output_stream_ = nullptr;
            }
            output_framer_.reset();
            output_callback_ = nullptr;
            output_delay_ms_.store(0, std::memory_order_relaxed);
        }

        void recovery_loop() {
            for (;;) {
                bool recover_in = false;
                bool recover_out = false;
                {
                    std::unique_lock lock(recovery_mutex_);
                    recovery_cv_.wait(lock, [this] {
                        return recovery_stop_ || recover_input_ || recover_output_;
                    });
                    if (recovery_stop_) {
                        return;
                    }
                    recover_in = std::exchange(recover_input_, false);
                    recover_out = std::exchange(recover_output_, false);
                }

                // Brief interruptible settle delay after route disconnect.
                {
                    std::unique_lock lock(recovery_mutex_);
                    recovery_cv_.wait_for(lock, std::chrono::milliseconds(50), [this] { return recovery_stop_; });
                    if (recovery_stop_) {
                        return;
                    }
                }

                std::lock_guard lock(control_mutex_);
                if (recover_in && input_running_.load(std::memory_order_acquire) && input_callback_) {
                    auto saved_cb = input_callback_;
                    const auto saved_cfg = input_config_;
                    const std::string saved_dev = input_device_id_;
                    start_input_locked(saved_dev, saved_cfg, std::move(saved_cb));
                }
                if (recover_out && output_running_.load(std::memory_order_acquire) && output_callback_) {
                    auto saved_cb = output_callback_;
                    const auto saved_cfg = output_config_;
                    const std::string saved_dev = output_device_id_;
                    start_output_locked(saved_dev, saved_cfg, std::move(saved_cb));
                }
            }
        }

        static aaudio_data_callback_result_t
        on_input_data(AAudioStream* stream, void* user_data, void* audio_data, int32_t num_frames) {
            auto* self = static_cast<AAudioDeviceEngine*>(user_data);
            if (!self->input_running_.load(std::memory_order_acquire)) {
                return AAUDIO_CALLBACK_RESULT_STOP;
            }
            if (!audio_data || num_frames <= 0) {
                return AAUDIO_CALLBACK_RESULT_CONTINUE;
            }

            const int32_t xruns = AAudioStream_getXRunCount(stream);
            if (xruns > 0) {
                self->input_overruns_.store(static_cast<uint64_t>(xruns), std::memory_order_relaxed);
            }

            const uint32_t delay_ms = self->input_delay_ms_.load(std::memory_order_relaxed);
            const size_t frame_frames = self->input_framer_.frame_frames();
            auto emit = [self, delay_ms, frame_frames](std::span<const int16_t> pcm) {
                const AudioCaptureFrame frame{
                    .samples = pcm,
                    .sample_rate_hz = self->input_config_.sample_rate_hz,
                    .channels = self->input_config_.channels,
                    .delay_ms = delay_ms,
                    .capture_time_ns = steady_now_ns(),
                };
                self->input_callbacks_.fetch_add(1, std::memory_order_relaxed);
                self->input_frames_.fetch_add(frame_frames, std::memory_order_relaxed);
                self->input_callback_(frame);
            };

            const size_t samples = static_cast<size_t>(num_frames) * self->input_config_.channels;
            self->input_framer_.push(std::span<const int16_t>(static_cast<const int16_t*>(audio_data), samples), emit);
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }

        static void on_input_error(AAudioStream*, void* user_data, aaudio_result_t error) {
            if (error != AAUDIO_ERROR_DISCONNECTED) {
                return;
            }
            auto* self = static_cast<AAudioDeviceEngine*>(user_data);
            {
                std::lock_guard lock(self->recovery_mutex_);
                self->recover_input_ = true;
            }
            self->recovery_cv_.notify_one();
        }

        static aaudio_data_callback_result_t
        on_output_data(AAudioStream* stream, void* user_data, void* audio_data, int32_t num_frames) {
            auto* self = static_cast<AAudioDeviceEngine*>(user_data);
            if (!audio_data || num_frames <= 0) {
                return AAUDIO_CALLBACK_RESULT_CONTINUE;
            }
            const size_t samples = static_cast<size_t>(num_frames) * self->output_config_.channels;
            auto* out = static_cast<int16_t*>(audio_data);
            if (!self->output_running_.load(std::memory_order_acquire)) {
                std::fill_n(out, samples, int16_t{0});
                return AAUDIO_CALLBACK_RESULT_STOP;
            }

            const int32_t xruns = AAudioStream_getXRunCount(stream);
            if (xruns > 0) {
                self->output_underruns_.store(static_cast<uint64_t>(xruns), std::memory_order_relaxed);
            }

            auto pull_10ms = [self](std::span<int16_t> dst) -> size_t {
                return self->output_callback_(AudioPlayoutRequest{
                    .samples = dst,
                    .sample_rate_hz = self->output_config_.sample_rate_hz,
                    .channels = self->output_config_.channels,
                });
            };
            const auto res = self->output_framer_.pull(std::span<int16_t>(out, samples), pull_10ms);
            self->output_callbacks_.fetch_add(res.callbacks, std::memory_order_relaxed);
            self->output_frames_.fetch_add(res.frames_written, std::memory_order_relaxed);
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }

        static void on_output_error(AAudioStream*, void* user_data, aaudio_result_t error) {
            if (error != AAUDIO_ERROR_DISCONNECTED) {
                return;
            }
            auto* self = static_cast<AAudioDeviceEngine*>(user_data);
            {
                std::lock_guard lock(self->recovery_mutex_);
                self->recover_output_ = true;
            }
            self->recovery_cv_.notify_one();
        }

        mutable std::mutex control_mutex_;
        std::mutex recovery_mutex_;
        std::condition_variable recovery_cv_;
        std::thread recovery_thread_;
        bool recovery_stop_ = false;
        bool recover_input_ = false;
        bool recover_output_ = false;

        AAudioStream* input_stream_ = nullptr;
        AudioStreamConfig input_config_{};
        CaptureCallback input_callback_;
        std::string input_device_id_;
        Pcm10msInputFramer input_framer_;
        std::atomic<bool> input_running_{false};
        std::atomic<uint64_t> input_callbacks_{0};
        std::atomic<uint64_t> input_frames_{0};
        std::atomic<uint64_t> input_overruns_{0};
        std::atomic<uint32_t> input_delay_ms_{0};

        AAudioStream* output_stream_ = nullptr;
        AudioStreamConfig output_config_{};
        PlayoutCallback output_callback_;
        std::string output_device_id_;
        Pcm10msOutputFramer output_framer_;
        std::atomic<bool> output_running_{false};
        std::atomic<bool> output_on_default_{false};
        std::atomic<uint64_t> output_callbacks_{0};
        std::atomic<uint64_t> output_frames_{0};
        std::atomic<uint64_t> output_underruns_{0};
        std::atomic<uint32_t> output_delay_ms_{0};
    };
} // namespace

std::unique_ptr<sysaudio::AudioDeviceEngine> sysaudio::AudioDeviceEngine::create() {
    return std::make_unique<AAudioDeviceEngine>();
}

#endif
