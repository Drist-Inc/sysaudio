#include "sysaudio/device.hpp"

#if defined(__linux__) && !defined(__ANDROID__)

#include "platform.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <pulse/error.h>
#include <pulse/pulseaudio.h>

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

    uint32_t clamp_latency_ms(pa_usec_t usec, int negative) noexcept {
        if (negative) {
            return 0;
        }
        return static_cast<uint32_t>(std::min<uint64_t>(usec / 1000, kMaxDelayMs));
    }

    struct PaMainloopLock {
        pa_threaded_mainloop* loop = nullptr;

        explicit PaMainloopLock(pa_threaded_mainloop* ml) noexcept
            : loop(ml) {
            if (loop) {
                pa_threaded_mainloop_lock(loop);
            }
        }

        ~PaMainloopLock() noexcept {
            if (loop) {
                pa_threaded_mainloop_unlock(loop);
            }
        }

        PaMainloopLock(const PaMainloopLock&) = delete;
        PaMainloopLock& operator=(const PaMainloopLock&) = delete;
    };

    // Bounded timer installed on a locked pa_threaded_mainloop.
    // Must be declared after PaMainloopLock in the same scope so it is freed before unlocking.
    struct PaTimeoutGuard {
        pa_threaded_mainloop* loop = nullptr;
        pa_time_event* timer = nullptr;
        bool timed_out = false;

        PaTimeoutGuard(pa_threaded_mainloop* ml, pa_context* ctx, std::chrono::milliseconds timeout)
            : loop(ml) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(timeout).count();
            timer = pa_context_rttime_new(ctx, pa_rtclock_now() + static_cast<pa_usec_t>(us), &on_timeout, this);
        }

        ~PaTimeoutGuard() {
            if (timer && loop) {
                pa_threaded_mainloop_get_api(loop)->time_free(timer);
            }
        }

        PaTimeoutGuard(const PaTimeoutGuard&) = delete;
        PaTimeoutGuard& operator=(const PaTimeoutGuard&) = delete;

        static void on_timeout(pa_mainloop_api*, pa_time_event*, const timeval*, void* data) {
            auto* self = static_cast<PaTimeoutGuard*>(data);
            self->timed_out = true;
            pa_threaded_mainloop_signal(self->loop, 0);
        }
    };

    class PulseAudioDeviceEngine final : public AudioDeviceEngine {
    public:
        ~PulseAudioDeviceEngine() override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "PulseAudioDeviceEngine destroyed from PulseAudio callback thread";
                return;
            }
            stop_input_locked();
            stop_output_locked();
            disconnect_locked();
        }

        std::vector<AudioDeviceInfo> list_devices(AudioDirection direction) override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread() || !ensure_connected_locked()) {
                return {};
            }

            PaMainloopLock ml_lock(loop_);
            PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
            if (!guard.timer) {
                return {};
            }

            refresh_server_info_ml_locked(guard);

            struct EnumState {
                pa_threaded_mainloop* loop = nullptr;
                std::string default_name;
                std::vector<AudioDeviceInfo> devices;
            };

            EnumState state{
                .loop = loop_,
                .default_name = (direction == AudioDirection::Input) ? default_source_name_ : default_sink_name_,
                .devices = {},
            };

            if (direction == AudioDirection::Input) {
                auto on_source = [](pa_context*, const pa_source_info* info, int eol, void* data) {
                    auto* s = static_cast<EnumState*>(data);
                    if (eol != 0) {
                        pa_threaded_mainloop_signal(s->loop, 0);
                        return;
                    }
                    if (!info || info->monitor_of_sink != PA_INVALID_INDEX || !info->name) {
                        return;
                    }
                    std::string id = info->name;
                    std::string name = (info->description && info->description[0] != '\0') ? info->description : id;
                    const bool is_def = !s->default_name.empty() && id == s->default_name;
                    s->devices.push_back(AudioDeviceInfo{
                        .id = std::move(id),
                        .name = std::move(name),
                        .is_default = is_def,
                    });
                };
                wait_operation_ml_locked(pa_context_get_source_info_list(context_, on_source, &state), guard);
            } else {
                auto on_sink = [](pa_context*, const pa_sink_info* info, int eol, void* data) {
                    auto* s = static_cast<EnumState*>(data);
                    if (eol != 0) {
                        pa_threaded_mainloop_signal(s->loop, 0);
                        return;
                    }
                    if (!info || !info->name) {
                        return;
                    }
                    std::string id = info->name;
                    std::string name = (info->description && info->description[0] != '\0') ? info->description : id;
                    const bool is_def = !s->default_name.empty() && id == s->default_name;
                    s->devices.push_back(AudioDeviceInfo{
                        .id = std::move(id),
                        .name = std::move(name),
                        .is_default = is_def,
                    });
                };
                wait_operation_ml_locked(pa_context_get_sink_info_list(context_, on_sink, &state), guard);
            }

            return state.devices;
        }

        bool start_input(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "start_input called from PulseAudio callback thread";
                return false;
            }
            if (!cb || !config.valid()) {
                return false;
            }
            stop_input_locked();
            return start_input_locked(device_id, config, std::move(cb));
        }

        void stop_input() override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "stop_input called from PulseAudio callback thread";
                return;
            }
            stop_input_locked();
        }

        bool input_running() const override { return input_running_.load(std::memory_order_acquire); }

        bool set_input_device(std::string_view device_id) override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "set_input_device called from PulseAudio callback thread";
                return false;
            }
            const std::string normalized = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_device_id_ = normalized;
            if (!input_stream_) {
                return true;
            }

            bool moved = false;
            {
                PaMainloopLock ml_lock(loop_);
                PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
                if (guard.timer && input_stream_ && pa_stream_get_state(input_stream_) == PA_STREAM_READY) {
                    std::string target = normalized;
                    if (target.empty()) {
                        refresh_server_info_ml_locked(guard);
                        target = default_source_name_;
                    }
                    const uint32_t stream_idx = pa_stream_get_index(input_stream_);
                    if (!target.empty() && stream_idx != PA_INVALID_INDEX) {
                        moved = move_source_output_ml_locked(stream_idx, target, guard) &&
                                pa_stream_get_state(input_stream_) == PA_STREAM_READY;
                    }
                }
            }
            if (moved) {
                return true;
            }

            // Drain the audio thread before moving a potentially mutable callback.
            auto saved_cb = stop_input_locked();
            return start_input_locked(normalized, input_config_, std::move(saved_cb));
        }

        bool start_output(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "start_output called from PulseAudio callback thread";
                return false;
            }
            if (!cb || !config.valid()) {
                return false;
            }
            stop_output_locked();
            return start_output_locked(device_id, config, std::move(cb));
        }

        void stop_output() override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "stop_output called from PulseAudio callback thread";
                return;
            }
            stop_output_locked();
        }

        bool output_running() const override { return output_running_.load(std::memory_order_acquire); }

        bool set_output_device(std::string_view device_id) override {
            std::lock_guard lock(control_mutex_);
            if (in_mainloop_thread()) {
                LOG_ERROR() << "set_output_device called from PulseAudio callback thread";
                return false;
            }
            const std::string normalized = is_default_id(device_id) ? std::string{} : std::string(device_id);
            output_device_id_ = normalized;
            if (!output_stream_) {
                return true;
            }

            bool moved = false;
            {
                PaMainloopLock ml_lock(loop_);
                PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
                if (guard.timer && output_stream_ && pa_stream_get_state(output_stream_) == PA_STREAM_READY) {
                    refresh_server_info_ml_locked(guard);
                    std::string target = normalized.empty() ? default_sink_name_ : normalized;
                    const uint32_t stream_idx = pa_stream_get_index(output_stream_);
                    if (!target.empty() && stream_idx != PA_INVALID_INDEX) {
                        moved = move_sink_input_ml_locked(stream_idx, target, guard) &&
                                pa_stream_get_state(output_stream_) == PA_STREAM_READY;
                        if (moved) {
                            output_on_default_.store(!default_sink_name_.empty() && target == default_sink_name_,
                                                     std::memory_order_release);
                        }
                    }
                }
            }
            if (moved) {
                return true;
            }

            auto saved_cb = stop_output_locked();
            return start_output_locked(normalized, output_config_, std::move(saved_cb));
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

        std::string backend_name() const override { return "pulseaudio"; }

    private:
        bool in_mainloop_thread() const noexcept {
            return loop_ != nullptr && pa_threaded_mainloop_in_thread(loop_) != 0;
        }

        bool ensure_connected_locked() {
            if (loop_ && context_) {
                PaMainloopLock ml_lock(loop_);
                if (pa_context_get_state(context_) == PA_CONTEXT_READY) {
                    return true;
                }
            }
            stop_input_locked();
            stop_output_locked();
            disconnect_locked();

            loop_ = pa_threaded_mainloop_new();
            if (!loop_) {
                LOG_ERROR() << "pa_threaded_mainloop_new failed";
                return false;
            }
            context_ = pa_context_new(pa_threaded_mainloop_get_api(loop_), "sysaudio-device");
            if (!context_) {
                LOG_ERROR() << "pa_context_new failed";
                disconnect_locked();
                return false;
            }
            pa_context_set_state_callback(context_, &on_context_state, this);
            if (pa_context_connect(context_, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0 ||
                pa_threaded_mainloop_start(loop_) < 0) {
                LOG_ERROR() << "pa_context_connect failed: " << pa_strerror(pa_context_errno(context_));
                disconnect_locked();
                return false;
            }
            loop_started_ = true;

            bool ready = false;
            {
                PaMainloopLock ml_lock(loop_);
                PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
                if (guard.timer) {
                    for (;;) {
                        if (guard.timed_out) {
                            LOG_WARNING() << "PulseAudio device connection timed out";
                            break;
                        }
                        const auto state = pa_context_get_state(context_);
                        if (state == PA_CONTEXT_READY) {
                            ready = true;
                            break;
                        }
                        if (!PA_CONTEXT_IS_GOOD(state)) {
                            LOG_ERROR() << "PulseAudio context failed: " << pa_strerror(pa_context_errno(context_));
                            break;
                        }
                        pa_threaded_mainloop_wait(loop_);
                    }
                }
                if (ready) {
                    pa_context_set_subscribe_callback(context_, &on_subscription, this);
                    unref_op(pa_context_subscribe(context_, PA_SUBSCRIPTION_MASK_SERVER, nullptr, nullptr));
                    refresh_server_info_ml_locked(guard);
                }
            }

            if (!ready) {
                disconnect_locked();
                return false;
            }
            return true;
        }

        void disconnect_locked() {
            if (loop_ && loop_started_) {
                pa_threaded_mainloop_lock(loop_);
            }
            if (context_) {
                pa_context_set_subscribe_callback(context_, nullptr, nullptr);
                pa_context_set_state_callback(context_, nullptr, nullptr);
                pa_context_disconnect(context_);
                pa_context_unref(context_);
                context_ = nullptr;
            }
            if (loop_) {
                if (loop_started_) {
                    pa_threaded_mainloop_unlock(loop_);
                    pa_threaded_mainloop_stop(loop_);
                    loop_started_ = false;
                }
                pa_threaded_mainloop_free(loop_);
                loop_ = nullptr;
            }
            default_sink_name_.clear();
            default_source_name_.clear();
            output_on_default_.store(false, std::memory_order_release);
        }

        bool start_input_locked(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) {
            if (!ensure_connected_locked()) {
                return false;
            }

            if (!input_framer_.configure(config)) {
                return false;
            }
            input_config_ = config;
            input_callback_ = std::move(cb);
            input_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_callbacks_.store(0, std::memory_order_relaxed);
            input_frames_.store(0, std::memory_order_relaxed);
            input_overruns_.store(0, std::memory_order_relaxed);
            input_delay_ms_.store(0, std::memory_order_relaxed);

            pa_sample_spec spec{};
            spec.format = PA_SAMPLE_S16LE;
            spec.rate = static_cast<uint32_t>(config.sample_rate_hz);
            spec.channels = static_cast<uint8_t>(config.channels);

            const uint32_t frame_bytes = static_cast<uint32_t>(config.samples_per_10ms() * sizeof(int16_t));
            pa_buffer_attr attr{};
            attr.maxlength = static_cast<uint32_t>(-1);
            attr.tlength = static_cast<uint32_t>(-1);
            attr.prebuf = static_cast<uint32_t>(-1);
            attr.minreq = static_cast<uint32_t>(-1);
            attr.fragsize = frame_bytes;

            bool ready = false;
            {
                PaMainloopLock ml_lock(loop_);
                PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
                if (guard.timer) {
                    pa_stream* stream = pa_stream_new(context_, "sysaudio-input", &spec, nullptr);
                    if (!stream) {
                        LOG_ERROR() << "pa_stream_new(input) failed: " << pa_strerror(pa_context_errno(context_));
                    } else {
                        input_stream_ = stream;
                        input_stream_active_.store(true, std::memory_order_release);
                        pa_stream_set_state_callback(stream, &on_stream_state, this);
                        pa_stream_set_read_callback(stream, &on_input_read, this);
                        pa_stream_set_overflow_callback(stream, &on_input_overflow, this);

                        const char* dev = input_device_id_.empty() ? nullptr : input_device_id_.c_str();
                        const auto flags = static_cast<pa_stream_flags_t>(
                            PA_STREAM_ADJUST_LATENCY | PA_STREAM_AUTO_TIMING_UPDATE | PA_STREAM_INTERPOLATE_TIMING);
                        if (pa_stream_connect_record(stream, dev, &attr, flags) == 0) {
                            ready = wait_stream_ready_ml_locked(stream, guard);
                        } else {
                            LOG_ERROR() << "pa_stream_connect_record failed: "
                                        << pa_strerror(pa_context_errno(context_));
                        }

                        if (!ready) {
                            input_stream_active_.store(false, std::memory_order_release);
                            close_stream_ml_locked(input_stream_);
                        } else {
                            input_running_.store(true, std::memory_order_release);
                        }
                    }
                }
            }

            if (!ready) {
                input_callback_ = nullptr;
                return false;
            }
            return true;
        }

        CaptureCallback stop_input_locked() {
            input_stream_active_.store(false, std::memory_order_release);
            input_running_.store(false, std::memory_order_release);
            if (loop_ && loop_started_ && input_stream_) {
                pa_threaded_mainloop_lock(loop_);
                close_stream_ml_locked(input_stream_);
                pa_threaded_mainloop_unlock(loop_);
            }
            input_framer_.reset();
            input_delay_ms_.store(0, std::memory_order_relaxed);
            return std::exchange(input_callback_, {});
        }

        bool start_output_locked(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) {
            if (!ensure_connected_locked()) {
                return false;
            }

            if (!output_framer_.configure(config)) {
                return false;
            }
            output_config_ = config;
            output_callback_ = std::move(cb);
            output_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            output_callbacks_.store(0, std::memory_order_relaxed);
            output_frames_.store(0, std::memory_order_relaxed);
            output_underruns_.store(0, std::memory_order_relaxed);
            output_delay_ms_.store(0, std::memory_order_relaxed);
            output_on_default_.store(false, std::memory_order_release);

            pa_sample_spec spec{};
            spec.format = PA_SAMPLE_S16LE;
            spec.rate = static_cast<uint32_t>(config.sample_rate_hz);
            spec.channels = static_cast<uint8_t>(config.channels);

            const uint32_t frame_bytes = static_cast<uint32_t>(config.samples_per_10ms() * sizeof(int16_t));
            pa_buffer_attr attr{};
            attr.maxlength = static_cast<uint32_t>(-1);
            attr.tlength = frame_bytes * 2;
            attr.prebuf = frame_bytes;
            attr.minreq = frame_bytes;
            attr.fragsize = static_cast<uint32_t>(-1);

            bool ready = false;
            {
                PaMainloopLock ml_lock(loop_);
                PaTimeoutGuard guard(loop_, context_, sysaudio::kPaEnumerateTimeout);
                if (guard.timer) {
                    pa_stream* stream = pa_stream_new(context_, "sysaudio-output", &spec, nullptr);
                    if (!stream) {
                        LOG_ERROR() << "pa_stream_new(output) failed: " << pa_strerror(pa_context_errno(context_));
                    } else {
                        output_stream_ = stream;
                        output_stream_active_.store(true, std::memory_order_release);
                        pa_stream_set_state_callback(stream, &on_stream_state, this);
                        pa_stream_set_write_callback(stream, &on_output_write, this);
                        pa_stream_set_underflow_callback(stream, &on_output_underflow, this);
                        pa_stream_set_moved_callback(stream, &on_output_moved, this);

                        const char* dev = output_device_id_.empty() ? nullptr : output_device_id_.c_str();
                        const auto flags = static_cast<pa_stream_flags_t>(
                            PA_STREAM_ADJUST_LATENCY | PA_STREAM_AUTO_TIMING_UPDATE | PA_STREAM_INTERPOLATE_TIMING);
                        if (pa_stream_connect_playback(stream, dev, &attr, flags, nullptr, nullptr) == 0) {
                            ready = wait_stream_ready_ml_locked(stream, guard);
                        } else {
                            LOG_ERROR() << "pa_stream_connect_playback failed: "
                                        << pa_strerror(pa_context_errno(context_));
                        }

                        if (ready) {
                            refresh_server_info_ml_locked(guard);
                            // Waiting for server info releases the mainloop lock.
                            ready = pa_stream_get_state(stream) == PA_STREAM_READY;
                        }
                        if (!ready) {
                            output_stream_active_.store(false, std::memory_order_release);
                            close_stream_ml_locked(output_stream_);
                        } else {
                            update_output_on_default_ml_locked();
                            output_running_.store(true, std::memory_order_release);
                        }
                    }
                }
            }

            if (!ready) {
                output_callback_ = nullptr;
                return false;
            }
            return true;
        }

        PlayoutCallback stop_output_locked() {
            output_stream_active_.store(false, std::memory_order_release);
            output_running_.store(false, std::memory_order_release);
            output_on_default_.store(false, std::memory_order_release);
            if (loop_ && loop_started_ && output_stream_) {
                pa_threaded_mainloop_lock(loop_);
                close_stream_ml_locked(output_stream_);
                pa_threaded_mainloop_unlock(loop_);
            }
            output_framer_.reset();
            output_delay_ms_.store(0, std::memory_order_relaxed);
            return std::exchange(output_callback_, {});
        }

        static void close_stream_ml_locked(pa_stream*& stream) {
            if (!stream) {
                return;
            }
            pa_stream_set_state_callback(stream, nullptr, nullptr);
            pa_stream_set_read_callback(stream, nullptr, nullptr);
            pa_stream_set_write_callback(stream, nullptr, nullptr);
            pa_stream_set_underflow_callback(stream, nullptr, nullptr);
            pa_stream_set_overflow_callback(stream, nullptr, nullptr);
            pa_stream_set_moved_callback(stream, nullptr, nullptr);
            pa_stream_disconnect(stream);
            pa_stream_unref(stream);
            stream = nullptr;
        }

        bool wait_operation_ml_locked(pa_operation* op, PaTimeoutGuard& guard) {
            if (!op) {
                return false;
            }
            while (!guard.timed_out && PA_CONTEXT_IS_GOOD(pa_context_get_state(context_)) &&
                   pa_operation_get_state(op) == PA_OPERATION_RUNNING) {
                pa_threaded_mainloop_wait(loop_);
            }
            const bool done = pa_operation_get_state(op) == PA_OPERATION_DONE;
            if (!done) {
                pa_operation_cancel(op);
            }
            pa_operation_unref(op);
            return done;
        }

        bool wait_stream_ready_ml_locked(pa_stream* stream, PaTimeoutGuard& guard) {
            for (;;) {
                if (guard.timed_out) {
                    return false;
                }
                const auto ctx_state = pa_context_get_state(context_);
                if (!PA_CONTEXT_IS_GOOD(ctx_state)) {
                    return false;
                }
                const auto st = pa_stream_get_state(stream);
                if (st == PA_STREAM_READY) {
                    return true;
                }
                if (!PA_STREAM_IS_GOOD(st)) {
                    return false;
                }
                pa_threaded_mainloop_wait(loop_);
            }
        }

        void refresh_server_info_ml_locked(PaTimeoutGuard& guard) {
            auto on_info = [](pa_context*, const pa_server_info* info, void* data) {
                auto* self = static_cast<PulseAudioDeviceEngine*>(data);
                if (info) {
                    self->default_sink_name_ = info->default_sink_name ? info->default_sink_name : "";
                    self->default_source_name_ = info->default_source_name ? info->default_source_name : "";
                    self->update_output_on_default_ml_locked();
                }
                pa_threaded_mainloop_signal(self->loop_, 0);
            };
            wait_operation_ml_locked(pa_context_get_server_info(context_, on_info, this), guard);
        }

        bool move_source_output_ml_locked(uint32_t idx, const std::string& target_source, PaTimeoutGuard& guard) {
            struct MoveState {
                pa_threaded_mainloop* loop = nullptr;
                int success = 0;
            } state{loop_, 0};

            auto on_result = [](pa_context*, int success, void* data) {
                auto* s = static_cast<MoveState*>(data);
                s->success = success;
                pa_threaded_mainloop_signal(s->loop, 0);
            };
            return wait_operation_ml_locked(
                       pa_context_move_source_output_by_name(context_, idx, target_source.c_str(), on_result, &state),
                       guard) &&
                   state.success != 0;
        }

        bool move_sink_input_ml_locked(uint32_t idx, const std::string& target_sink, PaTimeoutGuard& guard) {
            struct MoveState {
                pa_threaded_mainloop* loop = nullptr;
                int success = 0;
            } state{loop_, 0};

            auto on_result = [](pa_context*, int success, void* data) {
                auto* s = static_cast<MoveState*>(data);
                s->success = success;
                pa_threaded_mainloop_signal(s->loop, 0);
            };
            return wait_operation_ml_locked(
                       pa_context_move_sink_input_by_name(context_, idx, target_sink.c_str(), on_result, &state),
                       guard) &&
                   state.success != 0;
        }

        void update_output_on_default_ml_locked() noexcept {
            if (!output_stream_ || pa_stream_get_state(output_stream_) != PA_STREAM_READY) {
                output_on_default_.store(false, std::memory_order_release);
                return;
            }
            const char* dev_name = pa_stream_get_device_name(output_stream_);
            const bool on_def =
                dev_name != nullptr && !default_sink_name_.empty() && std::string_view(dev_name) == default_sink_name_;
            output_on_default_.store(on_def, std::memory_order_release);
        }

        static void unref_op(pa_operation* op) noexcept {
            if (op) {
                pa_operation_unref(op);
            }
        }

        static void on_context_state(pa_context*, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            pa_threaded_mainloop_signal(self->loop_, 0);
        }

        static void on_stream_state(pa_stream* stream, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            if (!PA_STREAM_IS_GOOD(pa_stream_get_state(stream))) {
                if (stream == self->input_stream_) {
                    self->input_running_.store(false, std::memory_order_release);
                } else if (stream == self->output_stream_) {
                    self->output_running_.store(false, std::memory_order_release);
                }
            }
            pa_threaded_mainloop_signal(self->loop_, 0);
        }

        static void on_server_info_async(pa_context*, const pa_server_info* info, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            if (info) {
                self->default_sink_name_ = info->default_sink_name ? info->default_sink_name : "";
                self->default_source_name_ = info->default_source_name ? info->default_source_name : "";
                self->update_output_on_default_ml_locked();
            }
        }

        static void on_subscription(pa_context* ctx, pa_subscription_event_type_t event, uint32_t, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            if ((event & PA_SUBSCRIPTION_EVENT_FACILITY_MASK) == PA_SUBSCRIPTION_EVENT_SERVER) {
                unref_op(pa_context_get_server_info(ctx, &on_server_info_async, self));
            }
        }

        static void on_input_overflow(pa_stream*, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            self->input_overruns_.fetch_add(1, std::memory_order_relaxed);
        }

        static void on_output_underflow(pa_stream*, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            self->output_underruns_.fetch_add(1, std::memory_order_relaxed);
        }

        static void on_output_moved(pa_stream*, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            self->update_output_on_default_ml_locked();
        }

        static void on_input_read(pa_stream* stream, size_t, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            if (!self->input_stream_active_.load(std::memory_order_acquire)) {
                return;
            }

            pa_usec_t usec = 0;
            int negative = 0;
            uint32_t delay_ms = self->input_delay_ms_.load(std::memory_order_relaxed);
            if (pa_stream_get_latency(stream, &usec, &negative) == 0) {
                delay_ms = clamp_latency_ms(usec, negative);
                self->input_delay_ms_.store(delay_ms, std::memory_order_relaxed);
            }

            const size_t sample_frame_bytes = self->input_config_.channels * sizeof(int16_t);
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

            while (pa_stream_readable_size(stream) > 0) {
                const void* buf = nullptr;
                size_t bytes = 0;
                if (pa_stream_peek(stream, &buf, &bytes) < 0 || bytes == 0) {
                    break;
                }
                if (buf != nullptr) {
                    self->input_framer_.push(
                        std::span<const int16_t>(static_cast<const int16_t*>(buf), bytes / sizeof(int16_t)), emit);
                } else {
                    self->input_framer_.push_silence(bytes / sample_frame_bytes, emit);
                }
                if (pa_stream_drop(stream) < 0) {
                    break;
                }
            }
        }

        static void on_output_write(pa_stream* stream, size_t nbytes, void* data) {
            auto* self = static_cast<PulseAudioDeviceEngine*>(data);
            if (!self->output_stream_active_.load(std::memory_order_acquire)) {
                return;
            }

            pa_usec_t usec = 0;
            int negative = 0;
            if (pa_stream_get_latency(stream, &usec, &negative) == 0) {
                self->output_delay_ms_.store(clamp_latency_ms(usec, negative), std::memory_order_relaxed);
            }

            const size_t sample_frame_bytes = self->output_config_.channels * sizeof(int16_t);
            size_t remaining = (nbytes / sample_frame_bytes) * sample_frame_bytes;
            auto pull_10ms = [self](std::span<int16_t> dst) -> size_t {
                return self->output_callback_(AudioPlayoutRequest{
                    .samples = dst,
                    .sample_rate_hz = self->output_config_.sample_rate_hz,
                    .channels = self->output_config_.channels,
                });
            };

            while (remaining >= sample_frame_bytes) {
                void* buf = nullptr;
                size_t chunk_bytes = remaining;
                if (pa_stream_begin_write(stream, &buf, &chunk_bytes) < 0 || !buf) {
                    break;
                }
                chunk_bytes = std::min(chunk_bytes, remaining);
                chunk_bytes = (chunk_bytes / sample_frame_bytes) * sample_frame_bytes;
                if (chunk_bytes == 0) {
                    pa_stream_cancel_write(stream);
                    break;
                }

                const auto res = self->output_framer_.pull(
                    std::span<int16_t>(static_cast<int16_t*>(buf), chunk_bytes / sizeof(int16_t)), pull_10ms);
                if (pa_stream_write(stream, buf, chunk_bytes, nullptr, 0, PA_SEEK_RELATIVE) < 0) {
                    break;
                }
                self->output_callbacks_.fetch_add(res.callbacks, std::memory_order_relaxed);
                self->output_frames_.fetch_add(res.frames_written, std::memory_order_relaxed);
                remaining -= chunk_bytes;
            }
        }

        mutable std::mutex control_mutex_;
        pa_threaded_mainloop* loop_ = nullptr;
        pa_context* context_ = nullptr;
        bool loop_started_ = false;
        std::string default_sink_name_;
        std::string default_source_name_;

        pa_stream* input_stream_ = nullptr;
        AudioStreamConfig input_config_{};
        CaptureCallback input_callback_;
        std::string input_device_id_;
        Pcm10msInputFramer input_framer_;
        std::atomic<bool> input_stream_active_{false};
        std::atomic<bool> input_running_{false};
        std::atomic<uint64_t> input_callbacks_{0};
        std::atomic<uint64_t> input_frames_{0};
        std::atomic<uint64_t> input_overruns_{0};
        std::atomic<uint32_t> input_delay_ms_{0};

        pa_stream* output_stream_ = nullptr;
        AudioStreamConfig output_config_{};
        PlayoutCallback output_callback_;
        std::string output_device_id_;
        Pcm10msOutputFramer output_framer_;
        std::atomic<bool> output_stream_active_{false};
        std::atomic<bool> output_running_{false};
        std::atomic<bool> output_on_default_{false};
        std::atomic<uint64_t> output_callbacks_{0};
        std::atomic<uint64_t> output_frames_{0};
        std::atomic<uint64_t> output_underruns_{0};
        std::atomic<uint32_t> output_delay_ms_{0};
    };
} // namespace

std::unique_ptr<sysaudio::AudioDeviceEngine> sysaudio::AudioDeviceEngine::create() {
    return std::make_unique<PulseAudioDeviceEngine>();
}

#endif
