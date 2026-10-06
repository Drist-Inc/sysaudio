#include "media/audio/system/capture.hpp"
#include "media/media_config.hpp"

#ifdef __linux__

#include "media/audio/format.hpp"
#include "media/audio/system/mixer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>

#include <pulse/error.h>
#include <pulse/pulseaudio.h>
#include <unistd.h>

#include "log.hpp"

namespace {
    constexpr size_t kFrameBytes = driscord::media::kSystemAudioChannels * sizeof(float);
    constexpr size_t kPrebufferFrames = driscord::media::kSystemPrebufferFrames;
    constexpr size_t kMaxBufferedFrames = driscord::media::kSystemMaxBufferedFrames;
    using driscord::media::kPaEnumerateTimeout;

    struct PaMainloopDeleter {
        void operator()(pa_mainloop* ml) const noexcept { pa_mainloop_free(ml); }
    };
    struct PaContextDeleter {
        void operator()(pa_context* ctx) const noexcept {
            pa_context_disconnect(ctx);
            pa_context_unref(ctx);
        }
    };
    struct PaOperationDeleter {
        void operator()(pa_operation* op) const noexcept { pa_operation_unref(op); }
    };

    using PaMainloopPtr = std::unique_ptr<pa_mainloop, PaMainloopDeleter>;
    using PaContextPtr = std::unique_ptr<pa_context, PaContextDeleter>;
    using PaOperationPtr = std::unique_ptr<pa_operation, PaOperationDeleter>;
    using driscord::media::kFrameDuration;
    using driscord::media::kFramesPer10ms;
    using driscord::media::kSampleRateHz;
    using driscord::media::kSystemAudioChannels;

    struct CaptureSpec {
        pa_sample_spec sample{};
        pa_buffer_attr buffer{};
    };

    CaptureSpec make_capture_spec(uint32_t max_length) {
        CaptureSpec spec;
        spec.sample.format = PA_SAMPLE_FLOAT32LE;
        spec.sample.rate = static_cast<uint32_t>(kSampleRateHz);
        spec.sample.channels = static_cast<uint8_t>(kSystemAudioChannels);
        spec.buffer.maxlength = max_length;
        spec.buffer.fragsize = static_cast<uint32_t>(kFramesPer10ms * kFrameBytes);
        return spec;
    }

    bool is_own_stream(const pa_proplist* properties) {
        const char* pid = properties ? pa_proplist_gets(properties, PA_PROP_APPLICATION_PROCESS_ID) : nullptr;
        return pid && std::to_string(getpid()) == pid;
    }

    class SystemAudioCaptureLinux : public SystemAudioCapture {
    public:
        ~SystemAudioCaptureLinux() override { stop(); }

        bool start(const std::string& target_id, AudioCallback cb) override {
            if (running_) {
                return true;
            }
            callback_ = std::move(cb);
            target_name_ = target_id;
            if (!connect()) {
                teardown();
                return false;
            }
            running_ = true;
            mix_thread_ = std::thread([this] { mix_loop(); });
            return true;
        }

        void stop() override {
            if (!running_.exchange(false)) {
                return;
            }
            if (mix_thread_.joinable()) {
                mix_thread_.join();
            }
            teardown();
        }

    private:
        struct InputStream {
            SystemAudioCaptureLinux* owner = nullptr;
            uint32_t sink_input = PA_INVALID_INDEX;
            uint32_t sink = PA_INVALID_INDEX;
            pa_stream* stream = nullptr;
        };

        bool connect() {
            loop_ = pa_threaded_mainloop_new();
            if (!loop_) {
                LOG_ERROR() << "pa_threaded_mainloop_new failed";
                return false;
            }
            context_ = pa_context_new(pa_threaded_mainloop_get_api(loop_), "driscord");
            if (!context_) {
                LOG_ERROR() << "pa_context_new failed";
                return false;
            }
            pa_context_set_state_callback(context_, &on_context_state, this);
            if (pa_context_connect(context_, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0 ||
                pa_threaded_mainloop_start(loop_) < 0) {
                LOG_ERROR() << "pa_context_connect failed: " << pa_strerror(pa_context_errno(context_));
                return false;
            }

            pa_threaded_mainloop_lock(loop_);
            const bool ready = wait_until_ready() && resolve_target_blocking();
            if (ready) {
                pa_context_set_subscribe_callback(context_, &on_subscription, this);
                unref(pa_context_subscribe(context_, PA_SUBSCRIPTION_MASK_SINK_INPUT, nullptr, nullptr));
                scan_inputs();
            }
            pa_threaded_mainloop_unlock(loop_);
            return ready;
        }

        void teardown() {
            if (loop_) {
                pa_threaded_mainloop_lock(loop_);
            }
            for (auto& [_, input] : inputs_) {
                close_stream(*input);
            }
            inputs_.clear();
            if (context_) {
                pa_context_set_subscribe_callback(context_, nullptr, nullptr);
                pa_context_set_state_callback(context_, nullptr, nullptr);
                pa_context_disconnect(context_);
                pa_context_unref(context_);
                context_ = nullptr;
            }
            if (loop_) {
                pa_threaded_mainloop_unlock(loop_);
                pa_threaded_mainloop_stop(loop_);
                pa_threaded_mainloop_free(loop_);
                loop_ = nullptr;
            }
        }

        bool wait_until_ready() {
            for (;;) {
                const auto state = pa_context_get_state(context_);
                if (state == PA_CONTEXT_READY) {
                    return true;
                }
                if (!PA_CONTEXT_IS_GOOD(state)) {
                    LOG_ERROR() << "pa_context failed: " << pa_strerror(pa_context_errno(context_));
                    return false;
                }
                pa_threaded_mainloop_wait(loop_);
            }
        }

        bool wait_for(pa_operation* operation) {
            if (!operation) {
                return false;
            }
            while (pa_operation_get_state(operation) == PA_OPERATION_RUNNING) {
                pa_threaded_mainloop_wait(loop_);
            }
            pa_operation_unref(operation);
            return true;
        }

        static void unref(pa_operation* operation) {
            if (operation) {
                pa_operation_unref(operation);
            }
        }

        bool resolve_target_blocking() {
            if (target_name_.empty()) {
                return true;
            }
            if (!wait_for(pa_context_get_sink_info_by_name(context_, target_name_.c_str(), &on_sink_info, this))) {
                return false;
            }
            if (sink_index_ == PA_INVALID_INDEX) {
                LOG_ERROR() << "system audio: no sink named '" << target_name_ << "'";
                return false;
            }
            return true;
        }

        void scan_inputs() { unref(pa_context_get_sink_input_info_list(context_, &on_sink_input, this)); }

        void consider(const pa_sink_input_info& info) {
            const bool wanted = !is_own_stream(info.proplist) && (target_name_.empty() || info.sink == sink_index_);
            const auto found = inputs_.find(info.index);
            if (found != inputs_.end() && (!wanted || found->second->sink != info.sink)) {
                close_stream(*found->second);
                inputs_.erase(found);
            }
            if (wanted && !inputs_.contains(info.index)) {
                open_stream(info.index, info.sink);
            }
        }

        void forget(uint32_t sink_input) {
            const auto found = inputs_.find(sink_input);
            if (found != inputs_.end()) {
                close_stream(*found->second);
                inputs_.erase(found);
            }
        }

        void open_stream(uint32_t sink_input, uint32_t sink) {
            const auto spec = make_capture_spec(static_cast<uint32_t>(-1));
            pa_stream* stream = pa_stream_new(context_, "screen_audio", &spec.sample, nullptr);
            if (!stream) {
                return;
            }
            auto input = std::make_unique<InputStream>(
                InputStream{.owner = this, .sink_input = sink_input, .sink = sink, .stream = stream});
            pa_stream_set_monitor_stream(stream, sink_input);
            pa_stream_set_read_callback(stream, &on_read, input.get());
            if (pa_stream_connect_record(
                    stream,
                    nullptr,
                    &spec.buffer,
                    static_cast<pa_stream_flags_t>(PA_STREAM_DONT_MOVE | PA_STREAM_ADJUST_LATENCY)) < 0) {
                LOG_WARNING() << "system audio: cannot record sink input " << sink_input << ": "
                              << pa_strerror(pa_context_errno(context_));
                pa_stream_set_read_callback(stream, nullptr, nullptr);
                pa_stream_unref(stream);
                return;
            }
            inputs_.emplace(sink_input, std::move(input));
        }

        void close_stream(InputStream& input) {
            if (input.stream) {
                pa_stream_set_read_callback(input.stream, nullptr, nullptr);
                pa_stream_disconnect(input.stream);
                pa_stream_unref(input.stream);
                input.stream = nullptr;
            }
            mixer_.remove(input.sink_input);
        }

        void mix_loop() {
            std::array<float, kFramesPer10ms * kSystemAudioChannels> mixed{};
            auto next = std::chrono::steady_clock::now();
            while (running_) {
                next += kFrameDuration;
                std::this_thread::sleep_until(next);
                mixer_.pull(mixed.data(), kFramesPer10ms);
                if (callback_) {
                    callback_(mixed.data(), kFramesPer10ms, kSystemAudioChannels);
                }
            }
        }

        static void on_context_state(pa_context*, void* self) {
            pa_threaded_mainloop_signal(static_cast<SystemAudioCaptureLinux*>(self)->loop_, 0);
        }

        static void on_sink_info(pa_context*, const pa_sink_info* info, int eol, void* data) {
            auto* self = static_cast<SystemAudioCaptureLinux*>(data);
            if (eol == 0 && info) {
                self->sink_index_ = info->index;
            }
            pa_threaded_mainloop_signal(self->loop_, 0);
        }

        static void on_sink_input(pa_context*, const pa_sink_input_info* info, int eol, void* data) {
            if (eol == 0 && info) {
                static_cast<SystemAudioCaptureLinux*>(data)->consider(*info);
            }
        }

        static void
        on_subscription(pa_context* context, pa_subscription_event_type_t event, uint32_t index, void* data) {
            auto* self = static_cast<SystemAudioCaptureLinux*>(data);
            const auto facility = event & PA_SUBSCRIPTION_EVENT_FACILITY_MASK;
            const auto type = event & PA_SUBSCRIPTION_EVENT_TYPE_MASK;
            if (facility != PA_SUBSCRIPTION_EVENT_SINK_INPUT) {
                return;
            }
            if (type == PA_SUBSCRIPTION_EVENT_REMOVE) {
                self->forget(index);
                return;
            }
            unref(pa_context_get_sink_input_info(context, index, &on_sink_input, self));
        }

        static void on_read(pa_stream* stream, size_t, void* data) {
            auto* input = static_cast<InputStream*>(data);
            const void* samples = nullptr;
            size_t bytes = 0;
            while (pa_stream_readable_size(stream) > 0) {
                if (pa_stream_peek(stream, &samples, &bytes) < 0 || bytes == 0) {
                    return;
                }
                if (samples) {
                    input->owner->mixer_.push(input->sink_input,
                                              static_cast<const float*>(samples),
                                              bytes / kFrameBytes);
                }
                pa_stream_drop(stream);
            }
        }

        AudioCallback callback_;
        std::string target_name_;
        std::atomic<bool> running_{false};
        std::thread mix_thread_;
        SystemAudioMixer mixer_{kPrebufferFrames, kMaxBufferedFrames};

        pa_threaded_mainloop* loop_ = nullptr;
        pa_context* context_ = nullptr;
        uint32_t sink_index_ = PA_INVALID_INDEX;
        std::unordered_map<uint32_t, std::unique_ptr<InputStream>> inputs_;
    };

    bool pa_iterate_until(pa_mainloop* ml, std::chrono::steady_clock::time_point deadline) {
        const auto left =
            std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) {
            return false;
        }
        return pa_mainloop_prepare(ml, static_cast<int>(left.count())) >= 0 && pa_mainloop_poll(ml) >= 0 &&
               pa_mainloop_dispatch(ml) >= 0;
    }

    template<typename F>
    bool pa_enumerate(const char* ctx_name, F&& issue_op) {
        const auto deadline = std::chrono::steady_clock::now() + kPaEnumerateTimeout;
        PaMainloopPtr ml{pa_mainloop_new()};
        if (!ml) {
            LOG_ERROR() << "pa_mainloop_new failed";
            return false;
        }

        PaContextPtr ctx{pa_context_new(pa_mainloop_get_api(ml.get()), ctx_name)};
        if (!ctx) {
            LOG_ERROR() << "pa_context_new failed";
            return false;
        }

        if (pa_context_connect(ctx.get(), nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0) {
            LOG_ERROR() << "pa_context_connect failed: " << pa_strerror(pa_context_errno(ctx.get()));
            return false;
        }

        while (true) {
            pa_context_state_t state = pa_context_get_state(ctx.get());
            if (state == PA_CONTEXT_READY) {
                break;
            }
            if (!PA_CONTEXT_IS_GOOD(state)) {
                LOG_ERROR() << "pa_context bad state: " << pa_strerror(pa_context_errno(ctx.get()));
                return false;
            }
            if (!pa_iterate_until(ml.get(), deadline)) {
                LOG_WARNING() << "PulseAudio did not answer in time; no audio targets listed";
                return false;
            }
        }

        PaOperationPtr op{issue_op(ctx.get())};
        if (!op) {
            LOG_ERROR() << "PA operation could not be issued";
            return false;
        }

        while (pa_operation_get_state(op.get()) == PA_OPERATION_RUNNING) {
            if (!pa_iterate_until(ml.get(), deadline)) {
                LOG_WARNING() << "PulseAudio did not list in time; the audio target list is partial";
                pa_operation_cancel(op.get());
                return false;
            }
        }

        return true;
    }
} // namespace

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create() { return std::make_unique<SystemAudioCaptureLinux>(); }

std::vector<AudioCaptureTarget> SystemAudioCapture::list_sinks() {
    std::vector<AudioCaptureTarget> targets;

    static constexpr auto cb = [](pa_context*, const pa_sink_info* i, int is_last, void* ud) {
        if (is_last > 0) {
            return;
        }
        if (!i) {
            LOG_ERROR() << "pa_sink_info is NULL (is_last not set)";
            return;
        }
        if (i->monitor_source == PA_INVALID_INDEX) {
            return;
        }
        static_cast<std::vector<AudioCaptureTarget>*>(ud)->emplace_back(AudioCaptureTarget{i->name, i->description});
    };

    pa_enumerate("driscord_sink_lister",
                 [&](pa_context* ctx) { return pa_context_get_sink_info_list(ctx, cb, &targets); });

    return targets;
}

#endif
