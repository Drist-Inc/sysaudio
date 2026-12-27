#include "sysaudio/capture.hpp"

using namespace sysaudio;

#ifdef __linux__

#include "callback_gate.hpp"
#include "capture_ring.hpp"
#include "pcm_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

#include <pulse/error.h>
#include <pulse/pulseaudio.h>
#include <unistd.h>

#include "platform.hpp"

namespace {
    using Clock = std::chrono::steady_clock;

    constexpr size_t kFrameBytes = sysaudio::kSystemAudioChannels * sizeof(float);
    using sysaudio::kPaEnumerateTimeout;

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
    using sysaudio::kFramesPer10ms;
    using sysaudio::kSampleRateHz;
    using sysaudio::kSystemAudioChannels;

    struct CaptureSpec {
        pa_sample_spec sample{};
        pa_buffer_attr buffer{};
    };

    CaptureSpec make_capture_spec(uint32_t max_length) {
        CaptureSpec spec;
        spec.sample.format = PA_SAMPLE_FLOAT32NE;
        spec.sample.rate = static_cast<uint32_t>(kSampleRateHz);
        spec.sample.channels = static_cast<uint8_t>(kSystemAudioChannels);
        spec.buffer.maxlength = max_length;
        spec.buffer.fragsize = static_cast<uint32_t>(kFramesPer10ms * kFrameBytes);
        return spec;
    }

    constexpr const char* kPortalAppId = "pipewire.access.portal.app_id";
    constexpr const char* kPortalInstanceId = "pipewire.access.portal.instance_id";

    struct Sandbox {
        std::string application;
        std::string instance;
    };

    std::string property(const pa_proplist* properties, const char* key) {
        const char* value = properties ? pa_proplist_gets(properties, key) : nullptr;
        return value ? value : std::string();
    }

    pid_t parse_pid(std::string_view text) {
        pid_t pid = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), pid);
        return error == std::errc{} && end == text.data() + text.size() && pid > 0 ? pid : 0;
    }

    pid_t stream_process(const pa_proplist* properties) {
        return parse_pid(property(properties, PA_PROP_APPLICATION_PROCESS_ID));
    }

    bool sandboxed(const pa_proplist* properties) { return !property(properties, kPortalAppId).empty(); }

    pid_t parent_process(pid_t pid) {
        std::ifstream file("/proc/" + std::to_string(pid) + "/stat");
        std::string stat;
        std::getline(file, stat);
        const auto name_end = stat.rfind(')');
        pid_t parent = 0;
        if (name_end != std::string::npos && name_end + 4 < stat.size())
            std::from_chars(stat.data() + name_end + 4, stat.data() + stat.size(), parent);
        return parent;
    }

    bool in_process_tree(pid_t pid, pid_t root) {
        for (; pid > 0; pid = parent_process(pid)) {
            if (pid == root)
                return true;
        }
        return false;
    }

    std::optional<Sandbox> flatpak_sandbox(const std::string& root) {
        std::ifstream file(root + "/.flatpak-info");
        if (!file)
            return std::nullopt;
        Sandbox sandbox;
        std::string section;
        for (std::string line; std::getline(file, line);) {
            if (line.starts_with('['))
                section = line;
            else if (section == "[Application]" && line.starts_with("name="))
                sandbox.application = line.substr(std::strlen("name="));
            else if (section == "[Instance]" && line.starts_with("instance-id="))
                sandbox.instance = line.substr(std::strlen("instance-id="));
        }
        return sandbox;
    }

    bool in_sandbox(const pa_proplist* properties, const Sandbox& sandbox) {
        if (!sandbox.instance.empty())
            return property(properties, kPortalInstanceId) == sandbox.instance;
        return !sandbox.application.empty() && property(properties, kPortalAppId) == sandbox.application;
    }

    bool own_stream(const pa_proplist* properties) {
        static const std::string own_instance = flatpak_sandbox("/proc/self/root").value_or(Sandbox{}).instance;
        return stream_process(properties) == getpid() &&
               (!sandboxed(properties) || property(properties, kPortalInstanceId) == own_instance);
    }

    std::string application_key(const pa_proplist* properties) {
        if (auto app = property(properties, kPortalAppId); !app.empty())
            return "flatpak:" + app;
        if (auto name = property(properties, PA_PROP_APPLICATION_NAME); !name.empty())
            return "name:" + name;
        if (auto binary = property(properties, PA_PROP_APPLICATION_PROCESS_BINARY); !binary.empty())
            return "binary:" + binary;
        return {};
    }

    std::string application_label(const pa_proplist* properties) {
        for (const char* key : {PA_PROP_APPLICATION_NAME, kPortalAppId, PA_PROP_APPLICATION_PROCESS_BINARY}) {
            if (auto label = property(properties, key); !label.empty())
                return label;
        }
        return {};
    }

    class SystemAudioCaptureLinux : public SystemAudioCapture {
    public:
        ~SystemAudioCaptureLinux() override { stop(); }

        bool start(AudioCaptureScope scope, const std::string& id, AudioCallback cb) override {
            std::lock_guard lock(control_mutex_);
            if (!cb)
                return false;
            if (running_) {
                return true;
            }
            if (loop_)
                teardown();
            if (!select(scope, id)) {
                return false;
            }
            sysaudio::detail::warm_up_dsp();
            callback_ = std::move(cb);
            if (!connect()) {
                teardown();
                return false;
            }
            if (scope_ != AudioCaptureScope::EchoReference) {
                try {
                    mix_thread_ = std::thread([this] { mix_loop(); });
                } catch (const std::system_error&) {
                    teardown();
                    return false;
                }
            }
            return true;
        }

        bool own_audio_excluded() const override { return false; }

        void stop() override {
            std::lock_guard lock(control_mutex_);
            if (loop_)
                teardown();
        }

    private:
        struct InputStream {
            SystemAudioCaptureLinux* owner = nullptr;
            uint32_t sink = PA_INVALID_INDEX;
            pa_stream* stream = nullptr;
            SystemAudioFramer framer;
            std::unique_ptr<sysaudio::detail::CaptureRing> samples;
        };

        bool select(AudioCaptureScope scope, const std::string& id) {
            scope_ = scope;
            target_ = id;
            process_ = 0;
            sandbox_.reset();
            default_sink_.clear();
            sink_index_ = PA_INVALID_INDEX;
            switch (scope) {
                case AudioCaptureScope::Everything:
                    return true;
                case AudioCaptureScope::EchoReference:
                    return !id.empty();
                case AudioCaptureScope::Process:
                    return select_process(id);
                case AudioCaptureScope::Application:
                case AudioCaptureScope::Device:
                    return !id.empty();
            }
            LOG_ERROR() << "system audio: unknown capture scope " << static_cast<int>(scope);
            return false;
        }

        bool select_process(const std::string& id) {
            process_ = parse_pid(id);
            if (process_ == 0) {
                return false;
            }
            sandbox_ = flatpak_sandbox("/proc/" + std::to_string(process_) + "/root");
            if (sandbox_ && sandbox_->instance.empty() && sandbox_->application.empty()) {
                LOG_WARNING() << "system audio: Flatpak process " << process_ << " names no application";
                return false;
            }
            return true;
        }

        bool wanted(const pa_sink_input_info& info) const {
            if (own_stream(info.proplist)) {
                return false;
            }
            switch (scope_) {
                case AudioCaptureScope::Everything:
                    return true;
                case AudioCaptureScope::Process:
                    return from_process(info.proplist);
                case AudioCaptureScope::Application:
                    return application_key(info.proplist) == target_;
                case AudioCaptureScope::Device:
                    return info.sink == sink_index_;
                case AudioCaptureScope::EchoReference:
                    return false;
            }
            LOG_ERROR() << "system audio: unknown capture scope " << static_cast<int>(scope_);
            return false;
        }

        bool from_process(const pa_proplist* properties) const {
            if (sandbox_) {
                return in_sandbox(properties, *sandbox_);
            }
            return !sandboxed(properties) && in_process_tree(stream_process(properties), process_);
        }

        bool connect() {
            loop_ = pa_threaded_mainloop_new();
            if (!loop_) {
                LOG_ERROR() << "pa_threaded_mainloop_new failed";
                return false;
            }
            context_ = pa_context_new(pa_threaded_mainloop_get_api(loop_), "sysaudio");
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

            loop_started_ = true;
            pa_threaded_mainloop_lock(loop_);
            timed_out_ = false;
            auto* timer = pa_context_rttime_new(
                context_,
                pa_rtclock_now() + std::chrono::duration_cast<std::chrono::microseconds>(kPaEnumerateTimeout).count(),
                [](pa_mainloop_api*, pa_time_event*, const timeval*, void* data) {
                    auto* self = static_cast<SystemAudioCaptureLinux*>(data);
                    self->timed_out_ = true;
                    pa_threaded_mainloop_signal(self->loop_, 0);
                },
                this);
            bool ready =
                timer && wait_until_ready() && (scope_ != AudioCaptureScope::Device || resolve_sink_blocking());
            if (ready && scope_ == AudioCaptureScope::EchoReference) {
                ready = resolve_echo_output();
            }
            if (timer)
                pa_threaded_mainloop_get_api(loop_)->time_free(timer);
            if (ready) {
                pa_context_set_subscribe_callback(context_, &on_subscription, this);
                if (scope_ == AudioCaptureScope::EchoReference) {
                    unref(pa_context_subscribe(context_, PA_SUBSCRIPTION_MASK_SERVER, nullptr, nullptr));
                } else {
                    unref(pa_context_subscribe(context_, PA_SUBSCRIPTION_MASK_SINK_INPUT, nullptr, nullptr));
                    scan_inputs();
                }
            }
            running_ = ready;
            pa_threaded_mainloop_unlock(loop_);
            return ready;
        }

        void teardown() {
            running_ = false;
            if (loop_started_) {
                pa_threaded_mainloop_stop(loop_);
                loop_started_ = false;
            }
            if (mix_thread_.joinable())
                mix_thread_.join();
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
                pa_threaded_mainloop_free(loop_);
                loop_ = nullptr;
            }
            callback_ = nullptr;
        }

        bool wait_until_ready() {
            for (;;) {
                if (timed_out_)
                    return false;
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
            while (!timed_out_ && PA_CONTEXT_IS_GOOD(pa_context_get_state(context_)) &&
                   pa_operation_get_state(operation) == PA_OPERATION_RUNNING) {
                pa_threaded_mainloop_wait(loop_);
            }
            const bool done = pa_operation_get_state(operation) == PA_OPERATION_DONE;
            if (!done)
                pa_operation_cancel(operation);
            pa_operation_unref(operation);
            return done;
        }

        static void unref(pa_operation* operation) {
            if (operation) {
                pa_operation_unref(operation);
            }
        }

        bool resolve_sink_blocking() {
            if (!wait_for(pa_context_get_sink_info_by_name(context_, target_.c_str(), &on_sink_info, this))) {
                return false;
            }
            if (sink_index_ == PA_INVALID_INDEX) {
                LOG_ERROR() << "system audio: no sink named '" << target_ << "'";
                return false;
            }
            return true;
        }

        bool resolve_echo_output() {
            output_ordinals_.clear();
            if (target_ == sysaudio::kDefaultAudioDeviceId) {
                if (!wait_for(pa_context_get_server_info(context_, &on_echo_server, this)))
                    return false;
                if (default_sink_.empty() ||
                    !wait_for(pa_context_get_sink_info_by_name(context_, default_sink_.c_str(), &on_echo_sink, this)))
                    return false;
            } else if (!wait_for(pa_context_get_sink_info_list(context_, &on_echo_sink, this))) {
                return false;
            }
            return !inputs_.empty();
        }

        static void on_echo_server(pa_context* context, const pa_server_info* info, void* data) {
            auto* self = static_cast<SystemAudioCaptureLinux*>(data);
            if (info && info->default_sink_name) {
                self->default_sink_ = info->default_sink_name;
                if (self->running_)
                    unref(pa_context_get_sink_info_by_name(context, info->default_sink_name, &on_echo_sink, self));
            }
            pa_threaded_mainloop_signal(self->loop_, 0);
        }

        static void on_echo_sink(pa_context*, const pa_sink_info* info, int eol, void* data) {
            auto* self = static_cast<SystemAudioCaptureLinux*>(data);
            if (eol == 0 && info && info->monitor_source_name) {
                const std::string name = info->description ? info->description : "Unnamed audio device";
                const auto ordinal = self->output_ordinals_[name]++;
                if (self->target_ == sysaudio::kDefaultAudioDeviceId ||
                    self->target_ == sysaudio::detail::device_id(name, ordinal))
                    self->open_echo_stream(*info);
            }
            pa_threaded_mainloop_signal(self->loop_, 0);
        }

        void open_echo_stream(const pa_sink_info& sink) {
            if (sink_index_ == sink.index && !inputs_.empty())
                return;
            for (auto& [_, input] : inputs_) close_stream(*input);
            inputs_.clear();
            sink_index_ = sink.index;
            const auto spec = make_capture_spec(static_cast<uint32_t>(-1));
            pa_stream* stream = pa_stream_new(context_, "echo_reference", &spec.sample, nullptr);
            if (!stream)
                return;
            auto input = std::make_unique<InputStream>(InputStream{.owner = this,
                                                                   .sink = sink.index,
                                                                   .stream = stream,
                                                                   .framer = {},
                                                                   .samples = {}});
            pa_stream_set_read_callback(stream, &on_read, input.get());
            if (pa_stream_connect_record(
                    stream,
                    sink.monitor_source_name,
                    &spec.buffer,
                    static_cast<pa_stream_flags_t>(PA_STREAM_DONT_MOVE | PA_STREAM_ADJUST_LATENCY)) < 0) {
                close_stream(*input);
                return;
            }
            if (callback_)
                callback_({});
            inputs_.emplace(PA_INVALID_INDEX, std::move(input));
        }

        void scan_inputs() { unref(pa_context_get_sink_input_info_list(context_, &on_sink_input, this)); }

        void consider(const pa_sink_input_info& info) {
            const bool capture = wanted(info);
            const auto found = inputs_.find(info.index);
            if (found != inputs_.end() && (!capture || found->second->sink != info.sink)) {
                forget(info.index);
            }
            if (capture && !inputs_.contains(info.index)) {
                open_stream(info.index, info.sink);
            }
        }

        void forget(uint32_t sink_input) {
            const auto found = inputs_.find(sink_input);
            if (found != inputs_.end()) {
                close_stream(*found->second);
                std::lock_guard lock(inputs_gate_);
                inputs_.erase(found);
            }
        }

        void open_stream(uint32_t sink_input, uint32_t sink) {
            const auto spec = make_capture_spec(static_cast<uint32_t>(-1));
            pa_stream* stream = pa_stream_new(context_, "screen_audio", &spec.sample, nullptr);
            if (!stream) {
                return;
            }
            auto input = std::make_unique<InputStream>(InputStream{
                .owner = this,
                .sink = sink,
                .stream = stream,
                .framer = {},
                .samples = std::make_unique<sysaudio::detail::CaptureRing>(),
            });
            if (pa_stream_set_monitor_stream(stream, sink_input) < 0) {
                pa_stream_unref(stream);
                return;
            }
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
            std::lock_guard lock(inputs_gate_);
            inputs_.emplace(sink_input, std::move(input));
        }

        void close_stream(InputStream& input) {
            if (input.stream) {
                pa_stream_set_read_callback(input.stream, nullptr, nullptr);
                pa_stream_disconnect(input.stream);
                pa_stream_unref(input.stream);
                input.stream = nullptr;
            }
        }

        void mix_loop() {
            auto next = Clock::now() + kFrameDuration;
            while (running_) {
                std::this_thread::sleep_until(next);
                if (!running_)
                    break;
                std::array<float, SystemAudioFramer::kSamplesPerFrame> mixed{};
                // Keep the 10 ms cadence even while the mainloop changes the stream list.
                if (std::unique_lock lock(inputs_gate_, std::try_to_lock); lock) {
                    for (auto& [_, input] : inputs_)
                        input->samples->mix(mixed);
                }
                std::array<int16_t, SystemAudioFramer::kSamplesPerFrame> frame;
                sysaudio::float_to_s16(mixed, frame);
                callback_(frame);
                next += kFrameDuration;
                const auto now = Clock::now();
                if (next <= now)
                    next = now + kFrameDuration;
            }
        }

        static void on_context_state(pa_context* context, void* data) {
            auto* self = static_cast<SystemAudioCaptureLinux*>(data);
            if (!PA_CONTEXT_IS_GOOD(pa_context_get_state(context)))
                self->running_ = false;
            pa_threaded_mainloop_signal(self->loop_, 0);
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
            if (self->scope_ == AudioCaptureScope::EchoReference) {
                if (facility == PA_SUBSCRIPTION_EVENT_SERVER && self->target_ == sysaudio::kDefaultAudioDeviceId)
                    unref(pa_context_get_server_info(context, &on_echo_server, self));
                return;
            }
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
                if (input->owner->scope_ == AudioCaptureScope::EchoReference) {
                    if (samples)
                        input->framer.push(static_cast<const float*>(samples),
                                           bytes / kFrameBytes,
                                           kSystemAudioChannels,
                                           input->owner->callback_);
                    else
                        input->framer.push_silence(bytes / kFrameBytes, input->owner->callback_);
                } else if (samples) {
                    input->samples->push({static_cast<const float*>(samples), bytes / kFrameBytes * kSystemAudioChannels});
                }
                if (pa_stream_drop(stream) < 0)
                    return;
            }
        }

        std::mutex control_mutex_;
        AudioCallback callback_;
        AudioCaptureScope scope_ = AudioCaptureScope::Everything;
        std::string target_;
        pid_t process_ = 0;
        std::optional<Sandbox> sandbox_;
        std::atomic<bool> running_{false};
        std::thread mix_thread_;
        sysaudio::detail::CallbackGate inputs_gate_;

        bool timed_out_ = false;
        bool loop_started_ = false;
        pa_threaded_mainloop* loop_ = nullptr;
        pa_context* context_ = nullptr;
        uint32_t sink_index_ = PA_INVALID_INDEX;
        std::unordered_map<uint32_t, std::unique_ptr<InputStream>> inputs_;
        std::unordered_map<std::string, size_t> output_ordinals_;
        std::string default_sink_;
    };

    bool pa_iterate_until(pa_mainloop* ml, Clock::time_point deadline) {
        const auto left = std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now());
        if (left.count() <= 0) {
            return false;
        }
        return pa_mainloop_prepare(ml, static_cast<int>(left.count())) >= 0 && pa_mainloop_poll(ml) >= 0 &&
               pa_mainloop_dispatch(ml) >= 0;
    }

    bool pa_finish(pa_mainloop* ml, pa_operation* issued, Clock::time_point deadline) {
        PaOperationPtr op{issued};
        if (!op) {
            LOG_ERROR() << "PA operation could not be issued";
            return false;
        }
        while (pa_operation_get_state(op.get()) == PA_OPERATION_RUNNING) {
            if (!pa_iterate_until(ml, deadline)) {
                LOG_WARNING() << "PulseAudio did not list in time; the audio target list is partial";
                pa_operation_cancel(op.get());
                return false;
            }
        }
        return true;
    }

    PulseServerState pa_connect_until(pa_mainloop* ml, pa_context* ctx, Clock::time_point deadline) {
        if (pa_context_connect(ctx, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0) {
            return PulseServerState::Absent;
        }

        for (;;) {
            const pa_context_state_t state = pa_context_get_state(ctx);
            if (state == PA_CONTEXT_READY) {
                return PulseServerState::Ready;
            }
            if (!PA_CONTEXT_IS_GOOD(state)) {
                return PulseServerState::Absent;
            }
            if (!pa_iterate_until(ml, deadline)) {
                return Clock::now() < deadline ? PulseServerState::Absent : PulseServerState::Stalled;
            }
        }
    }

    template<typename... Issue>
    bool pa_enumerate(const char* ctx_name, std::chrono::milliseconds timeout, const Issue&... issue) {
        const auto deadline = Clock::now() + timeout;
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

        const PulseServerState server = pa_connect_until(ml.get(), ctx.get(), deadline);
        switch (server) {
            case PulseServerState::Ready:
                return (pa_finish(ml.get(), issue(ctx.get()), deadline) && ...);
            case PulseServerState::Absent:
                LOG_ERROR() << "PulseAudio connection failed: " << pa_strerror(pa_context_errno(ctx.get()));
                return false;
            case PulseServerState::Stalled:
                LOG_WARNING() << "PulseAudio did not answer in time; no audio targets listed";
                return false;
        }
        LOG_ERROR() << "Unknown PulseAudio server state " << static_cast<int>(server);
        return false;
    }
} // namespace

PulseServerState sysaudio::probe_pulse_server(std::chrono::milliseconds timeout) {
    const auto deadline = Clock::now() + timeout;
    PaMainloopPtr ml{pa_mainloop_new()};
    if (!ml) {
        LOG_ERROR() << "pa_mainloop_new failed";
        return PulseServerState::Absent;
    }

    PaContextPtr ctx{pa_context_new(pa_mainloop_get_api(ml.get()), "sysaudio_server_probe")};
    if (!ctx) {
        LOG_ERROR() << "pa_context_new failed";
        return PulseServerState::Absent;
    }

    return pa_connect_until(ml.get(), ctx.get(), deadline);
}

bool sysaudio::pulse_playout_on_default_sink() {
    struct Route {
        uint32_t sink = PA_INVALID_INDEX;
        unsigned matched = 0;
        bool resolved = false;
        bool complete = false;
    } route;
    const auto sink = [](pa_context*, const pa_sink_info* info, int end, void* data) {
        auto& current = *static_cast<Route*>(data);
        if (end > 0)
            current.resolved = true;
        if (info && info->state == PA_SINK_RUNNING)
            current.sink = info->index;
    };
    const auto input = [](pa_context*, const pa_sink_input_info* info, int end, void* data) {
        auto& current = *static_cast<Route*>(data);
        if (end > 0)
            current.complete = true;
        if (info && own_stream(info->proplist) && info->name && std::string_view(info->name) == "playStream") {
            ++current.matched;
            if (info->sink != current.sink || info->corked)
                current.sink = PA_INVALID_INDEX;
        }
    };
    // This is only an opportunity to reuse playout. Fall back to normal selection on any uncertainty.
    return pa_enumerate(
               "sysaudio_playout_probe",
               std::chrono::milliseconds(50),
               [&](pa_context* ctx) { return pa_context_get_sink_info_by_name(ctx, "@DEFAULT_SINK@", sink, &route); },
               [&](pa_context* ctx) { return pa_context_get_sink_input_info_list(ctx, input, &route); }) &&
           route.resolved && route.complete && route.matched == 1 && route.sink != PA_INVALID_INDEX;
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create() { return std::make_unique<SystemAudioCaptureLinux>(); }

std::vector<AudioCaptureTarget> SystemAudioCapture::list_targets() {
    std::vector<AudioCaptureTarget> targets;

    static constexpr auto on_input = [](pa_context*, const pa_sink_input_info* i, int is_last, void* ud) {
        if (is_last != 0 || !i || own_stream(i->proplist)) {
            return;
        }
        auto key = application_key(i->proplist);
        auto& listed = *static_cast<std::vector<AudioCaptureTarget>*>(ud);
        if (key.empty() || std::ranges::find(listed, key, &AudioCaptureTarget::id) != listed.end()) {
            return;
        }
        listed.push_back(AudioCaptureTarget{.scope = AudioCaptureScope::Application,
                                            .id = std::move(key),
                                            .name = application_label(i->proplist)});
    };

    static constexpr auto on_sink = [](pa_context*, const pa_sink_info* i, int is_last, void* ud) {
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
        static_cast<std::vector<AudioCaptureTarget>*>(ud)->emplace_back(
            AudioCaptureTarget{.scope = AudioCaptureScope::Device, .id = i->name, .name = i->description});
    };

    pa_enumerate(
        "sysaudio_target_lister",
        kPaEnumerateTimeout,
        [&](pa_context* ctx) { return pa_context_get_sink_input_info_list(ctx, on_input, &targets); },
        [&](pa_context* ctx) { return pa_context_get_sink_info_list(ctx, on_sink, &targets); });

    return targets;
}

#endif
