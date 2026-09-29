#include "system_audio_capture.hpp"

#ifdef __linux__

#include "audio/capture/system_audio_mixer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>

#include <pulse/error.h>
#include <unistd.h>
#include <pulse/pulseaudio.h>
#include <pulse/simple.h>

#include "log.hpp"

struct PaMainloopDeleter {
    void operator()(pa_mainloop* ml) const noexcept { pa_mainloop_free(ml); }
};
struct PaContextDeleter {
    void operator()(pa_context* ctx) const noexcept
    {
        pa_context_disconnect(ctx);
        pa_context_unref(ctx);
    }
};
struct PaOperationDeleter {
    void operator()(pa_operation* op) const noexcept { pa_operation_unref(op); }
};
struct PaSimpleDeleter {
    void operator()(pa_simple* pa) const noexcept { pa_simple_free(pa); }
};

using PaMainloopPtr = std::unique_ptr<pa_mainloop, PaMainloopDeleter>;
using PaContextPtr = std::unique_ptr<pa_context, PaContextDeleter>;
using PaOperationPtr = std::unique_ptr<pa_operation, PaOperationDeleter>;
using PaSimplePtr = std::unique_ptr<pa_simple, PaSimpleDeleter>;

namespace {

constexpr size_t kFramesPerRead = 960;
constexpr uint32_t kFragmentBytes
    = kFramesPerRead * SystemAudioCapture::kChannels * sizeof(float);

// Float32 at the capture rate, one 20 ms fragment per read.
struct CaptureSpec {
    pa_sample_spec sample { };
    pa_buffer_attr buffer { };
};

CaptureSpec make_capture_spec(uint32_t max_length)
{
    CaptureSpec spec;
    spec.sample.format = PA_SAMPLE_FLOAT32LE;
    spec.sample.rate = SystemAudioCapture::kSampleRate;
    spec.sample.channels = SystemAudioCapture::kChannels;
    spec.buffer.maxlength = max_length;
    spec.buffer.fragsize = kFragmentBytes;
    return spec;
}

// The mix is pulled every 10 ms; each application's stream buffers 20 ms
// against delivery jitter and never holds more than 200 ms.
constexpr size_t kMixFrames = SystemAudioCapture::kSampleRate / 100;
constexpr size_t kPrebufferFrames = 2 * kMixFrames;
constexpr size_t kMaxBufferedFrames = 20 * kMixFrames;

bool is_own_stream(const pa_proplist* properties)
{
    const char* pid = properties
        ? pa_proplist_gets(properties, PA_PROP_APPLICATION_PROCESS_ID)
        : nullptr;
    return pid && std::to_string(getpid()) == pid;
}

}

// Shares what the other applications play on the target sink (the default
// sink when none is named), leaving out Driscord's own playback — the voice
// call and the streams being watched — so viewers do not hear themselves.
// Every other application's sink input is recorded on its own through the
// sink's monitor (pa_stream_set_monitor_stream) and the streams are mixed.
// Streams that start, stop or move between sinks are followed through the
// PulseAudio subscription; so is a change of default sink.
class SystemAudioCaptureLinux : public SystemAudioCapture {
public:
    ~SystemAudioCaptureLinux() override { stop(); }

    bool start(const std::string& target_id, AudioCallback cb) override
    {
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

    void stop() override
    {
        if (!running_.exchange(false)) {
            return;
        }
        if (mix_thread_.joinable()) {
            mix_thread_.join();
        }
        teardown();
    }

    bool running() const override { return running_; }

private:
    struct InputStream {
        SystemAudioCaptureLinux* owner = nullptr;
        uint32_t sink_input = PA_INVALID_INDEX;
        pa_stream* stream = nullptr;
    };

    bool connect()
    {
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
        if (pa_context_connect(context_, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0
            || pa_threaded_mainloop_start(loop_) < 0) {
            LOG_ERROR() << "pa_context_connect failed: "
                        << pa_strerror(pa_context_errno(context_));
            return false;
        }

        pa_threaded_mainloop_lock(loop_);
        const bool ready = wait_until_ready() && resolve_target_blocking();
        if (ready) {
            pa_context_set_subscribe_callback(context_, &on_subscription, this);
            unref(pa_context_subscribe(context_,
                static_cast<pa_subscription_mask_t>(
                    PA_SUBSCRIPTION_MASK_SINK_INPUT | PA_SUBSCRIPTION_MASK_SERVER),
                nullptr, nullptr));
            scan_inputs();
        }
        pa_threaded_mainloop_unlock(loop_);
        return ready;
    }

    void teardown()
    {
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

    // Under the mainloop lock, on the calling thread.
    bool wait_until_ready()
    {
        for (;;) {
            const auto state = pa_context_get_state(context_);
            if (state == PA_CONTEXT_READY) {
                return true;
            }
            if (!PA_CONTEXT_IS_GOOD(state)) {
                LOG_ERROR() << "pa_context failed: "
                            << pa_strerror(pa_context_errno(context_));
                return false;
            }
            pa_threaded_mainloop_wait(loop_);
        }
    }

    bool wait_for(pa_operation* operation)
    {
        if (!operation) {
            return false;
        }
        while (pa_operation_get_state(operation) == PA_OPERATION_RUNNING) {
            pa_threaded_mainloop_wait(loop_);
        }
        pa_operation_unref(operation);
        return true;
    }

    static void unref(pa_operation* operation)
    {
        if (operation) {
            pa_operation_unref(operation);
        }
    }

    bool resolve_target_blocking()
    {
        std::string sink = target_name_;
        if (sink.empty()) {
            if (!wait_for(pa_context_get_server_info(context_, &on_server_info, this))) {
                return false;
            }
            sink = default_sink_;
        }
        if (sink.empty() || !wait_for(pa_context_get_sink_info_by_name(
                                context_, sink.c_str(), &on_sink_info, this))) {
            return false;
        }
        if (sink_index_ == PA_INVALID_INDEX) {
            LOG_ERROR() << "system audio: no sink named '" << sink << "'";
            return false;
        }
        return true;
    }

    // Mainloop thread: every current sink input is (re)considered.
    void scan_inputs()
    {
        unref(pa_context_get_sink_input_info_list(context_, &on_sink_input, this));
    }

    void consider(const pa_sink_input_info& info)
    {
        const bool wanted = info.sink == sink_index_ && !is_own_stream(info.proplist);
        const auto found = inputs_.find(info.index);
        if (wanted && found == inputs_.end()) {
            open_stream(info.index);
        } else if (!wanted && found != inputs_.end()) {
            close_stream(*found->second);
            inputs_.erase(found);
        }
    }

    void forget(uint32_t sink_input)
    {
        const auto found = inputs_.find(sink_input);
        if (found != inputs_.end()) {
            close_stream(*found->second);
            inputs_.erase(found);
        }
    }

    void open_stream(uint32_t sink_input)
    {
        const auto spec = make_capture_spec(static_cast<uint32_t>(-1));
        pa_stream* stream = pa_stream_new(context_, "screen_audio", &spec.sample, nullptr);
        if (!stream) {
            return;
        }
        auto input = std::make_unique<InputStream>(
            InputStream { .owner = this, .sink_input = sink_input, .stream = stream });
        pa_stream_set_monitor_stream(stream, sink_input);
        pa_stream_set_read_callback(stream, &on_read, input.get());
        const std::string monitor = std::to_string(monitor_index_);
        auto buffer = spec.buffer;
        buffer.fragsize = static_cast<uint32_t>(kMixFrames * kChannels * sizeof(float));
        if (pa_stream_connect_record(stream, monitor.c_str(), &buffer,
                static_cast<pa_stream_flags_t>(
                    PA_STREAM_DONT_MOVE | PA_STREAM_ADJUST_LATENCY))
            < 0) {
            LOG_WARNING() << "system audio: cannot record sink input " << sink_input
                          << ": " << pa_strerror(pa_context_errno(context_));
            pa_stream_set_read_callback(stream, nullptr, nullptr);
            pa_stream_unref(stream);
            return;
        }
        inputs_.emplace(sink_input, std::move(input));
    }

    void close_stream(InputStream& input)
    {
        if (input.stream) {
            pa_stream_set_read_callback(input.stream, nullptr, nullptr);
            pa_stream_disconnect(input.stream);
            pa_stream_unref(input.stream);
            input.stream = nullptr;
        }
        mixer_.remove(input.sink_input);
    }

    void mix_loop()
    {
        std::array<float, kMixFrames * kChannels> mixed { };
        auto next = std::chrono::steady_clock::now();
        while (running_) {
            next += std::chrono::milliseconds(10);
            std::this_thread::sleep_until(next);
            mixer_.pull(mixed.data(), kMixFrames);
            if (callback_) {
                callback_(mixed.data(), kMixFrames, kChannels);
            }
        }
    }

    static void on_context_state(pa_context*, void* self)
    {
        pa_threaded_mainloop_signal(static_cast<SystemAudioCaptureLinux*>(self)->loop_, 0);
    }

    static void on_server_info(pa_context*, const pa_server_info* info, void* data)
    {
        auto* self = static_cast<SystemAudioCaptureLinux*>(data);
        if (info && info->default_sink_name) {
            self->default_sink_ = info->default_sink_name;
        }
        pa_threaded_mainloop_signal(self->loop_, 0);
    }

    static void on_sink_info(pa_context*, const pa_sink_info* info, int eol, void* data)
    {
        auto* self = static_cast<SystemAudioCaptureLinux*>(data);
        if (eol == 0 && info) {
            self->sink_index_ = info->index;
            self->monitor_index_ = info->monitor_source;
        }
        pa_threaded_mainloop_signal(self->loop_, 0);
    }

    // After the default sink changed: follow it and start over.
    static void on_new_default_sink(pa_context*, const pa_sink_info* info, int eol, void* data)
    {
        auto* self = static_cast<SystemAudioCaptureLinux*>(data);
        if (eol != 0 || !info || info->index == self->sink_index_) {
            return;
        }
        self->sink_index_ = info->index;
        self->monitor_index_ = info->monitor_source;
        for (auto& [_, input] : self->inputs_) {
            self->close_stream(*input);
        }
        self->inputs_.clear();
        self->scan_inputs();
    }

    static void on_server_change(pa_context* context, const pa_server_info* info, void* data)
    {
        auto* self = static_cast<SystemAudioCaptureLinux*>(data);
        if (!info || !info->default_sink_name || self->default_sink_ == info->default_sink_name) {
            return;
        }
        self->default_sink_ = info->default_sink_name;
        unref(pa_context_get_sink_info_by_name(
            context, info->default_sink_name, &on_new_default_sink, self));
    }

    static void on_sink_input(pa_context*, const pa_sink_input_info* info, int eol, void* data)
    {
        if (eol == 0 && info) {
            static_cast<SystemAudioCaptureLinux*>(data)->consider(*info);
        }
    }

    static void on_subscription(pa_context* context,
        pa_subscription_event_type_t event, uint32_t index, void* data)
    {
        auto* self = static_cast<SystemAudioCaptureLinux*>(data);
        const auto facility = event & PA_SUBSCRIPTION_EVENT_FACILITY_MASK;
        const auto type = event & PA_SUBSCRIPTION_EVENT_TYPE_MASK;
        if (facility == PA_SUBSCRIPTION_EVENT_SERVER) {
            if (self->target_name_.empty()) {
                unref(pa_context_get_server_info(context, &on_server_change, self));
            }
            return;
        }
        if (facility != PA_SUBSCRIPTION_EVENT_SINK_INPUT) {
            return;
        }
        if (type == PA_SUBSCRIPTION_EVENT_REMOVE) {
            self->forget(index);
            return;
        }
        // New, or changed — which includes moving to another sink.
        unref(pa_context_get_sink_input_info(context, index, &on_sink_input, self));
    }

    static void on_read(pa_stream* stream, size_t, void* data)
    {
        auto* input = static_cast<InputStream*>(data);
        const void* samples = nullptr;
        size_t bytes = 0;
        while (pa_stream_readable_size(stream) > 0) {
            if (pa_stream_peek(stream, &samples, &bytes) < 0 || bytes == 0) {
                return;
            }
            // A hole in the stream carries no data but is dropped all the same.
            if (samples) {
                input->owner->mixer_.push(input->sink_input,
                    static_cast<const float*>(samples),
                    bytes / (sizeof(float) * kChannels));
            }
            pa_stream_drop(stream);
        }
    }

    AudioCallback callback_;
    std::string target_name_;
    std::atomic<bool> running_ { false };
    std::thread mix_thread_;
    SystemAudioMixer mixer_ { kPrebufferFrames, kMaxBufferedFrames };

    // Touched on the mainloop thread, or under its lock.
    pa_threaded_mainloop* loop_ = nullptr;
    pa_context* context_ = nullptr;
    std::string default_sink_;
    uint32_t sink_index_ = PA_INVALID_INDEX;
    uint32_t monitor_index_ = PA_INVALID_INDEX;
    std::unordered_map<uint32_t, std::unique_ptr<InputStream>> inputs_;
};

bool SystemAudioCapture::available()
{
    const auto spec = make_capture_spec(static_cast<uint32_t>(-1));
    int error = 0;
    PaSimplePtr test { pa_simple_new(nullptr, "driscord_probe", PA_STREAM_RECORD,
        "@DEFAULT_MONITOR@", "probe", &spec.sample, nullptr,
        &spec.buffer, &error) };
    return test != nullptr;
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create()
{
    return std::make_unique<SystemAudioCaptureLinux>();
}

template <typename F>
static bool pa_enumerate(const char* ctx_name, F&& issue_op)
{
    PaMainloopPtr ml { pa_mainloop_new() };
    if (!ml) {
        LOG_ERROR() << "pa_mainloop_new failed";
        return false;
    }

    PaContextPtr ctx { pa_context_new(pa_mainloop_get_api(ml.get()), ctx_name) };
    if (!ctx) {
        LOG_ERROR() << "pa_context_new failed";
        return false;
    }

    if (pa_context_connect(ctx.get(), nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0) {
        LOG_ERROR() << "pa_context_connect failed: "
                    << pa_strerror(pa_context_errno(ctx.get()));
        return false;
    }

    while (true) {
        pa_context_state_t state = pa_context_get_state(ctx.get());
        if (state == PA_CONTEXT_READY) {
            break;
        }
        if (!PA_CONTEXT_IS_GOOD(state)) {
            LOG_ERROR() << "pa_context bad state: "
                        << pa_strerror(pa_context_errno(ctx.get()));
            return false;
        }
        pa_mainloop_iterate(ml.get(), 1, nullptr);
    }

    PaOperationPtr op { issue_op(ctx.get()) };
    if (!op) {
        LOG_ERROR() << "PA operation could not be issued";
        return false;
    }

    while (pa_operation_get_state(op.get()) == PA_OPERATION_RUNNING) {
        pa_mainloop_iterate(ml.get(), 1, nullptr);
    }

    return true;
}

std::vector<AudioCaptureTarget> SystemAudioCapture::list_sinks()
{
    std::vector<AudioCaptureTarget> targets;

    static constexpr auto cb = [](pa_context*, const pa_sink_info* i, int is_last,
                                   void* ud) {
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
            AudioCaptureTarget { i->name, i->description });
    };

    pa_enumerate("driscord_sink_lister", [&](pa_context* ctx) {
        return pa_context_get_sink_info_list(ctx, cb, &targets);
    });

    return targets;
}

#endif
