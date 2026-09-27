#include "system_audio_capture.hpp"

#ifdef __linux__

#include <atomic>
#include <thread>

#include <pulse/error.h>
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

}

class SystemAudioCaptureLinux : public SystemAudioCapture {
public:
    ~SystemAudioCaptureLinux() override { stop(); }

    bool start(const std::string& target_id, AudioCallback cb) override
    {
        if (running_) {
            return true;
        }

        callback_ = std::move(cb);

        const auto spec = make_capture_spec(kFragmentBytes * 4);
        const std::string source = target_id.empty()
            ? std::string("@DEFAULT_MONITOR@")
            : target_id + ".monitor";

        int error = 0;
        pa_.reset(pa_simple_new(nullptr, "driscord", PA_STREAM_RECORD,
            source.c_str(), "screen_audio", &spec.sample, nullptr,
            &spec.buffer, &error));

        if (!pa_) {
            LOG_ERROR() << "pa_simple_new failed: " << pa_strerror(error);
            return false;
        }

        running_ = true;
        thread_ = std::thread([this] { capture_loop(); });
        return true;
    }

    void stop() override
    {
        if (!running_) {
            return;
        }
        running_ = false;

        if (thread_.joinable()) {
            thread_.join();
        }

        pa_.reset();
    }

    bool running() const override { return running_; }

private:
    void capture_loop()
    {
        constexpr size_t kBufSize = kFramesPerRead * kChannels;
        float buf[kBufSize];

        while (running_) {
            int error = 0;
            if (pa_simple_read(pa_.get(), buf, sizeof(buf), &error) < 0) {
                LOG_ERROR() << "pa_simple_read failed: " << pa_strerror(error);
                break;
            }
            if (callback_) {
                callback_(buf, kFramesPerRead, kChannels);
            }
        }
    }

    AudioCallback callback_;
    std::atomic<bool> running_ { false };
    PaSimplePtr pa_;
    std::thread thread_;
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
