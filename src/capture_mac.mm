#include "sysaudio/capture.hpp"

using namespace sysaudio;

#ifdef __APPLE__

#import <AppKit/AppKit.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudio/AudioHardware.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>

#include "platform.hpp"

#include <libproc.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
    using sysaudio::kFramesPer10ms;
    using sysaudio::kSampleRateHz;

    std::string utf8(NSString* text) {
        const char* bytes = text.UTF8String;
        return bytes ? bytes : "";
    }

    std::string describe(NSError* error) {
        if (!error)
            return "unknown error";
        return utf8(error.localizedDescription) + " (" + std::to_string(error.code) + ")";
    }

    bool wait(dispatch_semaphore_t done) {
        const auto timeout = std::chrono::nanoseconds(sysaudio::kSystemCaptureTimeout).count();
        return dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, timeout)) == 0;
    }

    bool same_or_sub_bundle(std::string_view bundle, std::string_view main) {
        return !main.empty() && bundle.starts_with(main) &&
               (bundle.size() == main.size() || bundle[main.size()] == '.');
    }

    pid_t parent_of(pid_t pid) {
        proc_bsdinfo info{};
        if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info))
            return 0;
        return static_cast<pid_t>(info.pbi_ppid);
    }

    enum class Match
    {
        BundleOrFamily,
        BundleAndFamily,
    };

    struct AppSource {
        std::string bundle;
        std::vector<pid_t> owners;
        Match match = Match::BundleOrFamily;
    };

    bool belongs(const AppSource& source, pid_t pid, std::string_view bundle) {
        if (pid == getpid())
            return false;
        const bool related = same_or_sub_bundle(bundle, source.bundle);
        const pid_t parent = parent_of(pid);
        const bool family =
            std::ranges::any_of(source.owners, [pid, parent](pid_t owner) { return pid == owner || parent == owner; });
        switch (source.match) {
            case Match::BundleOrFamily:
                return related || family;
            case Match::BundleAndFamily:
                return related && family;
        }
        LOG_ERROR() << "system audio: unknown process match " << static_cast<int>(source.match);
        return false;
    }

    constexpr std::array<std::string_view, 4> kChromiumBundles{"com.google.Chrome",
                                                               "org.chromium.Chromium",
                                                               "com.microsoft.edgemac",
                                                               "com.operasoftware.Opera"};

    std::vector<pid_t> running(const std::string& bundle) {
        std::vector<pid_t> pids;
        NSString* identifier = [NSString stringWithUTF8String:bundle.c_str()];
        if (!identifier)
            return pids;
        for (NSRunningApplication* app in [NSRunningApplication runningApplicationsWithBundleIdentifier:identifier])
            pids.push_back(app.processIdentifier);
        return pids;
    }

    std::optional<AppSource> app_source(std::string bundle, std::vector<pid_t> owners) {
        const auto chromium = std::ranges::find_if(kChromiumBundles, [&bundle](std::string_view prefix) {
            return bundle.starts_with(prefix);
        });
        if (chromium == kChromiumBundles.end())
            return AppSource{.bundle = std::move(bundle), .owners = std::move(owners), .match = Match::BundleOrFamily};
        if (const auto pwa = bundle.find(".app."); pwa != std::string::npos) {
            owners = running(bundle.substr(0, pwa));
            if (owners.size() != 1) {
                LOG_WARNING() << "system audio: cannot tell which browser runs " << bundle
                              << ", so its sound is not shared";
                return std::nullopt;
            }
        }
        return AppSource{.bundle = std::string(*chromium),
                         .owners = std::move(owners),
                         .match = Match::BundleAndFamily};
    }

    std::optional<AppSource> process_source(const std::string& id) {
        pid_t pid = 0;
        const auto [end, error] = std::from_chars(id.data(), id.data() + id.size(), pid);
        if (error != std::errc{} || end != id.data() + id.size() || pid <= 0) {
            LOG_WARNING() << "system audio: invalid process id '" << id << "'";
            return std::nullopt;
        }
        if (pid == getpid()) {
            LOG_INFO() << "system audio: the window is the host's, so its sound is not shared";
            return std::nullopt;
        }
        NSRunningApplication* app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
        std::string bundle = utf8(app.bundleIdentifier);
        if (bundle.empty())
            return AppSource{.bundle = {}, .owners = {pid}, .match = Match::BundleOrFamily};
        LOG_INFO() << "system audio: capturing " << bundle << " of process " << pid;
        return app_source(std::move(bundle), {pid});
    }

    std::optional<AppSource> application_source(const std::string& id) {
        if (id.empty() || id == utf8(NSBundle.mainBundle.bundleIdentifier)) {
            LOG_WARNING() << "system audio: application '" << id << "' cannot be captured";
            return std::nullopt;
        }
        LOG_INFO() << "system audio: capturing application " << id;
        return app_source(id, running(id));
    }

    constexpr AudioObjectPropertyAddress global(AudioObjectPropertySelector selector) {
        return {selector, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    }

    template<typename T>
    std::optional<T> property(AudioObjectID object, AudioObjectPropertySelector selector) {
        const auto address = global(selector);
        T value{};
        UInt32 size = sizeof(value);
        if (AudioObjectGetPropertyData(object, &address, 0, nullptr, &size, &value) != noErr || size != sizeof(value))
            return std::nullopt;
        return value;
    }

    std::vector<AudioObjectID> process_objects() {
        const auto address = global(kAudioHardwarePropertyProcessObjectList);
        UInt32 size = 0;
        if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &address, 0, nullptr, &size) != noErr)
            return {};
        std::vector<AudioObjectID> objects(size / sizeof(AudioObjectID));
        if (objects.empty() ||
            AudioObjectGetPropertyData(kAudioObjectSystemObject, &address, 0, nullptr, &size, objects.data()) != noErr)
            return {};
        objects.resize(size / sizeof(AudioObjectID));
        return objects;
    }

    NSString* echo_output_uid(const std::string& id) {
        AudioObjectID chosen = kAudioObjectUnknown;
        if (id == sysaudio::kDefaultAudioDeviceId) {
            chosen = property<AudioObjectID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice)
                         .value_or(kAudioObjectUnknown);
        } else {
            const auto address = global(kAudioHardwarePropertyDevices);
            UInt32 size = 0;
            if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &address, 0, nullptr, &size) != noErr)
                return nil;
            std::vector<AudioObjectID> devices(size / sizeof(AudioObjectID));
            if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &address, 0, nullptr, &size, devices.data()) !=
                noErr)
                return nil;
            std::unordered_map<std::string, size_t> ordinals;
            for (const auto device : devices) {
                const AudioObjectPropertyAddress streams{kAudioDevicePropertyStreams,
                                                         kAudioObjectPropertyScopeOutput,
                                                         kAudioObjectPropertyElementMain};
                UInt32 bytes = 0;
                if (AudioObjectGetPropertyDataSize(device, &streams, 0, nullptr, &bytes) != noErr || bytes == 0)
                    continue;
                const auto label = property<CFStringRef>(device, kAudioObjectPropertyName);
                if (!label || !*label)
                    continue;
                const std::string name = utf8((__bridge NSString*) *label);
                CFRelease(*label);
                if (id == sysaudio::detail::device_id(name, ordinals[name]++)) {
                    chosen = device;
                    break;
                }
            }
        }
        const auto uid = property<CFStringRef>(chosen, kAudioDevicePropertyDeviceUID);
        return uid && *uid ? [(NSString*) *uid autorelease] : nil;
    }

    std::string process_bundle(AudioObjectID object) {
        const auto bundle = property<CFStringRef>(object, kAudioProcessPropertyBundleID);
        if (!bundle || !*bundle)
            return {};
        std::string text = utf8((__bridge NSString*) *bundle);
        CFRelease(*bundle);
        return text;
    }

    NSArray<NSNumber*>* tapped_objects(const AppSource& source) {
        NSMutableArray<NSNumber*>* objects = [NSMutableArray array];
        for (const AudioObjectID object : process_objects()) {
            const auto pid = property<pid_t>(object, kAudioProcessPropertyPID);
            if (pid && belongs(source, *pid, process_bundle(object)))
                [objects addObject:@(object)];
        }
        return objects;
    }

    NSRunningApplication* application(pid_t pid) {
        NSRunningApplication* app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
        if (!app.bundleIdentifier || app.activationPolicy == NSApplicationActivationPolicyProhibited)
            return nil;
        return app;
    }

    std::optional<AudioCaptureTarget>
    application_of(pid_t pid, const std::string& bundle, NSArray<NSRunningApplication*>* apps) {
        NSRunningApplication* owner = application(pid);
        if (!owner)
            owner = application(parent_of(pid));
        for (NSRunningApplication* app in apps) {
            if (!owner && app.activationPolicy != NSApplicationActivationPolicyProhibited &&
                same_or_sub_bundle(bundle, utf8(app.bundleIdentifier)))
                owner = app;
        }
        if (owner) {
            const std::string name = utf8(owner.localizedName);
            const std::string id = utf8(owner.bundleIdentifier);
            return AudioCaptureTarget{.scope = AudioCaptureScope::Application,
                                      .id = id,
                                      .name = name.empty() ? id : name};
        }
        if (bundle.empty())
            return std::nullopt;
        const std::string name = utf8([NSRunningApplication runningApplicationWithProcessIdentifier:pid].localizedName);
        return AudioCaptureTarget{.scope = AudioCaptureScope::Application,
                                  .id = bundle,
                                  .name = name.empty() ? bundle : name};
    }

    std::vector<AudioCaptureTarget> playing_applications() {
        const std::string own = utf8(NSBundle.mainBundle.bundleIdentifier);
        NSArray<NSRunningApplication*>* apps = NSWorkspace.sharedWorkspace.runningApplications;
        std::vector<AudioCaptureTarget> targets;
        for (const AudioObjectID object : process_objects()) {
            const auto pid = property<pid_t>(object, kAudioProcessPropertyPID);
            if (!pid || *pid == getpid() ||
                property<UInt32>(object, kAudioProcessPropertyIsRunningOutput).value_or(0) == 0)
                continue;
            auto target = application_of(*pid, process_bundle(object), apps);
            if (!target || target->id == own ||
                std::ranges::find(targets, target->id, &AudioCaptureTarget::id) != targets.end())
                continue;
            targets.push_back(std::move(*target));
        }
        std::ranges::sort(targets, {}, &AudioCaptureTarget::name);
        return targets;
    }
} // namespace

@interface SysAudioStreamOutput : NSObject <SCStreamOutput>
- (instancetype)initWithCallback:(SystemAudioCapture::AudioCallback)callback;
@end

@implementation SysAudioStreamOutput {
    SystemAudioCapture::AudioCallback _callback;
    std::vector<uint8_t> _listStorage;
    SystemAudioFramer _framer;
}

- (instancetype)initWithCallback:(SystemAudioCapture::AudioCallback)callback {
    if ((self = [super init]))
        _callback = std::move(callback);
    return self;
}

- (void)stream:(SCStream*)stream didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer ofType:(SCStreamOutputType)type {
    if (type != SCStreamOutputTypeAudio || !_callback)
        return;

    const CMFormatDescriptionRef formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer);
    const AudioStreamBasicDescription* asbd =
        formatDesc ? CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) : nullptr;
    if (!asbd || asbd->mChannelsPerFrame == 0 || asbd->mBitsPerChannel != 32 ||
        !(asbd->mFormatFlags & kAudioFormatFlagIsFloat))
        return;
    const size_t frames = static_cast<size_t>(CMSampleBufferGetNumSamples(sampleBuffer));
    if (frames == 0)
        return;

    size_t listSize = 0;
    if (CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sampleBuffer,
                                                                &listSize,
                                                                nullptr,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                0,
                                                                nullptr) != noErr)
        return;
    _listStorage.resize(listSize);
    auto* list = reinterpret_cast<AudioBufferList*>(_listStorage.data());
    CMBlockBufferRef retained = nullptr;
    if (CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sampleBuffer,
                                                                nullptr,
                                                                list,
                                                                listSize,
                                                                nullptr,
                                                                nullptr,
                                                                0,
                                                                &retained) != noErr)
        return;

    const size_t channels = asbd->mChannelsPerFrame;
    const bool planar = (asbd->mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    const size_t samplesPerBuffer = planar ? frames : frames * channels;
    const size_t buffersNeeded = planar ? channels : 1;
    bool complete = list->mNumberBuffers >= buffersNeeded;
    for (size_t b = 0; complete && b < buffersNeeded; ++b) {
        complete = list->mBuffers[b].mData != nullptr &&
                   reinterpret_cast<uintptr_t>(list->mBuffers[b].mData) % alignof(float) == 0 &&
                   list->mBuffers[b].mDataByteSize >= samplesPerBuffer * sizeof(float);
    }
    if (complete) {
        SystemAudioFramer::Channels sources{};
        for (size_t out = 0; out < sources.size(); ++out) {
            const size_t channel = std::min(out, channels - 1);
            sources[out] = planar ? static_cast<const float*>(list->mBuffers[channel].mData)
                                  : static_cast<const float*>(list->mBuffers[0].mData) + channel;
        }
        _framer.push(sources, planar ? 1 : channels, frames, _callback);
    }
    if (retained)
        CFRelease(retained);
}

@end

namespace {
    struct Completion {
        Completion()
            : done(dispatch_semaphore_create(0)) {}

        ~Completion() {
            [content release];
            dispatch_release(done);
        }

        Completion(const Completion&) = delete;
        Completion& operator=(const Completion&) = delete;

        dispatch_semaphore_t const done;
        SCShareableContent* content = nil;
        std::string error;
    };

    class SckAudio final {
    public:
        SckAudio(SCStream* stream, SysAudioStreamOutput* output, dispatch_queue_t queue);
        ~SckAudio();
        SckAudio(const SckAudio&) = delete;
        SckAudio& operator=(const SckAudio&) = delete;

        static std::unique_ptr<SckAudio> start(const AppSource* source, SystemAudioCapture::AudioCallback callback);

    private:
        bool run();

        SCStream* const stream_;
        SysAudioStreamOutput* const output_;
        dispatch_queue_t const queue_;
    };

    SckAudio::SckAudio(SCStream* stream, SysAudioStreamOutput* output, dispatch_queue_t queue)
        : stream_(stream)
        , output_(output)
        , queue_(queue) {}

    SckAudio::~SckAudio() {
        const auto stopped = std::make_shared<Completion>();
        [stream_ stopCaptureWithCompletionHandler:^(NSError*) {
          dispatch_semaphore_signal(stopped->done);
        }];
        if (!wait(stopped->done))
            LOG_WARNING() << "system audio: ScreenCaptureKit did not stop in time";
        [stream_ removeStreamOutput:output_ type:SCStreamOutputTypeScreen error:nil];
        [stream_ removeStreamOutput:output_ type:SCStreamOutputTypeAudio error:nil];
        [stream_ release];
        dispatch_sync_f(queue_, nullptr, [](void*) {});
        [output_ release];
        dispatch_release(queue_);
    }

    std::unique_ptr<SckAudio> SckAudio::start(const AppSource* source, SystemAudioCapture::AudioCallback callback) {
        const auto listed = std::make_shared<Completion>();
        [SCShareableContent getShareableContentWithCompletionHandler:^(SCShareableContent* content, NSError* error) {
          listed->content = [content retain];
          if (!content)
              listed->error = describe(error);
          dispatch_semaphore_signal(listed->done);
        }];
        if (!wait(listed->done)) {
            LOG_ERROR() << "system audio: ScreenCaptureKit did not list the applications in time";
            return nullptr;
        }
        SCDisplay* display = listed->content.displays.firstObject;
        if (!display) {
            LOG_ERROR() << "system audio: ScreenCaptureKit lists no display: " << listed->error;
            return nullptr;
        }
        NSMutableArray<SCRunningApplication*>* apps = [NSMutableArray array];
        for (SCRunningApplication* app in listed->content.applications) {
            if (source ? belongs(*source, app.processID, utf8(app.bundleIdentifier)) : app.processID == getpid())
                [apps addObject:app];
        }
        if (source && apps.count == 0) {
            LOG_WARNING() << "system audio: ScreenCaptureKit lists no application to capture";
            return nullptr;
        }
        SCContentFilter* filter =
            source ? [[SCContentFilter alloc] initWithDisplay:display includingApplications:apps exceptingWindows:@[]]
                   : [[SCContentFilter alloc] initWithDisplay:display excludingApplications:apps exceptingWindows:@[]];
        SCStreamConfiguration* config = [[SCStreamConfiguration alloc] init];
        config.capturesAudio = YES;
        config.excludesCurrentProcessAudio = YES;
        config.sampleRate = kSampleRateHz;
        config.channelCount = static_cast<NSInteger>(sysaudio::kSystemAudioChannels);
        config.width = 2;
        config.height = 2;
        config.minimumFrameInterval = CMTimeMake(1, 1);
        auto capture = std::make_unique<SckAudio>(
            [[SCStream alloc] initWithFilter:filter configuration:config delegate:nil],
            [[SysAudioStreamOutput alloc] initWithCallback:std::move(callback)],
            dispatch_queue_create(
                "sysaudio.system-audio",
                dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0)));
        [filter release];
        [config release];
        if (!capture->run())
            return nullptr;
        return capture;
    }

    bool SckAudio::run() {
        NSError* error = nil;
        if (![stream_ addStreamOutput:output_ type:SCStreamOutputTypeAudio sampleHandlerQueue:queue_ error:&error] ||
            ![stream_ addStreamOutput:output_ type:SCStreamOutputTypeScreen sampleHandlerQueue:queue_ error:&error]) {
            LOG_ERROR() << "system audio: ScreenCaptureKit rejected the output: " << describe(error);
            return false;
        }
        const auto started = std::make_shared<Completion>();
        [stream_ startCaptureWithCompletionHandler:^(NSError* failure) {
          if (failure)
              started->error = describe(failure);
          dispatch_semaphore_signal(started->done);
        }];
        if (!wait(started->done)) {
            LOG_ERROR() << "system audio: ScreenCaptureKit did not start in time";
            return false;
        }
        if (!started->error.empty()) {
            LOG_ERROR() << "system audio: ScreenCaptureKit did not start: " << started->error;
            return false;
        }
        return true;
    }

    class TapReceiver final {
    public:
        explicit TapReceiver(SystemAudioCapture::AudioCallback callback);

        ~TapReceiver() {
            if (converter_)
                AudioConverterDispose(converter_);
        }
        void set_rate(int rate_hz) noexcept;
        void receive(const AudioBufferList& input);
        void detach();

    private:
        void resample(size_t chunk);

        std::mutex mutex_;
        SystemAudioCapture::AudioCallback callback_;
        std::atomic<int> rate_hz_{0};
        int input_rate_hz_ = 0;
        AudioConverterRef converter_ = nullptr;
        std::vector<float> pending_;
        size_t pending_frames_ = 0;
        std::array<float, SystemAudioFramer::kSamplesPerFrame> resampled_{};
        SystemAudioFramer framer_;
    };

    TapReceiver::TapReceiver(SystemAudioCapture::AudioCallback callback)
        : callback_(std::move(callback)) {}

    void TapReceiver::set_rate(int rate_hz) noexcept { rate_hz_.store(rate_hz, std::memory_order_relaxed); }

    void TapReceiver::detach() {
        std::scoped_lock lock(mutex_);
        callback_ = nullptr;
    }

    void TapReceiver::receive(const AudioBufferList& input) {
        std::scoped_lock lock(mutex_);
        if (!callback_ || input.mNumberBuffers == 0)
            return;
        const bool planar = input.mNumberBuffers > 1;
        const size_t stride = planar ? 1 : input.mBuffers[0].mNumberChannels;
        if (stride == 0)
            return;
        const size_t frames = input.mBuffers[0].mDataByteSize / (sizeof(float) * stride);
        SystemAudioFramer::Channels sources{};
        for (size_t channel = 0; channel < sources.size(); ++channel) {
            const AudioBuffer& buffer =
                input.mBuffers[planar ? std::min<size_t>(channel, input.mNumberBuffers - 1) : 0];
            if (!buffer.mData || buffer.mDataByteSize < frames * stride * sizeof(float))
                return;
            sources[channel] = static_cast<const float*>(buffer.mData) + (planar ? 0 : std::min(channel, stride - 1));
        }
        const int rate = rate_hz_.load(std::memory_order_relaxed);
        if (rate < 8000 || rate > 384000)
            return;
        const size_t chunk = static_cast<size_t>(rate / 100);
        if (rate != input_rate_hz_) {
            pending_frames_ = 0;
            framer_.reset();
            if (converter_)
                AudioConverterDispose(converter_);
            converter_ = nullptr;
            input_rate_hz_ = 0;
            if (rate != kSampleRateHz) {
                AudioStreamBasicDescription from{static_cast<double>(rate),
                                                 kAudioFormatLinearPCM,
                                                 kAudioFormatFlagsNativeFloatPacked,
                                                 8,
                                                 1,
                                                 8,
                                                 2,
                                                 32,
                                                 0};
                auto to = from;
                to.mSampleRate = kSampleRateHz;
                if (AudioConverterNew(&from, &to, &converter_) != noErr)
                    return;
                pending_.resize(chunk * 2);
            }
            input_rate_hz_ = rate;
        }
        if (!converter_) {
            framer_.push(sources, stride, frames, callback_);
            return;
        }
        for (size_t frame = 0; frame < frames; ++frame) {
            for (size_t c = 0; c < sources.size(); ++c) pending_[pending_frames_ * 2 + c] = sources[c][frame * stride];
            if (++pending_frames_ == chunk) {
                pending_frames_ = 0;
                resample(chunk);
            }
        }
    }

    void TapReceiver::resample(size_t chunk) {
        struct Input {
            float* data;
            UInt32 left;
        } input{pending_.data(), static_cast<UInt32>(chunk)};
        auto read = [](AudioConverterRef,
                       UInt32* count,
                       AudioBufferList* buffers,
                       AudioStreamPacketDescription**,
                       void* context) -> OSStatus {
            auto& in = *static_cast<Input*>(context);
            *count = std::min(*count, in.left);
            if (!*count)
                return 1; // Temporary starvation, not end of stream.
            buffers->mNumberBuffers = 1;
            buffers->mBuffers[0] = {2, *count * 8, in.data};
            in.data += *count * 2;
            in.left -= *count;
            return noErr;
        };
        for (;;) {
            UInt32 frames = kFramesPer10ms;
            AudioBufferList out{1, {{2, sizeof(resampled_), resampled_.data()}}};
            const OSStatus status = AudioConverterFillComplexBuffer(converter_, read, &input, &frames, &out, nullptr);
            if (status != noErr && status != 1)
                return;
            framer_.push(resampled_.data(), frames, 2, callback_);
            if (status || !frames || !input.left)
                return;
        }
    }

    OSStatus deliver(AudioObjectID,
                     const AudioTimeStamp*,
                     const AudioBufferList* input,
                     const AudioTimeStamp*,
                     AudioBufferList*,
                     const AudioTimeStamp*,
                     void* receiver) {
        if (input)
            static_cast<TapReceiver*>(receiver)->receive(*input);
        return noErr;
    }

    class ProcessTap final {
    public:
        ProcessTap(AppSource source,
                   SystemAudioCapture::AudioCallback callback,
                   std::optional<std::string> output = {});
        ~ProcessTap();
        ProcessTap(const ProcessTap&) = delete;
        ProcessTap& operator=(const ProcessTap&) = delete;

        static std::shared_ptr<ProcessTap> start(AppSource source, SystemAudioCapture::AudioCallback callback);
        static std::shared_ptr<ProcessTap> start_output(std::string id, SystemAudioCapture::AudioCallback callback);

    private:
        enum class State
        {
            Opening,
            Running,
            Failed,
        };

        bool create();
        static std::shared_ptr<ProcessTap> start_tap(std::shared_ptr<ProcessTap> tap);
        void open();
        void refresh();
        void sync_rate();
        std::array<std::pair<AudioObjectID, AudioObjectPropertySelector>, 4> listened() const;

        const AppSource source_;
        const std::optional<std::string> output_;
        std::unique_ptr<TapReceiver> receiver_;
        dispatch_queue_t const queue_;
        dispatch_semaphore_t const opened_;
        State state_ = State::Opening;
        CATapDescription* description_ = nil;
        AudioObjectID tap_ = kAudioObjectUnknown;
        AudioObjectID aggregate_ = kAudioObjectUnknown;
        AudioDeviceIOProcID io_proc_ = nullptr;
        AudioObjectPropertyListenerBlock listener_ = nil;
    };

    ProcessTap::ProcessTap(AppSource source,
                           SystemAudioCapture::AudioCallback callback,
                           std::optional<std::string> output)
        : source_(std::move(source))
        , output_(std::move(output))
        , receiver_(std::make_unique<TapReceiver>(std::move(callback)))
        , queue_(dispatch_queue_create(
              "sysaudio.system-audio-tap",
              dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0)))
        , opened_(dispatch_semaphore_create(0)) {}

    ProcessTap::~ProcessTap() {
        if (listener_) {
            for (const auto& [object, selector] : listened()) {
                const auto address = global(selector);
                AudioObjectRemovePropertyListenerBlock(object, &address, queue_, listener_);
            }
            Block_release(listener_);
        }
        receiver_->detach();
        bool released = true;
        if (io_proc_) {
            released = AudioDeviceStop(aggregate_, io_proc_) == noErr;
            released = AudioDeviceDestroyIOProcID(aggregate_, io_proc_) == noErr && released;
        }
        if (aggregate_ != kAudioObjectUnknown)
            AudioHardwareDestroyAggregateDevice(aggregate_);
        if (tap_ != kAudioObjectUnknown) {
            if (@available(macOS 14.2, *))
                AudioHardwareDestroyProcessTap(tap_);
        }
        [description_ release];
        dispatch_release(opened_);
        dispatch_release(queue_);
        if (!released) {
            LOG_WARNING() << "system audio: Core Audio did not release the tap's IO, so its receiver stays behind";
            (void) receiver_.release();
        }
    }

    std::shared_ptr<ProcessTap> ProcessTap::start(AppSource source, SystemAudioCapture::AudioCallback callback) {
        const auto tap = std::make_shared<ProcessTap>(std::move(source), std::move(callback));
        return start_tap(tap);
    }

    std::shared_ptr<ProcessTap> ProcessTap::start_output(std::string id, SystemAudioCapture::AudioCallback callback) {
        return start_tap(std::make_shared<ProcessTap>(AppSource{}, std::move(callback), std::move(id)));
    }

    std::shared_ptr<ProcessTap> ProcessTap::start_tap(std::shared_ptr<ProcessTap> tap) {
        if (!tap->create())
            return nullptr;
        dispatch_async(tap->queue_, ^{
          tap->open();
        });
        if (!wait(tap->opened_)) {
            LOG_WARNING() << "system audio: Core Audio did not start the tap in time; macOS may still be asking to "
                             "allow System Audio Recording";
            tap->receiver_->detach();
            return nullptr;
        }
        if (tap->state_ != State::Running)
            return nullptr;
        const std::weak_ptr<ProcessTap> weak = tap;
        AudioObjectPropertyListenerBlock listener = Block_copy(^(UInt32, const AudioObjectPropertyAddress*) {
          if (const auto alive = weak.lock())
              alive->refresh();
        });
        tap->listener_ = listener;
        for (const auto& [object, selector] : tap->listened()) {
            const auto address = global(selector);
            if (const OSStatus status = AudioObjectAddPropertyListenerBlock(object, &address, tap->queue_, listener);
                status != noErr)
                LOG_WARNING() << "system audio: cannot follow tap property " << selector << ": " << status;
        }
        dispatch_async(tap->queue_, ^{
          const auto address = global(kAudioHardwarePropertyProcessObjectList);
          listener(1, &address);
        });
        return tap;
    }

    std::array<std::pair<AudioObjectID, AudioObjectPropertySelector>, 4> ProcessTap::listened() const {
        return {{
            {kAudioObjectSystemObject, kAudioHardwarePropertyProcessObjectList},
            {tap_, kAudioTapPropertyFormat},
            {aggregate_, kAudioDevicePropertyNominalSampleRate},
            {kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice},
        }};
    }

    bool ProcessTap::create() {
        NSArray<NSNumber*>* objects = output_ ? @[] : tapped_objects(source_);
        if (objects.count == 0)
            LOG_INFO() << "system audio: the application plays nothing yet, so its share starts silent";
        if (output_) {
            NSString* uid = echo_output_uid(*output_);
            if (!uid)
                return false;
            description_ = [[CATapDescription alloc] initExcludingProcesses:@[] andDeviceUID:uid withStream:0];
        } else {
            description_ = [[CATapDescription alloc] initStereoMixdownOfProcesses:objects];
        }
        description_.name = output_ ? @"Sysaudio echo reference" : @"Sysaudio screen share";
        description_.privateTap = YES;
        description_.muteBehavior = CATapUnmuted;
        OSStatus status = kAudioHardwareUnsupportedOperationError;
        if (@available(macOS 14.2, *))
            status = AudioHardwareCreateProcessTap(description_, &tap_);
        if (status != noErr || tap_ == kAudioObjectUnknown) {
            LOG_WARNING() << "system audio: cannot create a process tap: " << status;
            tap_ = kAudioObjectUnknown;
            return false;
        }
        NSDictionary* properties = @{
            @kAudioAggregateDeviceNameKey: @"Sysaudio screen share",
            @kAudioAggregateDeviceUIDKey: [NSUUID UUID].UUIDString,
            @kAudioAggregateDeviceIsPrivateKey: @YES,
            @kAudioAggregateDeviceTapAutoStartKey: @NO,
            @kAudioAggregateDeviceTapListKey: @[@{
                @kAudioSubTapUIDKey: description_.UUID.UUIDString,
                @kAudioSubTapDriftCompensationKey: @YES,
            }],
        };
        status = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef) properties, &aggregate_);
        if (status != noErr || aggregate_ == kAudioObjectUnknown) {
            LOG_WARNING() << "system audio: cannot create the tap's aggregate device: " << status;
            aggregate_ = kAudioObjectUnknown;
            return false;
        }
        sync_rate();
        return true;
    }

    void ProcessTap::open() {
        OSStatus status = AudioDeviceCreateIOProcID(aggregate_, &deliver, receiver_.get(), &io_proc_);
        if (status != noErr)
            io_proc_ = nullptr;
        else
            status = AudioDeviceStart(aggregate_, io_proc_);
        if (status != noErr)
            LOG_WARNING() << "system audio: cannot start the process tap: " << status;
        state_ = status == noErr ? State::Running : State::Failed;
        dispatch_semaphore_signal(opened_);
    }

    void ProcessTap::refresh() {
        @autoreleasepool {
            sync_rate();
            if (output_) {
                NSString* uid = echo_output_uid(*output_);
                if (uid && ![uid isEqualToString:description_.deviceUID]) {
                    description_.deviceUID = uid;
                    const auto address = global(kAudioTapPropertyDescription);
                    CATapDescription* description = description_;
                    if (const OSStatus status =
                            AudioObjectSetPropertyData(tap_, &address, 0, nullptr, sizeof(description), &description);
                        status != noErr)
                        LOG_WARNING() << "echo reference: cannot follow the output device: " << status;
                }
                return;
            }
            NSArray<NSNumber*>* objects = tapped_objects(source_);
            if ([[NSSet setWithArray:objects] isEqualToSet:[NSSet setWithArray:description_.processes]])
                return;
            description_.processes = objects;
            const auto address = global(kAudioTapPropertyDescription);
            CATapDescription* description = description_;
            if (const OSStatus status =
                    AudioObjectSetPropertyData(tap_, &address, 0, nullptr, sizeof(description), &description);
                status != noErr)
                LOG_WARNING() << "system audio: cannot update the tapped processes: " << status;
        }
    }

    void ProcessTap::sync_rate() {
        const auto format = property<AudioStreamBasicDescription>(tap_, kAudioTapPropertyFormat);
        if (!format || format->mFormatID != kAudioFormatLinearPCM ||
            !(format->mFormatFlags & kAudioFormatFlagIsFloat) || format->mBitsPerChannel != 32 ||
            format->mSampleRate <= 0) {
            LOG_WARNING() << "system audio: the process tap has no 32-bit float format";
            receiver_->set_rate(0);
            return;
        }
        const Float64 tap_rate = format->mSampleRate;
        const auto address = global(kAudioDevicePropertyNominalSampleRate);
        if (property<Float64>(aggregate_, kAudioDevicePropertyNominalSampleRate) != tap_rate)
            AudioObjectSetPropertyData(aggregate_, &address, 0, nullptr, sizeof(tap_rate), &tap_rate);
        const Float64 rate = property<Float64>(aggregate_, kAudioDevicePropertyNominalSampleRate).value_or(0);
        if (rate != tap_rate)
            LOG_WARNING() << "system audio: the tap plays at " << tap_rate << " Hz, its device runs at " << rate
                          << " Hz";
        receiver_->set_rate(static_cast<int>(rate));
    }

    class SystemAudioCaptureMac final : public SystemAudioCapture {
    public:
        ~SystemAudioCaptureMac() override;

        bool start(AudioCaptureScope scope, const std::string& id, AudioCallback cb) override;
        bool own_audio_excluded() const override;
        void stop() override;

    private:
        bool start_application(const std::optional<AppSource>& source, AudioCallback cb);

        std::unique_ptr<SckAudio> screen_capture_kit_;
        std::shared_ptr<ProcessTap> tap_;
    };

    SystemAudioCaptureMac::~SystemAudioCaptureMac() { stop(); }

    bool SystemAudioCaptureMac::own_audio_excluded() const { return false; }

    bool SystemAudioCaptureMac::start(AudioCaptureScope scope, const std::string& id, AudioCallback cb) {
        if (!cb)
            return false;
        if (screen_capture_kit_ || tap_)
            return true;
        @autoreleasepool {
            switch (scope) {
                case AudioCaptureScope::Everything:
                    screen_capture_kit_ = SckAudio::start(nullptr, std::move(cb));
                    return screen_capture_kit_ != nullptr;
                case AudioCaptureScope::Process:
                    return start_application(process_source(id), std::move(cb));
                case AudioCaptureScope::Application:
                    return start_application(application_source(id), std::move(cb));
                case AudioCaptureScope::Device:
                    LOG_INFO() << "system audio: macOS captures applications, not an output device";
                    return false;
                case AudioCaptureScope::EchoReference:
                    if (@available(macOS 14.2, *)) {
                        tap_ = ProcessTap::start_output(id, std::move(cb));
                        return tap_ != nullptr;
                    }
                    LOG_WARNING() << "system echo reference needs macOS 14.2 or later";
                    return false;
            }
            LOG_ERROR() << "system audio: unknown capture scope " << static_cast<int>(scope);
            return false;
        }
    }

    bool SystemAudioCaptureMac::start_application(const std::optional<AppSource>& source, AudioCallback cb) {
        if (!source)
            return false;
        if (@available(macOS 14.2, *)) {
            tap_ = ProcessTap::start(*source, std::move(cb));
            return tap_ != nullptr;
        }
        screen_capture_kit_ = SckAudio::start(&*source, std::move(cb));
        return screen_capture_kit_ != nullptr;
    }

    void SystemAudioCaptureMac::stop() {
        @autoreleasepool {
            screen_capture_kit_.reset();
            tap_.reset();
        }
    }
} // namespace

std::vector<AudioCaptureTarget> SystemAudioCapture::list_targets() {
    if (@available(macOS 14.2, *)) {
        @autoreleasepool {
            return playing_applications();
        }
    }
    return {};
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create() { return std::make_unique<SystemAudioCaptureMac>(); }

#endif
