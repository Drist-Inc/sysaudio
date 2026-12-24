#include "sysaudio/device.hpp"

#ifdef __APPLE__

#include "platform.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/AudioHardware.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
    constexpr UInt32 kMinRenderSliceFrames = 4096;

    bool is_default_id(std::string_view id) noexcept { return id.empty() || id == sysaudio::kDefaultAudioDeviceId; }

    int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    std::string cfstring_to_utf8(CFStringRef str) {
        if (!str) {
            return {};
        }
        const CFIndex len = CFStringGetLength(str);
        const CFIndex max_bytes = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
        if (max_bytes <= 1) {
            return {};
        }
        std::string out(static_cast<size_t>(max_bytes), '\0');
        if (!CFStringGetCString(str, out.data(), max_bytes, kCFStringEncodingUTF8)) {
            return {};
        }
        out.resize(std::strlen(out.c_str()));
        return out;
    }

    template<typename T>
    std::optional<T> get_property(AudioObjectID obj,
                                  AudioObjectPropertySelector selector,
                                  AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
        const AudioObjectPropertyAddress addr{selector, scope, kAudioObjectPropertyElementMain};
        T value{};
        UInt32 size = sizeof(value);
        if (AudioObjectGetPropertyData(obj, &addr, 0, nullptr, &size, &value) != noErr || size != sizeof(value)) {
            return std::nullopt;
        }
        return value;
    }

    std::string get_string_property(AudioObjectID obj, AudioObjectPropertySelector selector) {
        const auto ref = get_property<CFStringRef>(obj, selector);
        if (!ref || !*ref) {
            return {};
        }
        std::string text = cfstring_to_utf8(*ref);
        CFRelease(*ref);
        return text;
    }

    std::vector<AudioDeviceID> enumerate_all_devices() {
        const AudioObjectPropertyAddress addr{
            kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        UInt32 size = 0;
        if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, nullptr, &size) != noErr || size == 0) {
            return {};
        }
        std::vector<AudioDeviceID> devices(size / sizeof(AudioDeviceID));
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &size, devices.data()) != noErr) {
            return {};
        }
        devices.resize(size / sizeof(AudioDeviceID));
        return devices;
    }

    UInt32 count_channels(AudioDeviceID device, AudioObjectPropertyScope scope) {
        const AudioObjectPropertyAddress addr{
            kAudioDevicePropertyStreamConfiguration, scope, kAudioObjectPropertyElementMain};
        UInt32 size = 0;
        if (AudioObjectGetPropertyDataSize(device, &addr, 0, nullptr, &size) != noErr || size == 0) {
            return 0;
        }
        std::vector<uint8_t> storage(size);
        auto* list = reinterpret_cast<AudioBufferList*>(storage.data());
        if (AudioObjectGetPropertyData(device, &addr, 0, nullptr, &size, list) != noErr) {
            return 0;
        }
        UInt32 channels = 0;
        for (UInt32 i = 0; i < list->mNumberBuffers; ++i) {
            channels += list->mBuffers[i].mNumberChannels;
        }
        return channels;
    }

    AudioDeviceID default_hw_device(AudioDirection direction) {
        const AudioObjectPropertySelector sel = (direction == AudioDirection::Input)
                                                    ? kAudioHardwarePropertyDefaultInputDevice
                                                    : kAudioHardwarePropertyDefaultOutputDevice;
        return get_property<AudioDeviceID>(kAudioObjectSystemObject, sel).value_or(kAudioObjectUnknown);
    }

    AudioDeviceID resolve_hw_device(AudioDirection direction, std::string_view device_id) {
        if (is_default_id(device_id)) {
            return default_hw_device(direction);
        }
        const AudioObjectPropertyScope scope = (direction == AudioDirection::Input)
                                                   ? kAudioObjectPropertyScopeInput
                                                   : kAudioObjectPropertyScopeOutput;
        for (const AudioDeviceID dev : enumerate_all_devices()) {
            if (count_channels(dev, scope) == 0) {
                continue;
            }
            if (get_string_property(dev, kAudioDevicePropertyDeviceUID) == device_id) {
                return dev;
            }
        }
        return kAudioObjectUnknown;
    }

    uint32_t query_device_delay_ms(AudioDeviceID device, AudioDirection direction, int fallback_rate_hz) {
        const AudioObjectPropertyScope scope = (direction == AudioDirection::Input)
                                                   ? kAudioObjectPropertyScopeInput
                                                   : kAudioObjectPropertyScopeOutput;
        const double nominal_rate =
            get_property<Float64>(device, kAudioDevicePropertyNominalSampleRate, scope).value_or(fallback_rate_hz);
        if (nominal_rate <= 0.0) {
            return 0;
        }
        const UInt32 latency = get_property<UInt32>(device, kAudioDevicePropertyLatency, scope).value_or(0);
        const UInt32 safety = get_property<UInt32>(device, kAudioDevicePropertySafetyOffset, scope).value_or(0);
        const UInt32 buffer = get_property<UInt32>(device, kAudioDevicePropertyBufferFrameSize, scope).value_or(0);
        const uint64_t frames = static_cast<uint64_t>(latency) + safety + buffer;
        const uint64_t ms = static_cast<uint64_t>((static_cast<double>(frames) * 1000.0) / nominal_rate);
        return static_cast<uint32_t>(std::min<uint64_t>(ms, kMaxDelayMs));
    }

    AudioStreamBasicDescription make_pcm16_asbd(AudioStreamConfig config) noexcept {
        AudioStreamBasicDescription asbd{};
        asbd.mSampleRate = static_cast<Float64>(config.sample_rate_hz);
        asbd.mFormatID = kAudioFormatLinearPCM;
        asbd.mFormatFlags = kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked;
        asbd.mBitsPerChannel = 16;
        asbd.mChannelsPerFrame = static_cast<UInt32>(config.channels);
        asbd.mFramesPerPacket = 1;
        asbd.mBytesPerFrame = static_cast<UInt32>(config.channels * sizeof(int16_t));
        asbd.mBytesPerPacket = asbd.mBytesPerFrame;
        return asbd;
    }

    class CoreAudioDeviceEngine final : public AudioDeviceEngine {
    public:
        ~CoreAudioDeviceEngine() override {
            std::lock_guard lock(control_mutex_);
            stop_input_locked();
            stop_output_locked();
        }

        std::vector<AudioDeviceInfo> list_devices(AudioDirection direction) override {
            std::lock_guard lock(control_mutex_);
            const AudioObjectPropertyScope scope = (direction == AudioDirection::Input)
                                                       ? kAudioObjectPropertyScopeInput
                                                       : kAudioObjectPropertyScopeOutput;
            const AudioDeviceID def_dev = default_hw_device(direction);
            std::vector<AudioDeviceInfo> devices;
            for (const AudioDeviceID dev : enumerate_all_devices()) {
                if (count_channels(dev, scope) == 0) {
                    continue;
                }
                std::string uid = get_string_property(dev, kAudioDevicePropertyDeviceUID);
                if (uid.empty()) {
                    continue;
                }
                std::string name = get_string_property(dev, kAudioObjectPropertyName);
                if (name.empty()) {
                    name = uid;
                }
                devices.push_back(AudioDeviceInfo{
                    .id = std::move(uid),
                    .name = std::move(name),
                    .is_default = (dev == def_dev),
                });
            }
            return devices;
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
            if (!output_running_.load(std::memory_order_acquire)) {
                return false;
            }
            const AudioDeviceID current = output_hw_device_.load(std::memory_order_acquire);
            return current != kAudioObjectUnknown && current == default_hw_device(AudioDirection::Output);
        }

        std::string backend_name() const override { return "coreaudio"; }

    private:
        static AudioComponentInstance create_hal_unit() {
            AudioComponentDescription desc{};
            desc.componentType = kAudioUnitType_Output;
            desc.componentSubType = kAudioUnitSubType_HALOutput;
            desc.componentManufacturer = kAudioUnitManufacturer_Apple;
            AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
            if (!comp) {
                return nullptr;
            }
            AudioComponentInstance unit = nullptr;
            if (AudioComponentInstanceNew(comp, &unit) != noErr) {
                return nullptr;
            }
            return unit;
        }

        bool start_input_locked(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) {
            if (!cb || !config.valid()) {
                return false;
            }
            stop_input_locked();

            const AudioDeviceID hw_dev = resolve_hw_device(AudioDirection::Input, device_id);
            if (hw_dev == kAudioObjectUnknown) {
                return false;
            }

            AudioComponentInstance unit = create_hal_unit();
            if (!unit) {
                return false;
            }

            const UInt32 enable_io = 1;
            const UInt32 disable_io = 0;
            const AudioStreamBasicDescription asbd = make_pcm16_asbd(config);
            AURenderCallbackStruct cb_struct{&on_input_render, this};

            UInt32 max_frames = kMinRenderSliceFrames;
            UInt32 max_frames_size = sizeof(max_frames);
            OSStatus status = AudioUnitSetProperty(
                unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enable_io, sizeof(enable_io));
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioOutputUnitProperty_EnableIO,
                                              kAudioUnitScope_Output,
                                              0,
                                              &disable_io,
                                              sizeof(disable_io));
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioOutputUnitProperty_CurrentDevice,
                                              kAudioUnitScope_Global,
                                              0,
                                              &hw_dev,
                                              sizeof(hw_dev));
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(
                    unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &asbd, sizeof(asbd));
            }
            if (status == noErr) {
                if (AudioUnitGetProperty(unit,
                                         kAudioUnitProperty_MaximumFramesPerSlice,
                                         kAudioUnitScope_Global,
                                         0,
                                         &max_frames,
                                         &max_frames_size) != noErr ||
                    max_frames < kMinRenderSliceFrames) {
                    max_frames = kMinRenderSliceFrames;
                    AudioUnitSetProperty(unit,
                                         kAudioUnitProperty_MaximumFramesPerSlice,
                                         kAudioUnitScope_Global,
                                         0,
                                         &max_frames,
                                         sizeof(max_frames));
                }
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioOutputUnitProperty_SetInputCallback,
                                              kAudioUnitScope_Global,
                                              0,
                                              &cb_struct,
                                              sizeof(cb_struct));
            }
            if (status == noErr) {
                status = AudioUnitInitialize(unit);
            }
            if (status != noErr) {
                AudioComponentInstanceDispose(unit);
                return false;
            }

            if (!input_framer_.configure(config)) {
                AudioUnitUninitialize(unit);
                AudioComponentInstanceDispose(unit);
                return false;
            }

            input_render_capacity_frames_ = max_frames;
            input_render_buf_.assign(static_cast<size_t>(max_frames) * config.channels, int16_t{0});
            input_config_ = config;
            input_callback_ = std::move(cb);
            input_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_callbacks_.store(0, std::memory_order_relaxed);
            input_frames_.store(0, std::memory_order_relaxed);
            input_overruns_.store(0, std::memory_order_relaxed);
            input_delay_ms_.store(
                query_device_delay_ms(hw_dev, AudioDirection::Input, config.sample_rate_hz), std::memory_order_relaxed);
            input_unit_ = unit;
            input_running_.store(true, std::memory_order_release);

            if (AudioOutputUnitStart(unit) != noErr) {
                stop_input_locked();
                return false;
            }
            return true;
        }

        void stop_input_locked() {
            input_running_.store(false, std::memory_order_release);
            if (input_unit_) {
                AudioOutputUnitStop(input_unit_);
                AudioUnitUninitialize(input_unit_);
                AudioComponentInstanceDispose(input_unit_);
                input_unit_ = nullptr;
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

            const AudioDeviceID hw_dev = resolve_hw_device(AudioDirection::Output, device_id);
            if (hw_dev == kAudioObjectUnknown) {
                return false;
            }

            AudioComponentInstance unit = create_hal_unit();
            if (!unit) {
                return false;
            }

            const UInt32 enable_io = 1;
            const UInt32 disable_io = 0;
            const AudioStreamBasicDescription asbd = make_pcm16_asbd(config);
            AURenderCallbackStruct cb_struct{&on_output_render, this};

            OSStatus status = AudioUnitSetProperty(
                unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &enable_io, sizeof(enable_io));
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioOutputUnitProperty_EnableIO,
                                              kAudioUnitScope_Input,
                                              1,
                                              &disable_io,
                                              sizeof(disable_io));
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioOutputUnitProperty_CurrentDevice,
                                              kAudioUnitScope_Global,
                                              0,
                                              &hw_dev,
                                              sizeof(hw_dev));
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(
                    unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &asbd, sizeof(asbd));
            }
            if (status == noErr) {
                status = AudioUnitSetProperty(unit,
                                              kAudioUnitProperty_SetRenderCallback,
                                              kAudioUnitScope_Input,
                                              0,
                                              &cb_struct,
                                              sizeof(cb_struct));
            }
            if (status == noErr) {
                status = AudioUnitInitialize(unit);
            }
            if (status != noErr) {
                AudioComponentInstanceDispose(unit);
                return false;
            }

            if (!output_framer_.configure(config)) {
                AudioUnitUninitialize(unit);
                AudioComponentInstanceDispose(unit);
                return false;
            }

            output_config_ = config;
            output_callback_ = std::move(cb);
            output_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            output_hw_device_.store(hw_dev, std::memory_order_release);
            output_callbacks_.store(0, std::memory_order_relaxed);
            output_frames_.store(0, std::memory_order_relaxed);
            output_underruns_.store(0, std::memory_order_relaxed);
            output_delay_ms_.store(
                query_device_delay_ms(hw_dev, AudioDirection::Output, config.sample_rate_hz), std::memory_order_relaxed);
            output_unit_ = unit;
            output_running_.store(true, std::memory_order_release);

            if (AudioOutputUnitStart(unit) != noErr) {
                stop_output_locked();
                return false;
            }
            return true;
        }

        void stop_output_locked() {
            output_running_.store(false, std::memory_order_release);
            output_hw_device_.store(kAudioObjectUnknown, std::memory_order_release);
            if (output_unit_) {
                AudioOutputUnitStop(output_unit_);
                AudioUnitUninitialize(output_unit_);
                AudioComponentInstanceDispose(output_unit_);
                output_unit_ = nullptr;
            }
            output_framer_.reset();
            output_callback_ = nullptr;
            output_delay_ms_.store(0, std::memory_order_relaxed);
        }

        static OSStatus on_input_render(void* in_ref_con,
                                        AudioUnitRenderActionFlags* io_action_flags,
                                        const AudioTimeStamp* in_time_stamp,
                                        UInt32 in_bus_number,
                                        UInt32 in_number_frames,
                                        AudioBufferList*) {
            auto* self = static_cast<CoreAudioDeviceEngine*>(in_ref_con);
            if (!self->input_running_.load(std::memory_order_acquire) || !self->input_unit_) {
                return noErr;
            }
            if (in_number_frames == 0 || in_number_frames > self->input_render_capacity_frames_) {
                self->input_overruns_.fetch_add(1, std::memory_order_relaxed);
                return noErr;
            }

            const size_t channels = self->input_config_.channels;
            AudioBufferList abl{};
            abl.mNumberBuffers = 1;
            abl.mBuffers[0].mNumberChannels = static_cast<UInt32>(channels);
            abl.mBuffers[0].mDataByteSize = static_cast<UInt32>(in_number_frames * channels * sizeof(int16_t));
            abl.mBuffers[0].mData = self->input_render_buf_.data();

            const OSStatus status =
                AudioUnitRender(self->input_unit_, io_action_flags, in_time_stamp, in_bus_number, in_number_frames, &abl);
            if (status != noErr) {
                self->input_overruns_.fetch_add(1, std::memory_order_relaxed);
                return status;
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

            self->input_framer_.push(
                std::span<const int16_t>(self->input_render_buf_.data(), static_cast<size_t>(in_number_frames) * channels),
                emit);
            return noErr;
        }

        static OSStatus on_output_render(void* in_ref_con,
                                         AudioUnitRenderActionFlags*,
                                         const AudioTimeStamp*,
                                         UInt32,
                                         UInt32 in_number_frames,
                                         AudioBufferList* io_data) {
            auto* self = static_cast<CoreAudioDeviceEngine*>(in_ref_con);
            if (!io_data || io_data->mNumberBuffers == 0 || !io_data->mBuffers[0].mData) {
                return noErr;
            }
            const size_t channels = self->output_config_.channels;
            const size_t max_samples = static_cast<size_t>(io_data->mBuffers[0].mDataByteSize) / sizeof(int16_t);
            const size_t samples = std::min(static_cast<size_t>(in_number_frames) * channels, max_samples);
            auto* out = static_cast<int16_t*>(io_data->mBuffers[0].mData);
            io_data->mBuffers[0].mDataByteSize = static_cast<UInt32>(samples * sizeof(int16_t));
            if (!self->output_running_.load(std::memory_order_acquire)) {
                std::fill_n(out, samples, int16_t{0});
                return noErr;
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
            return noErr;
        }

        mutable std::mutex control_mutex_;

        AudioComponentInstance input_unit_ = nullptr;
        AudioStreamConfig input_config_{};
        CaptureCallback input_callback_;
        std::string input_device_id_;
        Pcm10msInputFramer input_framer_;
        std::vector<int16_t> input_render_buf_;
        UInt32 input_render_capacity_frames_ = 0;
        std::atomic<bool> input_running_{false};
        std::atomic<uint64_t> input_callbacks_{0};
        std::atomic<uint64_t> input_frames_{0};
        std::atomic<uint64_t> input_overruns_{0};
        std::atomic<uint32_t> input_delay_ms_{0};

        AudioComponentInstance output_unit_ = nullptr;
        AudioStreamConfig output_config_{};
        PlayoutCallback output_callback_;
        std::string output_device_id_;
        Pcm10msOutputFramer output_framer_;
        std::atomic<AudioDeviceID> output_hw_device_{kAudioObjectUnknown};
        std::atomic<bool> output_running_{false};
        std::atomic<uint64_t> output_callbacks_{0};
        std::atomic<uint64_t> output_frames_{0};
        std::atomic<uint64_t> output_underruns_{0};
        std::atomic<uint32_t> output_delay_ms_{0};
    };
} // namespace

std::unique_ptr<sysaudio::AudioDeviceEngine> sysaudio::AudioDeviceEngine::create() {
    return std::make_unique<CoreAudioDeviceEngine>();
}

#endif
