#include "media/audio/system/capture.hpp"

#ifdef __APPLE__

#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "log.hpp"

@interface DRAudioStreamOutput : NSObject <SCStreamOutput>
@property (nonatomic, assign) SystemAudioCapture::AudioCallback callback;
@end

@implementation DRAudioStreamOutput

- (void)stream:(SCStream*)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
                   ofType:(SCStreamOutputType)type
{
    if (type != SCStreamOutputTypeAudio) {
        return;
    }
    if (!_callback) {
        return;
    }

    const CMFormatDescriptionRef formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer);
    const AudioStreamBasicDescription* asbd = formatDesc
        ? CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc)
        : nullptr;
    if (!asbd || asbd->mChannelsPerFrame == 0 || asbd->mBitsPerChannel != 32
        || !(asbd->mFormatFlags & kAudioFormatFlagIsFloat)) {
        return;
    }
    const size_t frames = static_cast<size_t>(CMSampleBufferGetNumSamples(sampleBuffer));
    if (frames == 0) {
        return;
    }

    size_t listSize = 0;
    if (CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sampleBuffer,
            &listSize, nullptr, 0, nullptr, nullptr, 0, nullptr)
        != noErr) {
        return;
    }
    std::vector<uint8_t> listStorage(listSize);
    auto* list = reinterpret_cast<AudioBufferList*>(listStorage.data());
    CMBlockBufferRef retained = nullptr;
    if (CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sampleBuffer,
            nullptr, list, listSize, nullptr, nullptr,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, &retained)
        != noErr) {
        return;
    }

    // ScreenCaptureKit delivers one buffer per channel (non-interleaved);
    // accept interleaved too and always hand on kChannels interleaved,
    // repeating the last source channel when there are fewer.
    const size_t channels = asbd->mChannelsPerFrame;
    const bool planar = (asbd->mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    const size_t samplesPerBuffer = planar ? frames : frames * channels;
    const size_t buffersNeeded = planar ? channels : 1;
    bool complete = list->mNumberBuffers >= buffersNeeded;
    for (size_t b = 0; complete && b < buffersNeeded; ++b) {
        complete = list->mBuffers[b].mData != nullptr
            && list->mBuffers[b].mDataByteSize >= samplesPerBuffer * sizeof(float);
    }
    if (complete) {
        constexpr size_t kOut = static_cast<size_t>(SystemAudioCapture::kChannels);
        std::vector<float> interleaved(frames * kOut);
        for (size_t frame = 0; frame < frames; ++frame) {
            for (size_t out = 0; out < kOut; ++out) {
                const size_t channel = std::min(out, channels - 1);
                const float* source = planar
                    ? static_cast<const float*>(list->mBuffers[channel].mData) + frame
                    : static_cast<const float*>(list->mBuffers[0].mData)
                        + frame * channels + channel;
                interleaved[frame * kOut + out] = *source;
            }
        }
        _callback(interleaved.data(), frames, static_cast<int>(kOut));
    }
    if (retained) {
        CFRelease(retained);
    }
}

@end

class SystemAudioCaptureMac : public SystemAudioCapture {
public:
    ~SystemAudioCaptureMac() override { stop(); }

    bool start(const std::string& target_id, AudioCallback cb) override
    {
        if (running_) {
            return true;
        }

        (void)target_id;
        callback_ = std::move(cb);

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block bool success = false;
        auto* capture = this;

        [SCShareableContent getShareableContentWithCompletionHandler:^(
            SCShareableContent* content, NSError* error) {
            if (error || !content) {
                LOG_ERROR() << "SCShareableContent error: "
                            << (error ? [[error localizedDescription] UTF8String]
                                      : "nil");
                dispatch_semaphore_signal(sem);
                return;
            }

            pid_t myPid = [[NSProcessInfo processInfo] processIdentifier];
            NSMutableArray<SCRunningApplication*>* excludedApps =
                [NSMutableArray array];
            for (SCRunningApplication* app in content.applications) {
                if (app.processID == myPid) {
                    [excludedApps addObject:app];
                    break;
                }
            }

            SCContentFilter* filter =
                [[SCContentFilter alloc] initWithDisplay:content.displays.firstObject
                                   excludingApplications:excludedApps
                                        exceptingWindows:@[]];

            SCStreamConfiguration* config = [[SCStreamConfiguration alloc] init];
            config.capturesAudio = YES;
            config.excludesCurrentProcessAudio = YES;
            config.sampleRate = kSampleRate;
            config.channelCount = kChannels;

            config.width = 2;
            config.height = 2;
            config.minimumFrameInterval = CMTimeMake(1, 1);

            capture->stream_ = [[SCStream alloc] initWithFilter:filter
                                                  configuration:config
                                                       delegate:nil];
            capture->output_ = [[DRAudioStreamOutput alloc] init];
            capture->output_.callback = capture->callback_;

            NSError* addErr = nil;
            [capture->stream_ addStreamOutput:capture->output_
                                         type:SCStreamOutputTypeAudio
                           sampleHandlerQueue:dispatch_get_global_queue(
                                                  DISPATCH_QUEUE_PRIORITY_HIGH, 0)
                                        error:&addErr];
            if (addErr) {
                LOG_ERROR() << "addStreamOutput error: "
                            << [[addErr localizedDescription] UTF8String];
                dispatch_semaphore_signal(sem);
                return;
            }

            [capture->stream_ startCaptureWithCompletionHandler:^(NSError* startErr) {
                if (startErr) {
                    LOG_ERROR() << "startCapture error: "
                                << [[startErr localizedDescription] UTF8String];
                } else {
                    success = true;
                }
                dispatch_semaphore_signal(sem);
            }];
        }];

        dispatch_semaphore_wait(sem,
            dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));

        if (success) {
            running_ = true;
        }
        return success;
    }

    void stop() override
    {
        if (!running_) {
            return;
        }
        running_ = false;

        if (stream_) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [stream_ stopCaptureWithCompletionHandler:^(NSError*) {
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(
                sem, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC));
            stream_ = nil;
        }
        output_ = nil;
    }

    bool running() const override { return running_; }

private:
    AudioCallback callback_;
    std::atomic<bool> running_ { false };
    SCStream* stream_ = nil;
    DRAudioStreamOutput* output_ = nil;
};

bool SystemAudioCapture::available()
{
    if (@available(macOS 13.0, *)) {
        return true;
    }
    return false;
}

std::vector<AudioCaptureTarget> SystemAudioCapture::list_sinks()
{
    return {};
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create()
{
    if (!available()) {
        return nullptr;
    }
    return std::make_unique<SystemAudioCaptureMac>();
}

#endif
