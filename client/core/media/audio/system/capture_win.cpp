#include "media/audio/system/capture.hpp"

#ifdef _WIN32

// clang-format off
#include <windows.h>
#include <objidl.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
// clang-format on

// Process loopback is what keeps Driscord's own playback (the call, watched
// streams) out of a share; without it viewers hear themselves. The Windows
// SDK has had this header since 10.0.20348.
#if !__has_include(<audioclientactivationparams.h>)
#error "audioclientactivationparams.h is missing: use a Windows SDK >= 10.0.20348"
#endif
#include <audioclientactivationparams.h>

#include "media/audio/format.hpp"

#include <atomic>
#include <thread>

#include "log.hpp"

using driscord::media::kSampleRateHz;
using driscord::media::kSystemAudioChannels;

class LoopbackActivationHandler final
    : public IActivateAudioInterfaceCompletionHandler {
public:
    LoopbackActivationHandler()
        : event_(CreateEventW(nullptr, FALSE, FALSE, nullptr))
    {
    }
    ~LoopbackActivationHandler()
    {
        if (activated_) {
            activated_->Release();
        }
        if (event_) {
            CloseHandle(event_);
        }
    }

    ULONG STDMETHODCALLTYPE AddRef() override
    {
        return InterlockedIncrement(&ref_count_);
    }
    ULONG STDMETHODCALLTYPE Release() override
    {
        ULONG c = InterlockedDecrement(&ref_count_);
        if (c == 0) {
            delete this;
        }
        return c;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override
    {
        // ActivateAudioInterfaceAsync refuses a handler that is not agile.
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IAgileObject)
            || riid == __uuidof(IActivateAudioInterfaceCompletionHandler)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    HRESULT STDMETHODCALLTYPE
    ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override
    {
        op->GetActivateResult(&activate_hr_, &activated_);
        SetEvent(event_);
        return S_OK;
    }

    bool wait(DWORD ms = 5000)
    {
        return WaitForSingleObject(event_, ms) == WAIT_OBJECT_0;
    }
    HRESULT result() const { return activate_hr_; }
    IUnknown* interface_ptr() const { return activated_; }

private:
    ULONG ref_count_ = 1;
    HANDLE event_ = nullptr;
    HRESULT activate_hr_ = E_FAIL;
    IUnknown* activated_ = nullptr;
};

class SystemAudioCaptureWin : public SystemAudioCapture {
public:
    ~SystemAudioCaptureWin() override { stop(); }

    bool start(const std::string& target_id, AudioCallback cb) override
    {
        if (running_) {
            return true;
        }

        (void)target_id;
        callback_ = std::move(cb);

        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        co_initialized_ = SUCCEEDED(hr);

        if (try_process_loopback()) {
            LOG_INFO()
                << "system audio: using process loopback exclusion (self excluded)";
        } else {
            if (!init_standard_loopback()) {
                release_com();
                return false;
            }
            LOG_WARNING() << "system audio: process loopback is unavailable "
                             "(Windows 10 20348 or newer needed); sharing the "
                             "whole output device, so viewers hear Driscord too";
        }

        hr = audio_client_->GetService(__uuidof(IAudioCaptureClient),
            reinterpret_cast<void**>(&capture_client_));
        if (FAILED(hr)) {
            LOG_ERROR() << "GetService(IAudioCaptureClient) failed: " << std::hex
                        << hr;
            release_com();
            return false;
        }

        hr = audio_client_->Start();
        if (FAILED(hr)) {
            LOG_ERROR() << "IAudioClient::Start failed: " << std::hex << hr;
            release_com();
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

        release_com();
    }

    bool running() const override { return running_; }

private:
    bool try_process_loopback()
    {
        AUDIOCLIENT_ACTIVATION_PARAMS params { };
        params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
        params.ProcessLoopbackParams.TargetProcessId = GetCurrentProcessId();
        params.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE;

        PROPVARIANT pv { };
        pv.vt = VT_BLOB;
        pv.blob.cbSize = sizeof(params);
        pv.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

        auto* handler = new LoopbackActivationHandler();
        IActivateAudioInterfaceAsyncOperation* op = nullptr;

        HRESULT hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            __uuidof(IAudioClient), &pv, handler, &op);

        if (FAILED(hr)) {
            LOG_INFO() << "ActivateAudioInterfaceAsync unavailable: " << std::hex
                       << hr;
            handler->Release();
            return false;
        }

        if (!handler->wait()) {
            LOG_ERROR() << "process loopback activation timed out";
            handler->Release();
            if (op) {
                op->Release();
            }
            return false;
        }

        if (FAILED(handler->result())) {
            LOG_INFO() << "process loopback activation failed: " << std::hex
                       << handler->result();
            handler->Release();
            if (op) {
                op->Release();
            }
            return false;
        }

        IUnknown* iface = handler->interface_ptr();
        hr = iface->QueryInterface(__uuidof(IAudioClient),
            reinterpret_cast<void**>(&audio_client_));
        handler->Release();
        if (op) {
            op->Release();
        }

        if (FAILED(hr) || !audio_client_) {
            return false;
        }

        return init_client(AUDCLNT_STREAMFLAGS_LOOPBACK);
    }

    bool init_standard_loopback()
    {
        IMMDeviceEnumerator* enumerator = nullptr;
        HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr,
            CLSCTX_ALL, __uuidof(IMMDeviceEnumerator),
            reinterpret_cast<void**>(&enumerator));
        if (FAILED(hr)) {
            LOG_ERROR() << "CoCreateInstance(MMDeviceEnumerator) failed: " << std::hex
                        << hr;
            return false;
        }

        IMMDevice* device = nullptr;
        hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
        enumerator->Release();
        if (FAILED(hr)) {
            LOG_ERROR() << "GetDefaultAudioEndpoint failed: " << std::hex << hr;
            return false;
        }

        hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
            reinterpret_cast<void**>(&audio_client_));
        device->Release();
        if (FAILED(hr)) {
            LOG_ERROR() << "Activate(IAudioClient) failed: " << std::hex << hr;
            return false;
        }

        return init_client(AUDCLNT_STREAMFLAGS_LOOPBACK);
    }

    bool init_client(DWORD extra_flags)
    {
        WAVEFORMATEX desired { };
        desired.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
        desired.nChannels = static_cast<WORD>(kSystemAudioChannels);
        desired.nSamplesPerSec = static_cast<DWORD>(kSampleRateHz);
        desired.wBitsPerSample = 32;
        desired.nBlockAlign = desired.nChannels * desired.wBitsPerSample / 8;
        desired.nAvgBytesPerSec = desired.nSamplesPerSec * desired.nBlockAlign;

        REFERENCE_TIME duration = 200000;
        HRESULT hr = audio_client_->Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            extra_flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
            duration, 0, &desired, nullptr);
        if (FAILED(hr)) {
            LOG_ERROR() << "IAudioClient::Initialize failed: " << std::hex << hr;
            audio_client_->Release();
            audio_client_ = nullptr;
            return false;
        }
        return true;
    }

    // Undoes start(): the clients, then this thread's COM initialisation.
    void release_com()
    {
        cleanup_client();
        if (co_initialized_) {
            CoUninitialize();
            co_initialized_ = false;
        }
    }

    void cleanup_client()
    {
        if (audio_client_) {
            audio_client_->Stop();
        }
        if (capture_client_) {
            capture_client_->Release();
            capture_client_ = nullptr;
        }
        if (audio_client_) {
            audio_client_->Release();
            audio_client_ = nullptr;
        }
    }

    void capture_loop()
    {
        while (running_) {
            UINT32 packet_length = 0;
            HRESULT hr = capture_client_->GetNextPacketSize(&packet_length);
            if (FAILED(hr)) {
                break;
            }

            while (packet_length > 0) {
                BYTE* data = nullptr;
                UINT32 num_frames = 0;
                DWORD flags = 0;

                hr = capture_client_->GetBuffer(&data, &num_frames, &flags, nullptr,
                    nullptr);
                if (FAILED(hr)) {
                    break;
                }

                if (callback_ && num_frames > 0) {
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT) {
                        silence_buf_.assign(
                            static_cast<size_t>(num_frames) * kSystemAudioChannels, 0.0f);
                        callback_(silence_buf_.data(), static_cast<size_t>(num_frames),
                            kSystemAudioChannels);
                        ++silent_count_;
                    } else {
                        if (!first_audio_logged_) {
                            first_audio_logged_ = true;
                            LOG_INFO() << "system audio: first non-silent buffer after "
                                       << silent_count_ << " silent buffers";
                        }
                        callback_(reinterpret_cast<const float*>(data),
                            static_cast<size_t>(num_frames), kSystemAudioChannels);
                    }
                }

                capture_client_->ReleaseBuffer(num_frames);

                hr = capture_client_->GetNextPacketSize(&packet_length);
                if (FAILED(hr)) {
                    break;
                }
            }

            Sleep(5);
        }
    }

    AudioCallback callback_;
    std::atomic<bool> running_ { false };
    bool co_initialized_ = false;
    IAudioClient* audio_client_ = nullptr;
    IAudioCaptureClient* capture_client_ = nullptr;
    std::thread thread_;
    std::vector<float> silence_buf_;
    uint32_t silent_count_ = 0;
    bool first_audio_logged_ = false;
};

bool SystemAudioCapture::available()
{
    return true;
}

std::vector<AudioCaptureTarget> SystemAudioCapture::list_sinks()
{
    return { };
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create()
{
    return std::make_unique<SystemAudioCaptureWin>();
}

#endif
