#include "sysaudio/capture.hpp"

using namespace sysaudio;

#ifdef _WIN32

// clang-format off
#include <windows.h>
#include <objidl.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audiopolicy.h>
#include <wrl/client.h>
// clang-format on

#if !__has_include(<audioclientactivationparams.h>)
#error "audioclientactivationparams.h is missing: use a Windows SDK >= 10.0.20348"
#endif
#include <audioclientactivationparams.h>

#include "sysaudio/com_scope_win.hpp"
#include "sysaudio/process_win.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <future>
#include <mutex>
#include <thread>

#include "platform.hpp"

using Microsoft::WRL::ComPtr;
using sysaudio::kSampleRateHz;
using sysaudio::kSystemAudioChannels;

namespace {
    using sysaudio::detail::ComScope;

    bool tree_holds_sysaudio(uint32_t pid) {
        const uint32_t self = GetCurrentProcessId();
        const auto ancestors = sysaudio::process_ancestors(self);
        return pid == self || std::ranges::find(ancestors, pid) != ancestors.end();
    }

    std::vector<uint32_t> audio_session_processes() {
        std::vector<uint32_t> processes;
        ComPtr<IMMDeviceEnumerator> enumerator;
        ComPtr<IMMDeviceCollection> devices;
        UINT count = 0;
        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                    nullptr,
                                    CLSCTX_ALL,
                                    IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
            FAILED(enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, devices.GetAddressOf())) ||
            FAILED(devices->GetCount(&count))) {
            return processes;
        }
        for (UINT i = 0; i < count; ++i) {
            ComPtr<IMMDevice> device;
            ComPtr<IAudioSessionManager2> manager;
            ComPtr<IAudioSessionEnumerator> sessions;
            int sessions_count = 0;
            if (FAILED(devices->Item(i, device.GetAddressOf())) ||
                FAILED(device->Activate(__uuidof(IAudioSessionManager2),
                                        CLSCTX_ALL,
                                        nullptr,
                                        reinterpret_cast<void**>(manager.GetAddressOf()))) ||
                FAILED(manager->GetSessionEnumerator(sessions.GetAddressOf())) ||
                FAILED(sessions->GetCount(&sessions_count))) {
                continue;
            }
            for (int j = 0; j < sessions_count; ++j) {
                ComPtr<IAudioSessionControl> control;
                ComPtr<IAudioSessionControl2> session;
                AudioSessionState state = AudioSessionStateExpired;
                DWORD process = 0;
                if (SUCCEEDED(sessions->GetSession(j, control.GetAddressOf())) && SUCCEEDED(control.As(&session)) &&
                    SUCCEEDED(session->GetState(&state)) && state != AudioSessionStateExpired &&
                    session->IsSystemSoundsSession() != S_OK && SUCCEEDED(session->GetProcessId(&process)) &&
                    process != 0 && process != GetCurrentProcessId() &&
                    std::ranges::find(processes, process) == processes.end()) {
                    processes.push_back(process);
                }
            }
        }
        return processes;
    }
} // namespace

class LoopbackActivationHandler final : public IActivateAudioInterfaceCompletionHandler {
public:
    LoopbackActivationHandler()
        : event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~LoopbackActivationHandler() {
        if (event_) {
            CloseHandle(event_);
        }
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return InterlockedIncrement(&ref_count_); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG c = InterlockedDecrement(&ref_count_);
        if (c == 0) {
            delete this;
        }
        return c;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IAgileObject) ||
            riid == __uuidof(IActivateAudioInterfaceCompletionHandler)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override {
        const HRESULT hr = op->GetActivateResult(&activate_hr_, activated_.GetAddressOf());
        if (FAILED(hr))
            activate_hr_ = hr;
        SetEvent(event_);
        return S_OK;
    }

    bool valid() const { return event_ != nullptr; }
    bool
    wait(DWORD ms = std::chrono::duration_cast<std::chrono::milliseconds>(sysaudio::kSystemCaptureTimeout).count()) {
        return WaitForSingleObject(event_, ms) == WAIT_OBJECT_0;
    }
    HRESULT result() const { return activate_hr_; }
    IUnknown* interface_ptr() const { return activated_.Get(); }

private:
    ULONG ref_count_ = 1;
    HANDLE event_ = nullptr;
    HRESULT activate_hr_ = E_FAIL;
    ComPtr<IUnknown> activated_;
};

class SystemAudioCaptureWin : public SystemAudioCapture {
public:
    ~SystemAudioCaptureWin() override { stop(); }

    bool start(AudioCaptureScope scope, const std::string& id, AudioCallback cb) override {
        if (!cb)
            return false;
        std::lock_guard lock(control_mutex_);
        if (running_) {
            return true;
        }
        if (thread_.joinable())
            thread_.join();
        own_audio_excluded_ = false;
        std::promise<bool> startup;
        auto started = startup.get_future();
        // GetService, packet access and COM release must stay on the same thread.
        thread_ = std::thread([this, scope, id, cb = std::move(cb), startup = std::move(startup)]() mutable {
            const ComScope com;
            const bool ready = open(scope, id) && start_client();
            running_ = ready;
            startup.set_value(ready);
            if (ready)
                capture_loop(cb);
            running_ = false;
            cleanup_client();
            framer_.reset();
        });
        if (started.get())
            return true;
        thread_.join();
        return false;
    }

    bool own_audio_excluded() const override { return own_audio_excluded_; }

    void stop() override {
        std::lock_guard lock(control_mutex_);
        running_ = false;
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    bool open(AudioCaptureScope scope, const std::string& id) {
        switch (scope) {
            case AudioCaptureScope::Everything:
                return open_everything();
            case AudioCaptureScope::Process:
                return open_process(id);
            case AudioCaptureScope::EchoReference:
                return open_output(id);
            case AudioCaptureScope::Application:
            case AudioCaptureScope::Device:
                LOG_INFO() << "system audio: Windows captures everything or one process tree only";
                return false;
        }
        LOG_ERROR() << "system audio: unknown capture scope " << static_cast<int>(scope);
        return false;
    }

    bool open_everything() {
        if (activate_process_loopback(GetCurrentProcessId(), PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE)) {
            LOG_INFO() << "system audio: using process loopback exclusion (self excluded)";
            return true;
        }
        LOG_WARNING() << "system audio: self-excluding process loopback is unavailable, so no sound is shared";
        return false;
    }

    bool open_output(const std::string& id) {
        ComPtr<IMMDeviceEnumerator> enumerator;
        ComPtr<IMMDevice> device;
        HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                      nullptr,
                                      CLSCTX_ALL,
                                      IID_PPV_ARGS(enumerator.GetAddressOf()));
        if (FAILED(hr))
            return false;
        if (id == sysaudio::kDefaultAudioDeviceId) {
            hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, device.GetAddressOf());
        } else if (std::string_view(id).starts_with("guid:")) {
            const char* guid = id.c_str() + 5;
            const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, guid, -1, nullptr, 0);
            if (length <= 1 || id.find('\0') != std::string::npos)
                return false;
            std::wstring endpoint(length, L'\0');
            if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, guid, -1, endpoint.data(), length))
                return false;
            hr = enumerator->GetDevice(endpoint.c_str(), device.GetAddressOf());
        } else {
            LOG_WARNING() << "echo reference: cannot resolve output " << id;
            return false;
        }
        if (FAILED(hr) || FAILED(device->Activate(__uuidof(IAudioClient),
                                                  CLSCTX_ALL,
                                                  nullptr,
                                                  reinterpret_cast<void**>(audio_client_.GetAddressOf()))))
            return false;
        return init_client(AUDCLNT_STREAMFLAGS_LOOPBACK);
    }

    bool open_process(const std::string& id) {
        uint32_t pid = 0;
        const auto [end, error] = std::from_chars(id.data(), id.data() + id.size(), pid);
        if (error != std::errc{} || end != id.data() + id.size() || pid == 0) {
            LOG_WARNING() << "system audio: invalid process id '" << id << "'";
            return false;
        }
        if (tree_holds_sysaudio(pid)) {
            own_audio_excluded_ = pid == GetCurrentProcessId();
            LOG_INFO() << "system audio: process " << pid << " is the host or launched it, so its sound is not shared";
            return false;
        }
        if (!activate_process_loopback(pid, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE)) {
            LOG_INFO() << "system audio: process " << pid << " cannot be captured alone, so its sound is not shared";
            return false;
        }
        LOG_INFO() << "system audio: capturing process tree " << pid;
        return true;
    }

    bool start_client() {
        HRESULT hr = audio_client_->GetService(__uuidof(IAudioCaptureClient),
                                               reinterpret_cast<void**>(capture_client_.GetAddressOf()));
        if (FAILED(hr)) {
            LOG_ERROR() << "GetService(IAudioCaptureClient) failed: " << std::hex << hr;
            return false;
        }
        hr = audio_client_->Start();
        if (FAILED(hr)) {
            LOG_ERROR() << "IAudioClient::Start failed: " << std::hex << hr;
            return false;
        }
        return true;
    }

    bool activate_process_loopback(uint32_t pid, PROCESS_LOOPBACK_MODE mode) {
        AUDIOCLIENT_ACTIVATION_PARAMS params{};
        params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
        params.ProcessLoopbackParams.TargetProcessId = pid;
        params.ProcessLoopbackParams.ProcessLoopbackMode = mode;

        PROPVARIANT pv{};
        pv.vt = VT_BLOB;
        pv.blob.cbSize = sizeof(params);
        pv.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

        ComPtr<LoopbackActivationHandler> handler;
        handler.Attach(new LoopbackActivationHandler());
        if (!handler->valid())
            return false;
        ComPtr<IActivateAudioInterfaceAsyncOperation> op;

        HRESULT hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                                                 __uuidof(IAudioClient),
                                                 &pv,
                                                 handler.Get(),
                                                 op.GetAddressOf());

        if (FAILED(hr)) {
            LOG_INFO() << "ActivateAudioInterfaceAsync unavailable: " << std::hex << hr;
            return false;
        }

        if (!handler->wait()) {
            LOG_ERROR() << "process loopback activation timed out";
            return false;
        }

        if (FAILED(handler->result())) {
            LOG_INFO() << "process loopback activation failed: " << std::hex << handler->result();
            return false;
        }

        IUnknown* iface = handler->interface_ptr();
        hr = iface
                 ? iface->QueryInterface(__uuidof(IAudioClient), reinterpret_cast<void**>(audio_client_.GetAddressOf()))
                 : E_NOINTERFACE;

        if (FAILED(hr) || !audio_client_) {
            return false;
        }

        return init_client(AUDCLNT_STREAMFLAGS_LOOPBACK);
    }

    bool init_client(DWORD extra_flags) {
        WAVEFORMATEX desired{};
        desired.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
        desired.nChannels = static_cast<WORD>(kSystemAudioChannels);
        desired.nSamplesPerSec = static_cast<DWORD>(kSampleRateHz);
        desired.wBitsPerSample = 32;
        desired.nBlockAlign = desired.nChannels * desired.wBitsPerSample / 8;
        desired.nAvgBytesPerSec = desired.nSamplesPerSec * desired.nBlockAlign;

        REFERENCE_TIME duration = sysaudio::kSystemCaptureBuffer100ns;
        HRESULT hr = audio_client_->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                               extra_flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                                   AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                                               duration,
                                               0,
                                               &desired,
                                               nullptr);
        if (FAILED(hr)) {
            LOG_ERROR() << "IAudioClient::Initialize failed: " << std::hex << hr;
            audio_client_.Reset();
            return false;
        }
        return true;
    }

    void cleanup_client() {
        if (audio_client_) {
            audio_client_->Stop();
        }
        if (capture_client_) {
            capture_client_.Reset();
        }
        if (audio_client_) {
            audio_client_.Reset();
        }
    }

    void capture_loop(const AudioCallback& callback) {
        while (running_) {
            UINT32 packet_length = 0;
            HRESULT hr = capture_client_->GetNextPacketSize(&packet_length);
            if (FAILED(hr)) {
                break;
            }

            while (running_ && packet_length > 0) {
                BYTE* data = nullptr;
                UINT32 num_frames = 0;
                DWORD flags = 0;

                hr = capture_client_->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr);
                if (hr == AUDCLNT_S_BUFFER_EMPTY)
                    break;
                if (FAILED(hr))
                    return;

                if (num_frames > 0) {
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT) {
                        framer_.push_silence(static_cast<size_t>(num_frames), callback);
                    } else {
                        framer_.push(reinterpret_cast<const float*>(data),
                                     static_cast<size_t>(num_frames),
                                     kSystemAudioChannels,
                                     callback);
                    }
                }

                if (FAILED(capture_client_->ReleaseBuffer(num_frames)))
                    return;

                hr = capture_client_->GetNextPacketSize(&packet_length);
                if (FAILED(hr)) {
                    return;
                }
            }

            Sleep(5);
        }
    }

    std::mutex control_mutex_;
    std::atomic<bool> running_{false};
    std::atomic<bool> own_audio_excluded_{false};
    ComPtr<IAudioClient> audio_client_;
    ComPtr<IAudioCaptureClient> capture_client_;
    std::thread thread_;
    SystemAudioFramer framer_;
};

std::vector<AudioCaptureTarget> SystemAudioCapture::list_targets() {
    const ComScope com;
    std::vector<uint32_t> roots;
    for (const uint32_t process : audio_session_processes()) {
        const uint32_t root = sysaudio::app_root_process(process);
        if (std::ranges::find(roots, root) == roots.end() && !tree_holds_sysaudio(root)) {
            roots.push_back(root);
        }
    }
    std::vector<AudioCaptureTarget> targets;
    for (const uint32_t root : roots) {
        auto name = sysaudio::process_name(root);
        targets.push_back({
            .scope = AudioCaptureScope::Process,
            .id = std::to_string(root),
            .name = name.empty() ? std::to_string(root) : std::move(name),
        });
    }
    return targets;
}

std::unique_ptr<SystemAudioCapture> SystemAudioCapture::create() { return std::make_unique<SystemAudioCaptureWin>(); }

#endif
