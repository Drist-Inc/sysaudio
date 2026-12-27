#include "sysaudio/device.hpp"

#ifdef _WIN32

// clang-format off
#include <windows.h>
#include <objidl.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <propsys.h>
#include <wrl/client.h>
// clang-format on

#include "platform.hpp"
#include "sysaudio/com_scope_win.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
    using Clock = std::chrono::steady_clock;
    using Microsoft::WRL::ComPtr;
    using sysaudio::AudioCaptureFrame;
    using sysaudio::AudioDeviceEngine;
    using sysaudio::AudioDeviceInfo;
    using sysaudio::AudioDeviceStats;
    using sysaudio::AudioDirection;
    using sysaudio::AudioPlayoutRequest;
    using sysaudio::AudioStreamConfig;
    using sysaudio::Pcm10msInputFramer;
    using sysaudio::Pcm10msOutputFramer;
    using sysaudio::detail::ComScope;

    constexpr uint32_t kMaxDelayMs = 10000;
    constexpr REFERENCE_TIME kWasapiBuffer100ns = 200000; // 20 ms
    constexpr DWORD kWaitTimeoutMs = 50;
    constexpr DWORD kReopenBackoffMs = 100;

    constexpr bool is_invalidated(HRESULT hr) noexcept {
        return hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_RESOURCES_INVALIDATED;
    }

    static_assert(is_invalidated(AUDCLNT_E_DEVICE_INVALIDATED) && is_invalidated(AUDCLNT_E_RESOURCES_INVALIDATED));
    static_assert(!is_invalidated(AUDCLNT_S_BUFFER_EMPTY) && !is_invalidated(E_FAIL));

    // PKEY_Device_FriendlyName defined locally to avoid INITGUID linkage dependencies.
    const PROPERTYKEY kFriendlyNameKey = {
        {0xa45c254e, 0xdf1c, 0x4efd, {0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0}},
        14,
    };

    bool is_default_id(std::string_view id) noexcept { return id.empty() || id == sysaudio::kDefaultAudioDeviceId; }

    int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    std::string wide_to_utf8(const wchar_t* wide) {
        if (!wide || *wide == L'\0') {
            return {};
        }
        const int needed = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
        if (needed <= 1) {
            return {};
        }
        std::string out(static_cast<size_t>(needed - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), needed, nullptr, nullptr);
        return out;
    }

    std::wstring utf8_to_wide(std::string_view utf8) {
        if (utf8.empty()) {
            return {};
        }
        const int needed =
            MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
        if (needed <= 0) {
            return {};
        }
        std::wstring out(static_cast<size_t>(needed), L'\0');
        if (MultiByteToWideChar(
                CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed) == 0) {
            return {};
        }
        return out;
    }

    std::string endpoint_id(IMMDevice* device) {
        if (!device) {
            return {};
        }
        LPWSTR wid = nullptr;
        if (FAILED(device->GetId(&wid)) || !wid) {
            return {};
        }
        std::string id = wide_to_utf8(wid);
        CoTaskMemFree(wid);
        return id;
    }

    std::string endpoint_name(IMMDevice* device, const std::string& fallback) {
        if (!device) {
            return fallback;
        }
        ComPtr<IPropertyStore> store;
        if (FAILED(device->OpenPropertyStore(STGM_READ, store.GetAddressOf())) || !store) {
            return fallback;
        }
        PROPVARIANT pv;
        PropVariantInit(&pv);
        std::string name;
        if (SUCCEEDED(store->GetValue(kFriendlyNameKey, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal) {
            name = wide_to_utf8(pv.pwszVal);
        }
        PropVariantClear(&pv);
        return name.empty() ? fallback : name;
    }

    WAVEFORMATEX make_pcm16_format(AudioStreamConfig config) noexcept {
        WAVEFORMATEX wfx{};
        wfx.wFormatTag = WAVE_FORMAT_PCM;
        wfx.nChannels = static_cast<WORD>(config.channels);
        wfx.nSamplesPerSec = static_cast<DWORD>(config.sample_rate_hz);
        wfx.wBitsPerSample = 16;
        wfx.nBlockAlign = static_cast<WORD>(wfx.nChannels * (wfx.wBitsPerSample / 8));
        wfx.nAvgBytesPerSec = wfx.nSamplesPerSec * wfx.nBlockAlign;
        wfx.cbSize = 0;
        return wfx;
    }

    // Dynamically loads avrt.dll so no extra link library is required.
    class MmcssThreadGuard final {
    public:
        explicit MmcssThreadGuard(const wchar_t* task_name) {
            module_ = LoadLibraryW(L"avrt.dll");
            if (!module_) {
                return;
            }
            using SetFn = HANDLE(WINAPI*)(LPCWSTR, LPDWORD);
            using RevertFn = BOOL(WINAPI*)(HANDLE);
            auto set_fn = reinterpret_cast<SetFn>(GetProcAddress(module_, "AvSetMmThreadCharacteristicsW"));
            revert_fn_ = reinterpret_cast<RevertFn>(GetProcAddress(module_, "AvRevertMmThreadCharacteristics"));
            if (set_fn && revert_fn_) {
                DWORD task_index = 0;
                handle_ = set_fn(task_name, &task_index);
            }
        }

        ~MmcssThreadGuard() {
            if (handle_ && revert_fn_) {
                revert_fn_(handle_);
            }
            if (module_) {
                FreeLibrary(module_);
            }
        }

        MmcssThreadGuard(const MmcssThreadGuard&) = delete;
        MmcssThreadGuard& operator=(const MmcssThreadGuard&) = delete;

    private:
        using RevertFn = BOOL(WINAPI*)(HANDLE);
        HMODULE module_ = nullptr;
        RevertFn revert_fn_ = nullptr;
        HANDLE handle_ = nullptr;
    };

    HRESULT open_endpoint(IMMDeviceEnumerator* enumerator,
                          EDataFlow flow,
                          std::string_view device_id,
                          ComPtr<IMMDevice>& out_device,
                          std::string& out_resolved_id) {
        if (is_default_id(device_id)) {
            const HRESULT hr = enumerator->GetDefaultAudioEndpoint(flow, eConsole, out_device.GetAddressOf());
            if (SUCCEEDED(hr) && out_device) {
                out_resolved_id = endpoint_id(out_device.Get());
            }
            return hr;
        }
        const std::wstring wid = utf8_to_wide(device_id);
        if (wid.empty()) {
            return E_INVALIDARG;
        }
        const HRESULT hr = enumerator->GetDevice(wid.c_str(), out_device.GetAddressOf());
        if (SUCCEEDED(hr) && out_device) {
            out_resolved_id = endpoint_id(out_device.Get());
        }
        return hr;
    }

    void configure_client_properties(IAudioClient* client) noexcept {
        if (!client) {
            return;
        }
        ComPtr<IAudioClient2> client2;
        if (FAILED(client->QueryInterface(IID_PPV_ARGS(client2.GetAddressOf()))) || !client2) {
            return;
        }
        AudioClientProperties props{};
        props.cbSize = sizeof(AudioClientProperties);
        props.bIsOffload = FALSE;
        props.eCategory = AudioCategory_GameChat;
        props.Options = AUDCLNT_STREAMOPTIONS_NONE;
        const HRESULT hr = client2->SetClientProperties(&props);
        if (FAILED(hr) && !is_invalidated(hr)) {
            props.eCategory = AudioCategory_Other;
            (void) client2->SetClientProperties(&props);
        }
    }

    void prevent_ducking_other_streams(IAudioClient* client) noexcept {
#ifdef __IAudioClientDuckingControl_INTERFACE_DEFINED__
        if (!client) {
            return;
        }
        ComPtr<IAudioClientDuckingControl> ducking;
        if (SUCCEEDED(client->GetService(IID_PPV_ARGS(ducking.GetAddressOf()))) && ducking) {
            (void) ducking->SetDuckingOptionsForCurrentStream(AUDIO_DUCKING_OPTIONS_DO_NOT_DUCK_OTHER_STREAMS);
        }
#else
        (void) client;
#endif
    }

    uint64_t stream_latency_ms(IAudioClient* client) noexcept {
        REFERENCE_TIME latency = 0;
        return SUCCEEDED(client->GetStreamLatency(&latency)) && latency > 0 ? latency / 10000 : 0;
    }

    uint32_t compute_delay_ms(uint64_t total_ms, UINT32 buffered_frames, int sample_rate_hz) noexcept {
        if (sample_rate_hz > 0) {
            total_ms += (static_cast<uint64_t>(buffered_frames) * 1000) / static_cast<uint64_t>(sample_rate_hz);
        }
        return static_cast<uint32_t>(std::min<uint64_t>(total_ms, kMaxDelayMs));
    }

    class WasapiAudioDeviceEngine final : public AudioDeviceEngine {
    public:
        ~WasapiAudioDeviceEngine() override {
            std::lock_guard lock(control_mutex_);
            stop_input_locked();
            stop_output_locked();
        }

        std::vector<AudioDeviceInfo> list_devices(AudioDirection direction) override {
            std::lock_guard lock(control_mutex_);
            const ComScope com;
            ComPtr<IMMDeviceEnumerator> enumerator;
            if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                        nullptr,
                                        CLSCTX_ALL,
                                        IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
                !enumerator) {
                return {};
            }

            const EDataFlow flow = (direction == AudioDirection::Input) ? eCapture : eRender;
            std::string default_id;
            {
                ComPtr<IMMDevice> def;
                if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(flow, eConsole, def.GetAddressOf())) && def) {
                    default_id = endpoint_id(def.Get());
                }
            }

            ComPtr<IMMDeviceCollection> collection;
            UINT count = 0;
            if (FAILED(enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, collection.GetAddressOf())) ||
                !collection || FAILED(collection->GetCount(&count))) {
                return {};
            }

            std::vector<AudioDeviceInfo> devices;
            devices.reserve(count);
            for (UINT i = 0; i < count; ++i) {
                ComPtr<IMMDevice> dev;
                if (FAILED(collection->Item(i, dev.GetAddressOf())) || !dev) {
                    continue;
                }
                std::string id = endpoint_id(dev.Get());
                if (id.empty()) {
                    continue;
                }
                std::string name = endpoint_name(dev.Get(), id);
                const bool is_def = !default_id.empty() && id == default_id;
                devices.push_back(AudioDeviceInfo{
                    .id = std::move(id),
                    .name = std::move(name),
                    .is_default = is_def,
                });
            }
            return devices;
        }

        bool start_input(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) override {
            std::lock_guard lock(control_mutex_);
            if (!cb || !config.valid()) {
                return false;
            }
            stop_input_locked();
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
            if (!input_running_.load(std::memory_order_acquire)) {
                input_device_id_ = normalized;
                return true;
            }
            // Drain the audio thread before moving a potentially mutable callback.
            auto saved_cb = stop_input_locked();
            return start_input_locked(normalized, input_config_, std::move(saved_cb));
        }

        bool start_output(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) override {
            std::lock_guard lock(control_mutex_);
            if (!cb || !config.valid()) {
                return false;
            }
            stop_output_locked();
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
            if (!output_running_.load(std::memory_order_acquire)) {
                output_device_id_ = normalized;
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
            if (!output_running_.load(std::memory_order_acquire)) {
                return false;
            }
            std::string active_id;
            {
                std::lock_guard lock(output_id_mutex_);
                active_id = active_output_endpoint_id_;
            }
            if (active_id.empty()) {
                return false;
            }
            const ComScope com;
            ComPtr<IMMDeviceEnumerator> enumerator;
            ComPtr<IMMDevice> def;
            if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                        nullptr,
                                        CLSCTX_ALL,
                                        IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
                !enumerator || FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, def.GetAddressOf())) ||
                !def) {
                return output_on_default_.load(std::memory_order_acquire);
            }
            return active_id == endpoint_id(def.Get());
        }

        std::string backend_name() const override { return "wasapi"; }

    private:
        bool open_capture_client(std::string_view device_id,
                                 AudioStreamConfig config,
                                 HANDLE ready_event,
                                 ComPtr<IAudioClient>& out_client,
                                 ComPtr<IAudioCaptureClient>& out_capture) {
            ComPtr<IMMDeviceEnumerator> enumerator;
            if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                        nullptr,
                                        CLSCTX_ALL,
                                        IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
                !enumerator) {
                return false;
            }
            ComPtr<IMMDevice> device;
            std::string resolved_id;
            if (FAILED(open_endpoint(enumerator.Get(), eCapture, device_id, device, resolved_id)) || !device) {
                return false;
            }
            ComPtr<IAudioClient> client;
            if (FAILED(device->Activate(
                    __uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(client.GetAddressOf()))) ||
                !client) {
                return false;
            }
            configure_client_properties(client.Get());
            const WAVEFORMATEX wfx = make_pcm16_format(config);
            const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, kWasapiBuffer100ns, 0, &wfx, nullptr)) ||
                FAILED(client->SetEventHandle(ready_event))) {
                return false;
            }
            ComPtr<IAudioCaptureClient> capture;
            if (FAILED(client->GetService(__uuidof(IAudioCaptureClient),
                                          reinterpret_cast<void**>(capture.GetAddressOf()))) ||
                !capture || FAILED(client->Start())) {
                return false;
            }
            out_client = std::move(client);
            out_capture = std::move(capture);
            return true;
        }

        bool open_render_client(std::string_view device_id,
                                AudioStreamConfig config,
                                HANDLE ready_event,
                                ComPtr<IAudioClient>& out_client,
                                ComPtr<IAudioRenderClient>& out_render,
                                UINT32& out_buffer_frames,
                                std::string& out_resolved_id) {
            ComPtr<IMMDeviceEnumerator> enumerator;
            if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                        nullptr,
                                        CLSCTX_ALL,
                                        IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
                !enumerator) {
                return false;
            }
            ComPtr<IMMDevice> device;
            if (FAILED(open_endpoint(enumerator.Get(), eRender, device_id, device, out_resolved_id)) || !device) {
                return false;
            }
            ComPtr<IAudioClient> client;
            if (FAILED(device->Activate(
                    __uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(client.GetAddressOf()))) ||
                !client) {
                return false;
            }
            configure_client_properties(client.Get());
            const WAVEFORMATEX wfx = make_pcm16_format(config);
            const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            UINT32 buffer_frames = 0;
            if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, kWasapiBuffer100ns, 0, &wfx, nullptr)) ||
                FAILED(client->SetEventHandle(ready_event)) || FAILED(client->GetBufferSize(&buffer_frames)) ||
                buffer_frames == 0) {
                return false;
            }
            prevent_ducking_other_streams(client.Get());
            ComPtr<IAudioRenderClient> render;
            if (FAILED(client->GetService(__uuidof(IAudioRenderClient),
                                          reinterpret_cast<void**>(render.GetAddressOf()))) ||
                !render) {
                return false;
            }
            // Prime initial buffer with silence so Start() begins cleanly.
            BYTE* prime = nullptr;
            if (SUCCEEDED(render->GetBuffer(buffer_frames, &prime)) && prime) {
                render->ReleaseBuffer(buffer_frames, AUDCLNT_BUFFERFLAGS_SILENT);
            }
            if (FAILED(client->Start())) {
                return false;
            }
            out_client = std::move(client);
            out_render = std::move(render);
            out_buffer_frames = buffer_frames;
            return true;
        }

        bool start_input_locked(std::string_view device_id, AudioStreamConfig config, CaptureCallback cb) {
            if (!input_framer_.configure(config)) {
                return false;
            }
            input_stop_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            input_ready_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!input_stop_event_ || !input_ready_event_) {
                close_input_events();
                return false;
            }

            input_config_ = config;
            input_callback_ = std::move(cb);
            input_device_id_ = is_default_id(device_id) ? std::string{} : std::string(device_id);
            input_callbacks_.store(0, std::memory_order_relaxed);
            input_frames_.store(0, std::memory_order_relaxed);
            input_overruns_.store(0, std::memory_order_relaxed);
            input_delay_ms_.store(0, std::memory_order_relaxed);

            std::atomic<int> startup_state{0}; // 0=pending, 1=ok, -1=failed
            input_running_.store(true, std::memory_order_release);
            input_thread_ = std::thread([this, &startup_state] { input_loop(startup_state); });
            while (startup_state.load(std::memory_order_acquire) == 0) {
                Sleep(1);
            }
            if (startup_state.load(std::memory_order_acquire) < 0) {
                stop_input_locked();
                return false;
            }
            return true;
        }

        CaptureCallback stop_input_locked() {
            input_running_.store(false, std::memory_order_release);
            if (input_stop_event_) {
                SetEvent(input_stop_event_);
            }
            if (input_thread_.joinable()) {
                input_thread_.join();
            }
            close_input_events();
            input_framer_.reset();
            input_delay_ms_.store(0, std::memory_order_relaxed);
            return std::exchange(input_callback_, {});
        }

        void close_input_events() noexcept {
            if (input_ready_event_) {
                CloseHandle(input_ready_event_);
                input_ready_event_ = nullptr;
            }
            if (input_stop_event_) {
                CloseHandle(input_stop_event_);
                input_stop_event_ = nullptr;
            }
        }

        void input_loop(std::atomic<int>& startup_state) {
            const ComScope com;
            const MmcssThreadGuard mmcss(L"Pro Audio");

            ComPtr<IAudioClient> client;
            ComPtr<IAudioCaptureClient> capture;
            if (!open_capture_client(input_device_id_, input_config_, input_ready_event_, client, capture)) {
                startup_state.store(-1, std::memory_order_release);
                return;
            }
            auto latency_ms = stream_latency_ms(client.Get());
            startup_state.store(1, std::memory_order_release);

            const HANDLE handles[2] = {input_stop_event_, input_ready_event_};
            const size_t frame_frames = input_framer_.frame_frames();
            const size_t channels = input_config_.channels;
            const int sample_rate_hz = input_config_.sample_rate_hz;

            while (input_running_.load(std::memory_order_acquire)) {
                const DWORD waited = WaitForMultipleObjects(2, handles, FALSE, kWaitTimeoutMs);
                if (waited == WAIT_OBJECT_0 || !input_running_.load(std::memory_order_acquire)) {
                    break;
                }

                bool invalidated = false;
                UINT32 packet_frames = 0;
                HRESULT hr = capture->GetNextPacketSize(&packet_frames);
                if (is_invalidated(hr)) {
                    invalidated = true;
                }

                while (!invalidated && SUCCEEDED(hr) && packet_frames > 0 &&
                       input_running_.load(std::memory_order_acquire)) {
                    BYTE* data = nullptr;
                    UINT32 num_frames = 0;
                    DWORD flags = 0;
                    hr = capture->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr);
                    if (is_invalidated(hr)) {
                        invalidated = true;
                        break;
                    }
                    if (FAILED(hr) || hr == AUDCLNT_S_BUFFER_EMPTY) {
                        break;
                    }

                    if (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) {
                        input_overruns_.fetch_add(1, std::memory_order_relaxed);
                    }

                    const uint32_t delay_ms = compute_delay_ms(latency_ms, num_frames, sample_rate_hz);
                    input_delay_ms_.store(delay_ms, std::memory_order_relaxed);

                    auto emit = [this, delay_ms, frame_frames, channels, sample_rate_hz](std::span<const int16_t> pcm) {
                        const AudioCaptureFrame frame{
                            .samples = pcm,
                            .sample_rate_hz = sample_rate_hz,
                            .channels = channels,
                            .delay_ms = delay_ms,
                            .capture_time_ns = steady_now_ns(),
                        };
                        input_callbacks_.fetch_add(1, std::memory_order_relaxed);
                        input_frames_.fetch_add(frame_frames, std::memory_order_relaxed);
                        input_callback_(frame);
                    };

                    if (num_frames > 0) {
                        if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) || !data) {
                            input_framer_.push_silence(num_frames, emit);
                        } else {
                            input_framer_.push(std::span<const int16_t>(reinterpret_cast<const int16_t*>(data),
                                                                        static_cast<size_t>(num_frames) * channels),
                                               emit);
                        }
                    }

                    hr = capture->ReleaseBuffer(num_frames);
                    if (FAILED(hr)) {
                        invalidated = is_invalidated(hr);
                        break;
                    }
                    hr = capture->GetNextPacketSize(&packet_frames);
                    if (is_invalidated(hr)) {
                        invalidated = true;
                    }
                }

                if (invalidated) {
                    if (client) {
                        client->Stop();
                    }
                    capture.Reset();
                    client.Reset();
                    input_framer_.reset();
                    while (input_running_.load(std::memory_order_acquire)) {
                        if (WaitForSingleObject(input_stop_event_, kReopenBackoffMs) == WAIT_OBJECT_0) {
                            break;
                        }
                        if (open_capture_client(input_device_id_, input_config_, input_ready_event_, client, capture)) {
                            latency_ms = stream_latency_ms(client.Get());
                            break;
                        }
                    }
                }
            }

            if (client) {
                client->Stop();
            }
        }

        bool start_output_locked(std::string_view device_id, AudioStreamConfig config, PlayoutCallback cb) {
            if (!output_framer_.configure(config)) {
                return false;
            }
            output_stop_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            output_ready_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!output_stop_event_ || !output_ready_event_) {
                close_output_events();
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

            std::atomic<int> startup_state{0};
            output_running_.store(true, std::memory_order_release);
            output_thread_ = std::thread([this, &startup_state] { output_loop(startup_state); });
            while (startup_state.load(std::memory_order_acquire) == 0) {
                Sleep(1);
            }
            if (startup_state.load(std::memory_order_acquire) < 0) {
                stop_output_locked();
                return false;
            }
            return true;
        }

        PlayoutCallback stop_output_locked() {
            output_running_.store(false, std::memory_order_release);
            output_on_default_.store(false, std::memory_order_release);
            if (output_stop_event_) {
                SetEvent(output_stop_event_);
            }
            if (output_thread_.joinable()) {
                output_thread_.join();
            }
            close_output_events();
            {
                std::lock_guard lock(output_id_mutex_);
                active_output_endpoint_id_.clear();
            }
            output_framer_.reset();
            output_delay_ms_.store(0, std::memory_order_relaxed);
            return std::exchange(output_callback_, {});
        }

        void close_output_events() noexcept {
            if (output_ready_event_) {
                CloseHandle(output_ready_event_);
                output_ready_event_ = nullptr;
            }
            if (output_stop_event_) {
                CloseHandle(output_stop_event_);
                output_stop_event_ = nullptr;
            }
        }

        void update_active_output_id(const std::string& resolved_id) {
            {
                std::lock_guard lock(output_id_mutex_);
                active_output_endpoint_id_ = resolved_id;
            }
            output_on_default_.store(output_device_id_.empty() && !resolved_id.empty(), std::memory_order_release);
        }

        void output_loop(std::atomic<int>& startup_state) {
            const ComScope com;
            const MmcssThreadGuard mmcss(L"Pro Audio");

            ComPtr<IAudioClient> client;
            ComPtr<IAudioRenderClient> render;
            UINT32 buffer_frames = 0;
            std::string resolved_id;
            if (!open_render_client(
                    output_device_id_, output_config_, output_ready_event_, client, render, buffer_frames, resolved_id)) {
                startup_state.store(-1, std::memory_order_release);
                return;
            }
            update_active_output_id(resolved_id);
            auto latency_ms = stream_latency_ms(client.Get());
            startup_state.store(1, std::memory_order_release);

            const HANDLE handles[2] = {output_stop_event_, output_ready_event_};
            const size_t channels = output_config_.channels;
            const int sample_rate_hz = output_config_.sample_rate_hz;
            bool first_tick = true;

            auto pull_10ms = [this, sample_rate_hz, channels](std::span<int16_t> dst) -> size_t {
                return output_callback_(AudioPlayoutRequest{
                    .samples = dst,
                    .sample_rate_hz = sample_rate_hz,
                    .channels = channels,
                });
            };

            while (output_running_.load(std::memory_order_acquire)) {
                const DWORD waited = WaitForMultipleObjects(2, handles, FALSE, kWaitTimeoutMs);
                if (waited == WAIT_OBJECT_0 || !output_running_.load(std::memory_order_acquire)) {
                    break;
                }

                UINT32 padding = 0;
                HRESULT hr = client->GetCurrentPadding(&padding);
                bool invalidated = is_invalidated(hr);

                if (!invalidated && SUCCEEDED(hr)) {
                    if (!first_tick && padding == 0) {
                        output_underruns_.fetch_add(1, std::memory_order_relaxed);
                    }
                    first_tick = false;
                    output_delay_ms_.store(compute_delay_ms(latency_ms, padding, sample_rate_hz),
                                           std::memory_order_relaxed);

                    const UINT32 available = buffer_frames > padding ? buffer_frames - padding : 0;
                    if (available > 0) {
                        BYTE* data = nullptr;
                        hr = render->GetBuffer(available, &data);
                        if (is_invalidated(hr)) {
                            invalidated = true;
                        } else if (SUCCEEDED(hr) && data) {
                            const auto res = output_framer_.pull(
                                std::span<int16_t>(reinterpret_cast<int16_t*>(data),
                                                   static_cast<size_t>(available) * channels),
                                pull_10ms);
                            hr = render->ReleaseBuffer(available, 0);
                            if (is_invalidated(hr)) {
                                invalidated = true;
                            }
                            output_callbacks_.fetch_add(res.callbacks, std::memory_order_relaxed);
                            output_frames_.fetch_add(res.frames_written, std::memory_order_relaxed);
                        }
                    }
                }

                if (invalidated) {
                    if (client) {
                        client->Stop();
                    }
                    render.Reset();
                    client.Reset();
                    update_active_output_id({});
                    output_framer_.reset();
                    first_tick = true;
                    while (output_running_.load(std::memory_order_acquire)) {
                        if (WaitForSingleObject(output_stop_event_, kReopenBackoffMs) == WAIT_OBJECT_0) {
                            break;
                        }
                        if (open_render_client(output_device_id_,
                                               output_config_,
                                               output_ready_event_,
                                               client,
                                               render,
                                               buffer_frames,
                                               resolved_id)) {
                            update_active_output_id(resolved_id);
                            latency_ms = stream_latency_ms(client.Get());
                            break;
                        }
                    }
                }
            }

            if (client) {
                client->Stop();
            }
        }

        mutable std::mutex control_mutex_;
        mutable std::mutex output_id_mutex_;
        std::string active_output_endpoint_id_;

        AudioStreamConfig input_config_{};
        CaptureCallback input_callback_;
        std::string input_device_id_;
        Pcm10msInputFramer input_framer_;
        HANDLE input_stop_event_ = nullptr;
        HANDLE input_ready_event_ = nullptr;
        std::thread input_thread_;
        std::atomic<bool> input_running_{false};
        std::atomic<uint64_t> input_callbacks_{0};
        std::atomic<uint64_t> input_frames_{0};
        std::atomic<uint64_t> input_overruns_{0};
        std::atomic<uint32_t> input_delay_ms_{0};

        AudioStreamConfig output_config_{};
        PlayoutCallback output_callback_;
        std::string output_device_id_;
        Pcm10msOutputFramer output_framer_;
        HANDLE output_stop_event_ = nullptr;
        HANDLE output_ready_event_ = nullptr;
        std::thread output_thread_;
        std::atomic<bool> output_running_{false};
        std::atomic<bool> output_on_default_{false};
        std::atomic<uint64_t> output_callbacks_{0};
        std::atomic<uint64_t> output_frames_{0};
        std::atomic<uint64_t> output_underruns_{0};
        std::atomic<uint32_t> output_delay_ms_{0};
    };
} // namespace

std::unique_ptr<sysaudio::AudioDeviceEngine> sysaudio::AudioDeviceEngine::create() {
    return std::make_unique<WasapiAudioDeviceEngine>();
}

#endif
