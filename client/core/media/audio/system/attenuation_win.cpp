#include "media/audio/system/attenuation.hpp"
#include "media/media_config.hpp"
#include "utils/log.hpp"

#include "api/task_queue/pending_task_safety_flag.h"
#include "api/units/time_delta.h"
#include "rtc_base/thread.h"

// clang-format off
#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audiopolicy.h>
#include <wrl/client.h>
// clang-format on

#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace driscord::media {
    namespace {
        using Microsoft::WRL::ComPtr;

        class ComScope final {
        public:
            ComScope()
                : result_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}
            ~ComScope() {
                if (SUCCEEDED(result_)) {
                    CoUninitialize();
                }
            }

            ComScope(const ComScope&) = delete;
            ComScope& operator=(const ComScope&) = delete;

        private:
            HRESULT result_;
        };

        std::vector<ComPtr<IAudioSessionManager2>> session_managers(EDataFlow flow) {
            std::vector<ComPtr<IAudioSessionManager2>> managers;
            ComPtr<IMMDeviceEnumerator> enumerator;
            ComPtr<IMMDeviceCollection> devices;
            UINT count = 0;
            if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),
                                        nullptr,
                                        CLSCTX_ALL,
                                        IID_PPV_ARGS(enumerator.GetAddressOf()))) ||
                FAILED(enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, devices.GetAddressOf())) ||
                FAILED(devices->GetCount(&count))) {
                return managers;
            }
            for (UINT i = 0; i < count; ++i) {
                ComPtr<IMMDevice> device;
                ComPtr<IAudioSessionManager2> manager;
                if (SUCCEEDED(devices->Item(i, device.GetAddressOf())) &&
                    SUCCEEDED(device->Activate(__uuidof(IAudioSessionManager2),
                                               CLSCTX_ALL,
                                               nullptr,
                                               reinterpret_cast<void**>(manager.GetAddressOf())))) {
                    managers.push_back(std::move(manager));
                }
            }
            return managers;
        }

        std::wstring instance_of(IAudioSessionControl2* session) {
            LPWSTR id = nullptr;
            if (FAILED(session->GetSessionInstanceIdentifier(&id)) || !id) {
                return {};
            }
            std::wstring result(id);
            CoTaskMemFree(id);
            return result;
        }

        bool belongs_to_other_app(IAudioSessionControl2* session) {
            DWORD process = 0;
            return session->IsSystemSoundsSession() != S_OK && SUCCEEDED(session->GetProcessId(&process)) &&
                   process != GetCurrentProcessId();
        }

        bool still_ours(ISimpleAudioVolume* volume, float set) {
            float current = 0.0f;
            return SUCCEEDED(volume->GetMasterVolume(&current)) && std::abs(current - set) < kAttenuationTolerance;
        }
    } // namespace

    void opt_out_of_system_ducking() {
        const ComScope com;
        for (const auto& manager : session_managers(eAll)) {
            ComPtr<IAudioSessionControl> control;
            ComPtr<IAudioSessionControl2> session;
            if (SUCCEEDED(manager->GetAudioSessionControl(nullptr, 0, control.GetAddressOf())) &&
                SUCCEEDED(control.As(&session))) {
                (void) session->SetDuckingPreference(TRUE);
            }
        }
    }

    struct OtherAppsAttenuation::Impl {
        struct Lowered {
            ComPtr<ISimpleAudioVolume> volume;
            float original = 1.0f;
            float set = 1.0f;
            bool ours = true;
        };

        explicit Impl(webrtc::Thread& thread)
            : thread(thread) {}

        webrtc::Thread& thread;
        webrtc::ScopedTaskSafety safety;
        float level = 0.0f;
        bool engaged = false;
        uint64_t rescan_serial = 0;
        std::map<std::wstring, Lowered> lowered;

        [[nodiscard]] float attenuation() const { return engaged ? level : 0.0f; }

        void apply() {
            const float target = attenuation();
            if (target <= 0.0f) {
                restore();
                return;
            }
            for (auto& [id, session] : lowered) {
                if (session.ours && still_ours(session.volume.Get(), session.set)) {
                    session.set = session.original * (1.0f - target);
                    (void) session.volume->SetMasterVolume(session.set, nullptr);
                } else {
                    session.ours = false;
                }
            }
            scan(target);
            const auto serial = ++rescan_serial;
            thread.PostDelayedTask(
                webrtc::SafeTask(safety.flag(),
                                 [this, serial] {
                                     if (serial == rescan_serial) {
                                         apply();
                                     }
                                 }),
                webrtc::TimeDelta::Millis(
                    std::chrono::duration_cast<std::chrono::milliseconds>(kAttenuationRescan).count()));
        }

        void scan(float target) {
            const auto before = lowered.size();
            for (const auto& manager : session_managers(eRender)) {
                ComPtr<IAudioSessionEnumerator> sessions;
                int count = 0;
                if (FAILED(manager->GetSessionEnumerator(sessions.GetAddressOf())) ||
                    FAILED(sessions->GetCount(&count))) {
                    continue;
                }
                for (int i = 0; i < count; ++i) {
                    ComPtr<IAudioSessionControl> control;
                    ComPtr<IAudioSessionControl2> session;
                    ComPtr<ISimpleAudioVolume> volume;
                    float original = 1.0f;
                    if (FAILED(sessions->GetSession(i, control.GetAddressOf())) || FAILED(control.As(&session)) ||
                        !belongs_to_other_app(session.Get())) {
                        continue;
                    }
                    auto id = instance_of(session.Get());
                    if (id.empty() || lowered.contains(id) || FAILED(control.As(&volume)) ||
                        FAILED(volume->GetMasterVolume(&original))) {
                        continue;
                    }
                    const float set = original * (1.0f - target);
                    if (SUCCEEDED(volume->SetMasterVolume(set, nullptr))) {
                        lowered.emplace(std::move(id), Lowered{std::move(volume), original, set, true});
                    }
                }
            }
            if (lowered.size() > before) {
                LOG_INFO() << "Attenuation: lowered " << lowered.size() - before << " audio sessions by " << target;
            }
        }

        void restore() {
            ++rescan_serial;
            for (auto& [id, session] : lowered) {
                if (session.ours && still_ours(session.volume.Get(), session.set)) {
                    (void) session.volume->SetMasterVolume(session.original, nullptr);
                }
            }
            if (!lowered.empty()) {
                LOG_INFO() << "Attenuation: restored " << lowered.size() << " audio sessions";
            }
            lowered.clear();
        }
    };

    OtherAppsAttenuation::OtherAppsAttenuation(webrtc::Thread& thread)
        : impl_(std::make_unique<Impl>(thread)) {}

    OtherAppsAttenuation::~OtherAppsAttenuation() {
        RTC_DCHECK(impl_->thread.IsCurrent());
        impl_->restore();
    }

    void OtherAppsAttenuation::set_level(float level) {
        impl_->thread.PostTask(webrtc::SafeTask(impl_->safety.flag(), [impl = impl_.get(), level] {
            impl->level = level;
            impl->apply();
        }));
    }

    void OtherAppsAttenuation::set_engaged(bool engaged) {
        impl_->thread.PostTask(webrtc::SafeTask(impl_->safety.flag(), [impl = impl_.get(), engaged] {
            impl->engaged = engaged;
            LOG_INFO() << "Attenuation: engaged " << engaged << ", level " << impl->level;
            impl->apply();
        }));
    }

} // namespace driscord::media
