#include "media/audio/system/attenuation.hpp"

// clang-format off
#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audiopolicy.h>
#include <wrl/client.h>
// clang-format on

#include "media/audio/system/com_scope_win.hpp"

#include <vector>

namespace driscord::media {
    namespace {
        using Microsoft::WRL::ComPtr;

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
    } // namespace

    void opt_out_of_system_ducking() {
        const detail::ComScope com;
        for (const auto& manager : session_managers(eAll)) {
            ComPtr<IAudioSessionControl> control;
            ComPtr<IAudioSessionControl2> session;
            if (SUCCEEDED(manager->GetAudioSessionControl(nullptr, 0, control.GetAddressOf())) &&
                SUCCEEDED(control.As(&session))) {
                (void) session->SetDuckingPreference(TRUE);
            }
        }
    }

} // namespace driscord::media
