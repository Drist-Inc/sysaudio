#pragma once

#include <memory>

namespace webrtc {
    class Thread;
}

namespace driscord::media {

#ifdef _WIN32
    inline constexpr bool kAttenuatesOtherApps = true;
#else
    inline constexpr bool kAttenuatesOtherApps = false;
#endif

    void opt_out_of_system_ducking();

    class OtherAppsAttenuation final {
    public:
        explicit OtherAppsAttenuation(webrtc::Thread& thread);
        ~OtherAppsAttenuation();

        OtherAppsAttenuation(const OtherAppsAttenuation&) = delete;
        OtherAppsAttenuation& operator=(const OtherAppsAttenuation&) = delete;

        void set_level(float level);
        void set_engaged(bool engaged);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace driscord::media
