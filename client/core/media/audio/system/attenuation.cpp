#include "media/audio/system/attenuation.hpp"

namespace driscord::media {

    struct OtherAppsAttenuation::Impl {};

    void opt_out_of_system_ducking() {}

    OtherAppsAttenuation::OtherAppsAttenuation(webrtc::Thread&) {}
    OtherAppsAttenuation::~OtherAppsAttenuation() = default;

    void OtherAppsAttenuation::set_level(float) {}

    void OtherAppsAttenuation::set_engaged(bool) {}

} // namespace driscord::media
