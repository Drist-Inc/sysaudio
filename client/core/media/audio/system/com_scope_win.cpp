#include "media/audio/system/com_scope_win.hpp"

#ifdef _WIN32

namespace driscord::media::detail {

    ComScope::ComScope()
        : result_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}

    ComScope::~ComScope() {
        if (SUCCEEDED(result_)) {
            CoUninitialize();
        }
    }

} // namespace driscord::media::detail

#endif
