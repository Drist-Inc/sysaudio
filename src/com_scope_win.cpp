#include "sysaudio/com_scope_win.hpp"

#ifdef _WIN32

namespace sysaudio::detail {

    ComScope::ComScope()
        : result_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}

    ComScope::~ComScope() {
        if (SUCCEEDED(result_)) {
            CoUninitialize();
        }
    }

} // namespace sysaudio::detail

#endif
