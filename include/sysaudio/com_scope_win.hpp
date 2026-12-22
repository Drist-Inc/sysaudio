#pragma once

#ifdef _WIN32

#include <objbase.h>

namespace sysaudio::detail {

    class ComScope final {
    public:
        ComScope();
        ~ComScope();

        ComScope(const ComScope&) = delete;
        ComScope& operator=(const ComScope&) = delete;

    private:
        HRESULT result_;
    };

} // namespace sysaudio::detail

#endif
