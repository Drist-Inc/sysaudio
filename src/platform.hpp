#pragma once

#include <chrono>
#include <iostream>
#include <string>

#define LOG_ERROR() std::clog << "\nsysaudio error: "
#define LOG_WARNING() std::clog << "\nsysaudio warning: "
#define LOG_INFO() std::clog << "\nsysaudio: "

namespace sysaudio {
    inline constexpr auto kFrameDuration = std::chrono::milliseconds(10);
    inline constexpr auto kSystemCaptureTimeout = std::chrono::seconds(5);
    inline constexpr int64_t kSystemCaptureBuffer100ns = 200000;
    inline constexpr size_t kSystemPrebufferFrames = 2 * kFramesPer10ms;
    inline constexpr size_t kSystemMaxBufferedFrames = 20 * kFramesPer10ms;
    inline constexpr auto kPaEnumerateTimeout = std::chrono::seconds(3);
    inline constexpr std::string_view kDefaultAudioDeviceId = "default";
    namespace detail {
        inline std::string device_id(const std::string& name, size_t ordinal) {
            return "name:" + name + "#" + std::to_string(ordinal);
        }
    } // namespace detail
} // namespace sysaudio
