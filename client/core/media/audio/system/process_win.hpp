#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace driscord::media {

    [[nodiscard]] bool application_frame_host(uint32_t pid);
    [[nodiscard]] std::vector<uint32_t> process_ancestors(uint32_t pid);
    [[nodiscard]] uint32_t app_root_process(uint32_t pid);
    [[nodiscard]] std::string process_name(uint32_t pid);

} // namespace driscord::media
