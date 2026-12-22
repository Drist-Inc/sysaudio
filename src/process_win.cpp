#include "sysaudio/process_win.hpp"

// clang-format off
#include <windows.h>
#include <tlhelp32.h>
// clang-format on

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>

namespace sysaudio {
    namespace {
        std::string wide_to_utf8(const wchar_t* text) {
            const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
            if (size <= 1)
                return {};
            std::string result(size, '\0');
            if (!WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), size, nullptr, nullptr))
                return {};
            result.pop_back();
            return result;
        }

        struct HandleCloser {
            void operator()(HANDLE handle) const { CloseHandle(handle); }
        };
        using Handle = std::unique_ptr<void, HandleCloser>;

        Handle open_process(uint32_t pid) { return Handle(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)); }

        std::optional<uint64_t> creation_time(uint32_t pid) {
            const auto process = open_process(pid);
            FILETIME created{};
            FILETIME exited{};
            FILETIME kernel{};
            FILETIME user{};
            if (!process || !GetProcessTimes(process.get(), &created, &exited, &kernel, &user)) {
                return std::nullopt;
            }
            return (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
        }

        std::unordered_map<uint32_t, uint32_t> process_parents() {
            std::unordered_map<uint32_t, uint32_t> parents;
            const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if (snapshot == INVALID_HANDLE_VALUE) {
                return parents;
            }
            const Handle owned(snapshot);
            PROCESSENTRY32W entry{};
            entry.dwSize = sizeof(entry);
            for (BOOL found = Process32FirstW(snapshot, &entry); found; found = Process32NextW(snapshot, &entry)) {
                parents.emplace(entry.th32ProcessID, entry.th32ParentProcessID);
            }
            return parents;
        }

        std::wstring process_image(uint32_t pid) {
            const auto process = open_process(pid);
            if (!process) {
                return {};
            }
            std::wstring path(UNICODE_STRING_MAX_CHARS, L'\0');
            auto size = static_cast<DWORD>(path.size());
            if (!QueryFullProcessImageNameW(process.get(), 0, path.data(), &size)) {
                return {};
            }
            path.resize(size);
            return path;
        }

        bool same_path(const std::wstring& left, const std::wstring& right) {
            return !left.empty() && CompareStringOrdinal(left.c_str(),
                                                         static_cast<int>(left.size()),
                                                         right.c_str(),
                                                         static_cast<int>(right.size()),
                                                         TRUE) == CSTR_EQUAL;
        }

        std::string file_description(const std::wstring& image) {
            DWORD ignored = 0;
            const DWORD size = GetFileVersionInfoSizeW(image.c_str(), &ignored);
            if (size == 0) {
                return {};
            }
            std::vector<std::byte> data(size);
            if (!GetFileVersionInfoW(image.c_str(), 0, size, data.data())) {
                return {};
            }
            struct Translation {
                WORD language;
                WORD code_page;
            };
            Translation* translations = nullptr;
            UINT length = 0;
            if (!VerQueryValueW(data.data(),
                                L"\\VarFileInfo\\Translation",
                                reinterpret_cast<void**>(&translations),
                                &length)) {
                return {};
            }
            for (const auto& translation : std::span(translations, length / sizeof(Translation))) {
                const auto key = std::format(L"\\StringFileInfo\\{:04x}{:04x}\\FileDescription",
                                             translation.language,
                                             translation.code_page);
                wchar_t* text = nullptr;
                UINT chars = 0;
                if (VerQueryValueW(data.data(), key.c_str(), reinterpret_cast<void**>(&text), &chars) && chars > 1) {
                    if (auto description = wide_to_utf8(text); !description.empty()) {
                        return description;
                    }
                }
            }
            return {};
        }
    } // namespace

    bool application_frame_host(uint32_t pid) {
        std::wstring host(MAX_PATH, L'\0');
        const UINT length = GetSystemDirectoryW(host.data(), static_cast<UINT>(host.size()));
        if (length == 0 || length >= host.size()) {
            return false;
        }
        host.resize(length);
        host += L"\\ApplicationFrameHost.exe";
        return same_path(process_image(pid), host);
    }

    std::vector<uint32_t> process_ancestors(uint32_t pid) {
        std::vector<uint32_t> ancestors;
        auto child_created = creation_time(pid);
        if (!child_created) {
            return ancestors;
        }
        const auto parents = process_parents();
        for (auto parent = parents.find(pid); parent != parents.end(); parent = parents.find(parent->second)) {
            const uint32_t id = parent->second;
            if (id == 0 || id == pid || std::ranges::find(ancestors, id) != ancestors.end()) {
                break;
            }
            const auto created = creation_time(id);
            if (!created || *created > *child_created) {
                break;
            }
            ancestors.push_back(id);
            child_created = created;
        }
        return ancestors;
    }

    uint32_t app_root_process(uint32_t pid) {
        const auto image = process_image(pid);
        uint32_t root = pid;
        if (image.empty()) {
            return root;
        }
        for (const uint32_t parent : process_ancestors(pid)) {
            if (!same_path(process_image(parent), image)) {
                break;
            }
            root = parent;
        }
        return root;
    }

    std::string process_name(uint32_t pid) {
        const auto image = process_image(pid);
        if (image.empty()) {
            return {};
        }
        if (auto description = file_description(image); !description.empty()) {
            return description;
        }
        return wide_to_utf8(std::filesystem::path(image).stem().c_str());
    }

} // namespace sysaudio
