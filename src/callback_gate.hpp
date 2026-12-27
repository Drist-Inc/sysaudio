#pragma once

#include <atomic>
#include <thread>

namespace sysaudio::detail {
    // Only control threads may wait. The audio thread makes a single try_lock attempt.
    class CallbackGate final {
    public:
        bool try_lock() noexcept { return !busy_.test_and_set(std::memory_order_acquire); }

        void lock() noexcept {
            while (!try_lock())
                std::this_thread::yield();
        }

        void unlock() noexcept { busy_.clear(std::memory_order_release); }

    private:
        std::atomic_flag busy_{};
    };
} // namespace sysaudio::detail
