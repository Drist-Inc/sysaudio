#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace sysaudio {

    template<typename T>
    class PrimedRing {
    public:
        PrimedRing(size_t capacity, size_t trim_target, size_t prime_threshold)
            : items_(capacity)
            , trim_target_(std::min(trim_target, capacity))
            , prime_threshold_(prime_threshold) {}

        size_t push(std::span<const T> items) {
            size_t dropped = 0;
            if (size_ + items.size() > items_.size()) {
                dropped = size_ + items.size() - trim_target_;
                const size_t queued = std::min(dropped, size_);
                head_ = wrap(head_ + queued);
                size_ -= queued;
                items = items.subspan(dropped - queued);
            }
            size_t tail = wrap(head_ + size_);
            while (!items.empty()) {
                const size_t run = std::min(items.size(), items_.size() - tail);
                std::ranges::copy(items.first(run), items_.begin() + static_cast<std::ptrdiff_t>(tail));
                items = items.subspan(run);
                size_ += run;
                tail = 0;
            }
            return dropped;
        }

        size_t push(const T& item) { return push(std::span<const T>(&item, 1)); }

        template<typename Write>
        size_t emplace(Write&& write) {
            size_t dropped = 0;
            if (size_ == items_.size()) {
                dropped = size_ + 1 - trim_target_;
                const size_t queued = std::min(dropped, size_);
                head_ = wrap(head_ + queued);
                size_ -= queued;
                if (queued < dropped) {
                    return dropped;
                }
            }
            write(items_[wrap(head_ + size_)]);
            ++size_;
            return dropped;
        }

        template<typename Visit>
        size_t pop(size_t count, Visit&& visit) {
            if (!primed_) {
                if (size_ < prime_threshold_) {
                    return 0;
                }
                primed_ = true;
            }
            const size_t taken = std::min(count, size_);
            for (size_t left = taken; left > 0;) {
                const size_t run = std::min(left, items_.size() - head_);
                visit(std::span<const T>(items_).subspan(head_, run));
                head_ = wrap(head_ + run);
                size_ -= run;
                left -= run;
            }
            if (taken < count) {
                primed_ = false;
            }
            return taken;
        }

        [[nodiscard]] size_t size() const noexcept { return size_; }

    private:
        [[nodiscard]] size_t wrap(size_t index) const noexcept {
            return index < items_.size() ? index : index - items_.size();
        }

        std::vector<T> items_;
        const size_t trim_target_;
        const size_t prime_threshold_;
        size_t head_ = 0;
        size_t size_ = 0;
        bool primed_ = false;
    };

} // namespace sysaudio
