#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace eeg {

// Fixed-capacity, allocation-free ring buffer for real-time streaming DSP.
template <typename T, std::size_t Capacity>
class RingBuffer {
    static_assert(Capacity > 0, "RingBuffer Capacity must be greater than zero.");

public:
    constexpr RingBuffer() noexcept = default;

    void reset() noexcept {
        buffer_.fill(T{0});
        head_ = 0;
        count_ = 0;
    }

    void push(T sample) noexcept {
        buffer_[head_] = sample;
        head_ = advance(head_, 1);
        if (count_ < Capacity) {
            ++count_;
        }
    }

    void push_block(const T* samples, std::size_t n) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            push(samples[i]);
        }
    }

    [[nodiscard]] constexpr std::size_t capacity() const noexcept {
        return Capacity;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return count_;
    }

    [[nodiscard]] bool full() const noexcept {
        return count_ == Capacity;
    }

    // Access the i-th oldest element currently stored (0 = oldest, size()-1 = newest).
    [[nodiscard]] T operator[](std::size_t index) const noexcept {
        const std::size_t oldest = (count_ == Capacity) ? head_ : 0;
        return buffer_[advance(oldest, index)];
    }

    // Copy full buffer in chronological order (oldest -> newest) using two contiguous blocks.
    void copy_chronological(std::array<T, Capacity>& dest) const noexcept {
        if (count_ < Capacity) {
            std::fill(dest.begin(), dest.end(), T{0});
            std::copy_n(buffer_.begin(), count_, dest.begin());
            return;
        }
        const std::size_t first_chunk = Capacity - head_;
        std::copy_n(buffer_.begin() + head_, first_chunk, dest.begin());
        std::copy_n(buffer_.begin(), head_, dest.begin() + first_chunk);
    }

private:
    static constexpr bool kIsPowerOfTwo = (Capacity & (Capacity - 1)) == 0;

    [[nodiscard]] static constexpr std::size_t advance(std::size_t idx, std::size_t step) noexcept {
        if constexpr (kIsPowerOfTwo) {
            return (idx + step) & (Capacity - 1);
        } else {
            return (idx + step) % Capacity;
        }
    }

    std::array<T, Capacity> buffer_{};
    std::size_t head_{0};
    std::size_t count_{0};
};

}  // namespace eeg
