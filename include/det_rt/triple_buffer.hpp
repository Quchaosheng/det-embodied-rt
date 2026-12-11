// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace det_rt {

// Wait-Free SPSC 三缓冲：写端只覆盖自己独占的槽，读端只读自己独占的槽，
// 双方各一次 atomic exchange，最坏执行时间 O(1)，不存在重试饥饿与优先级反转。
template <typename T>
class WaitFreeTripleBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "triple buffer 只接受平凡可拷贝载荷");

public:
    void publish(const T& value) noexcept {
        slots_[back_].value = value;
        const unsigned prev = latest_.exchange(back_ | kDirty, std::memory_order_acq_rel);
        back_ = prev & kIndexMask;
    }

    // 无新数据时返回 false，且不触碰 out
    bool consume(T& out) noexcept {
        if ((latest_.load(std::memory_order_acquire) & kDirty) == 0U) return false;
        const unsigned prev = latest_.exchange(front_, std::memory_order_acq_rel);
        front_ = prev & kIndexMask;
        out = slots_[front_].value;
        return true;
    }

private:
    static constexpr unsigned kDirty = 0x4U;
    static constexpr unsigned kIndexMask = 0x3U;

    struct alignas(64) Slot {
        T value{};
    };

    std::array<Slot, 3> slots_{};
    alignas(64) std::atomic<unsigned> latest_{2U};  // 槽 2 为初始"最新"，无脏位
    unsigned back_{0U};                              // 写端私有
    unsigned front_{1U};                             // 读端私有
};

}  // namespace det_rt
