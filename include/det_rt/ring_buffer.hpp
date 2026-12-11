// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace det_rt {

// 单生产者单消费者无锁环形队列（SPSC）。
//
// 和三缓冲的分工：
//   三缓冲（triple_buffer.hpp）只保留"最新一帧"，中间值会被覆盖 —— 适合控制指令；
//   环形队列保留"每一条事件"，满了就报错不覆盖 —— 适合 eBPF 事件、日志、遥测。
//
// 索引用 2 的幂掩码代替取模；head/tail 各自只被一方写，靠 acquire/release 配对。
// 容量必须 2 的幂，编译期断言。
template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert(std::is_trivially_copyable_v<T>, "环形队列只接受平凡可拷贝载荷");
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "容量必须是 2 的幂");

public:
    // 满则返回 false 且不覆盖——事件流丢一条比悄悄覆盖一条安全。
    bool push(const T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) return false;  // full
        slots_[head].value = value;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) return false;  // empty
        out = slots_[tail].value;
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    std::size_t size() const noexcept {
        const std::size_t head = head_.load(std::memory_order_acquire);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        return (head + Capacity - tail) & kMask;
    }

    bool empty() const noexcept { return size() == 0; }
    static constexpr std::size_t capacity() noexcept { return Capacity - 1; }  // 留一格判满

private:
    static constexpr std::size_t kMask = Capacity - 1;

    struct alignas(64) Slot {
        T value{};
    };

    std::array<Slot, Capacity> slots_{};
    alignas(64) std::atomic<std::size_t> head_{0};  // 只有生产者写
    alignas(64) std::atomic<std::size_t> tail_{0};  // 只有消费者写
};

}  // namespace det_rt
