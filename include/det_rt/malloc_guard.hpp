// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// 稳态零分配门禁：link 了 src/malloc_guard.cpp 的二进制里，
// lock() 之后当前线程的任何 operator new 都会计入 violations（不阻断，便于定位后一次性修完）。
// 计数与锁均为 thread_local：各线程独立验证，推理线程的分配不会污染控制线程的零分配证据；
// 可配合 det_rt::malloc_guard::ScopedThreadGuard RAII 使用。
namespace det_rt::malloc_guard {

void lock() noexcept;
void unlock() noexcept;
bool locked() noexcept;
std::uint64_t violations() noexcept;
std::uint64_t allocations() noexcept;
void reset() noexcept;

// RAII 便利封装：构造即 lock()，析构 unlock()；守卫状态与计数均为 thread_local。
struct ScopedThreadGuard {
    ScopedThreadGuard() noexcept { lock(); }
    ~ScopedThreadGuard() noexcept { unlock(); }
    ScopedThreadGuard(const ScopedThreadGuard&) = delete;
    ScopedThreadGuard& operator=(const ScopedThreadGuard&) = delete;
};

}  // namespace det_rt::malloc_guard
