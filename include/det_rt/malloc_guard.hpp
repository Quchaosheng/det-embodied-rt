// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

// 稳态零分配门禁：link 了 src/malloc_guard.cpp 的二进制里，
// lock() 之后任何 operator new 都会计数（不阻断，便于定位后一次性修完）。
namespace det_rt::malloc_guard {

void lock() noexcept;
void unlock() noexcept;
bool locked() noexcept;
std::uint64_t violations() noexcept;
std::uint64_t allocations() noexcept;
void reset() noexcept;

}  // namespace det_rt::malloc_guard
