// SPDX-License-Identifier: MIT
#include "det_rt/malloc_guard.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

// 每线程独立计数：lock()/unlock()/violations()/allocations()/reset() 只影响当前线程。
// 这样推理线程（ORT 内部分配线程池、Ort::Value 等）的堆分配不会污染 1kHz 控制线程的
// 零分配证明；多线程下各自验证，互不干扰。
namespace {
thread_local bool t_locked = false;
thread_local std::uint64_t t_violations = 0;
thread_local std::uint64_t t_allocations = 0;

inline void note_allocation() noexcept {
    ++t_allocations;
    if (t_locked) ++t_violations;
}
}  // namespace

namespace det_rt::malloc_guard {

void lock() noexcept { t_locked = true; }
void unlock() noexcept { t_locked = false; }
bool locked() noexcept { return t_locked; }
std::uint64_t violations() noexcept { return t_violations; }
std::uint64_t allocations() noexcept { return t_allocations; }
void reset() noexcept {
    t_violations = 0;
    t_allocations = 0;
}

}  // namespace det_rt::malloc_guard

// ponytail: 只拦 C++ operator new/delete（含对齐版本）；malloc 直调走 LD_PRELOAD 变体，未纳入本仓
void* operator new(std::size_t size) {
    note_allocation();
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    note_allocation();
    return std::malloc(size ? size : 1);
}

void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
    return ::operator new(size, tag);
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    note_allocation();
    const std::size_t align = static_cast<std::size_t>(alignment);
    const std::size_t rounded = size ? ((size + align - 1) / align) * align : align;
    if (void* p = std::aligned_alloc(align, rounded)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t alignment) {
    return ::operator new(size, alignment);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
