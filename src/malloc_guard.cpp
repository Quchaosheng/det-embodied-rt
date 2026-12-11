// SPDX-License-Identifier: MIT
#include "det_rt/malloc_guard.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> g_locked{false};
std::atomic<std::uint64_t> g_violations{0};
std::atomic<std::uint64_t> g_allocations{0};

inline void note_allocation() noexcept {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (g_locked.load(std::memory_order_acquire)) g_violations.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

namespace det_rt::malloc_guard {

void lock() noexcept { g_locked.store(true, std::memory_order_release); }
void unlock() noexcept { g_locked.store(false, std::memory_order_release); }
bool locked() noexcept { return g_locked.load(std::memory_order_acquire); }
std::uint64_t violations() noexcept { return g_violations.load(std::memory_order_relaxed); }
std::uint64_t allocations() noexcept { return g_allocations.load(std::memory_order_relaxed); }
void reset() noexcept {
    g_violations.store(0, std::memory_order_relaxed);
    g_allocations.store(0, std::memory_order_relaxed);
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
