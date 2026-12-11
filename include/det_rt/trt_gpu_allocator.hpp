// SPDX-License-Identifier: MIT
#pragma once
// 把启动期切好的显存 arena 包成 TensorRT 的 IGpuAllocator：
// TensorRT 建 engine / 建 context 时申请的每一块显存都从 arena 里切，
// lock() 之后再有申请就记违例并返回 nullptr（TensorRT 自己会报错），
// 于是"稳态 0 cudaMalloc"从口号变成可断言的行为。
//
// 需要 -DDET_RT_HAS_TENSORRT=1 且链接 nvinfer + cudart。
// 本机没有 TensorRT 头文件，**这份实现没有编译验证过**。
#if defined(DET_RT_HAS_TENSORRT)
#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace det_rt {

class TrtArenaAllocator final : public nvinfer1::IGpuAllocator {
public:
    explicit TrtArenaAllocator(std::size_t capacity_bytes, std::size_t default_alignment = 256)
        : default_alignment_(default_alignment), capacity_(capacity_bytes) {
        if (cudaMalloc(&base_, capacity_bytes) != cudaSuccess) {
            throw std::runtime_error("TrtArenaAllocator: cudaMalloc 失败");
        }
    }

    ~TrtArenaAllocator() override {
        if (base_ != nullptr) cudaFree(base_);
    }

    TrtArenaAllocator(const TrtArenaAllocator&) = delete;
    TrtArenaAllocator& operator=(const TrtArenaAllocator&) = delete;

    void* allocate(std::uint64_t size, std::uint64_t alignment, std::uint32_t /*flags*/) noexcept override {
        if (locked_.load(std::memory_order_acquire)) {  // 锁死后只记账，不给内存
            violations_.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const std::size_t align = alignment == 0 ? default_alignment_ : static_cast<std::size_t>(alignment);
        if (align == 0 || (align & (align - 1)) != 0) {
            violations_.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const std::size_t start = (cursor_ + align - 1) & ~(align - 1);
        if (start > capacity_ || size > capacity_ - start) {
            violations_.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        cursor_ = start + static_cast<std::size_t>(size);
        if (cursor_ > high_water_) high_water_ = cursor_;
        return static_cast<std::uint8_t*>(base_) + start;
    }

    bool deallocate(void* /*memory*/) noexcept override {
        return true;  // arena 不做单块回收：整块在析构时统一 cudaFree
    }

    void lock() noexcept { locked_.store(true, std::memory_order_release); }
    bool locked() const noexcept { return locked_.load(std::memory_order_acquire); }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t high_water_mark() const noexcept { return high_water_; }
    std::uint64_t violations() const noexcept { return violations_.load(std::memory_order_relaxed); }

private:
    void* base_{nullptr};
    std::size_t default_alignment_;
    std::size_t capacity_{0};
    std::size_t cursor_{0};
    std::size_t high_water_{0};
    std::atomic<bool> locked_{false};
    std::atomic<std::uint64_t> violations_{0};
};

}  // namespace det_rt

#endif  // DET_RT_HAS_TENSORRT
