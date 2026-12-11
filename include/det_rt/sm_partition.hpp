// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <stdexcept>

#if defined(DET_RT_HAS_CUDA)
#include <cuda.h>
#endif

namespace det_rt {

// Orin 16 SM 的典型切法：4 SM 专供急停哨兵与动作头，12 SM 给后台多轮思考。
struct SmSplitConfig {
    std::uint32_t urgent_sms{4};
    std::uint32_t background_sms{12};

    constexpr bool valid() const noexcept { return urgent_sms > 0 && background_sms > 0; }
};

// CUDA 12.4+ Green Contexts：在硬件层把 SM 切成互不抢队列的两组，
// 这样后台大算子 Prefill 再长也堵不住高优控制流（Stream 优先级只能在 kernel 边界抢）。
// 本文件在没有 CUDA 头文件时退化为纯配置校验，macOS 上即可编译测试。
class SmPartitionManager {
public:
    explicit SmPartitionManager(SmSplitConfig cfg) : cfg_(cfg) {
        if (!cfg_.valid()) throw std::invalid_argument("SmPartitionManager: empty SM split");
#if defined(DET_RT_HAS_CUDA)
        // 任一 CUDA 调用失败都退化成纯配置模式，不抛异常：
        // 板子上 CUDA < 12.4 时应该继续跑其余路径，而不是整个进程起不来。
        if (cuInit(0) != CUDA_SUCCESS) { degraded_ = true; return; }
        CUdevice dev{};
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { degraded_ = true; return; }

        CUdevResource all{};
        if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) { degraded_ = true; return; }
        unsigned int groups = 1;
        if (cuDevSmResourceSplitByCount(&urgent_res_, &groups, &all, &background_res_, 0U, cfg_.urgent_sms) !=
            CUDA_SUCCESS) { degraded_ = true; return; }

        CUdevResourceDesc urgent_desc{};
        CUdevResourceDesc background_desc{};
        if (cuDevResourceGenerateDesc(&urgent_desc, &urgent_res_, 1) != CUDA_SUCCESS ||
            cuDevResourceGenerateDesc(&background_desc, &background_res_, 1) != CUDA_SUCCESS) {
            degraded_ = true;
            return;
        }
        if (cuGreenCtxCreate(&urgent_ctx_, urgent_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
            cuGreenCtxCreate(&background_ctx_, background_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            degraded_ = true;
            return;
        }
        if (cuGreenCtxStreamCreate(&urgent_stream_, urgent_ctx_, CU_STREAM_NON_BLOCKING, -1) != CUDA_SUCCESS ||
            cuGreenCtxStreamCreate(&background_stream_, background_ctx_, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
            degraded_ = true;
            return;
        }
        active_ = true;
#endif
    }

#if defined(DET_RT_HAS_CUDA)
    ~SmPartitionManager() {
        if (urgent_stream_) cuStreamDestroy(urgent_stream_);
        if (background_stream_) cuStreamDestroy(background_stream_);
        if (urgent_ctx_) cuGreenCtxDestroy(urgent_ctx_);
        if (background_ctx_) cuGreenCtxDestroy(background_ctx_);
    }
    SmPartitionManager(const SmPartitionManager&) = delete;
    SmPartitionManager& operator=(const SmPartitionManager&) = delete;

    CUstream urgent_stream() const noexcept { return urgent_stream_; }
    CUstream background_stream() const noexcept { return background_stream_; }
#endif

    // 硬件切片是否真的生效；false = 退化成纯配置，调用方应回退到 cgroup / SCHED_FIFO
    bool active() const noexcept {
#if defined(DET_RT_HAS_CUDA)
        return active_;
#else
        return false;
#endif
    }
    bool degraded() const noexcept {
#if defined(DET_RT_HAS_CUDA)
        return degraded_;
#else
        return false;
#endif
    }

    std::uint32_t urgent_sm_count() const noexcept { return cfg_.urgent_sms; }
    std::uint32_t background_sm_count() const noexcept { return cfg_.background_sms; }

private:
    SmSplitConfig cfg_;
#if defined(DET_RT_HAS_CUDA)
    CUdevResource urgent_res_{};
    CUdevResource background_res_{};
    CUgreenCtx urgent_ctx_{nullptr};
    CUgreenCtx background_ctx_{nullptr};
    CUstream urgent_stream_{nullptr};
    CUstream background_stream_{nullptr};
    bool active_{false};
    bool degraded_{false};
#endif
};

}  // namespace det_rt
