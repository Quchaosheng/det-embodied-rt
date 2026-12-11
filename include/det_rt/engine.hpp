// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace det_rt {

inline constexpr std::size_t kActionDof = 14;
inline constexpr std::size_t kActionHorizon = 50;

// 接入层产物：一帧观测。真实实现里 camera 字段换成 V4L2/dma-buf 句柄 + 硬件曝光时间戳。
struct ObsFrame {
    std::uint64_t frame_id{0};
    std::uint64_t capture_ns{0};
    std::array<float, 3> camera_means{};
};

// 引擎层产物：一块连续动作（generation 用来让下游识别"这是新块还是重发"）。
struct ActionChunkOut {
    std::uint64_t generation{0};
    std::uint64_t infer_start_ns{0};
    std::uint64_t ready_ns{0};
    std::array<std::array<float, kActionDof>, kActionHorizon> q{};
};

// 引擎层边界：只负责"观测 → 动作块"，不碰控制环、不碰显存规划细节。
// 真实实现（TensorRT）挂在这个接口后面；替身实现让无卡环境也能跑通全链路与压测。
class IEngine {
public:
    virtual ~IEngine() = default;
    virtual bool infer(const ObsFrame& obs, ActionChunkOut& out) noexcept = 0;
};

// 无依赖替身：延迟与抖动可配，轨迹由帧号确定生成，便于复现实验。
class SyntheticEngine final : public IEngine {
public:
    explicit SyntheticEngine(std::uint64_t latency_ns, std::uint64_t jitter_ns = 0) noexcept
        : latency_ns_(latency_ns), jitter_ns_(jitter_ns) {}

    bool infer(const ObsFrame& obs, ActionChunkOut& out) noexcept override {
        const std::uint64_t start = now_ns();
        const std::uint64_t jitter = jitter_ns_ == 0 ? 0 : (mix(obs.frame_id) % jitter_ns_);
        const std::uint64_t deadline = start + latency_ns_ + jitter;
        while (now_ns() < deadline) {
        }  // 忙等：模拟推理把算力占满
        out.generation = obs.frame_id + 1;
        out.infer_start_ns = start;
        out.ready_ns = now_ns();
        const double phase = 0.05 * static_cast<double>(obs.frame_id);
        for (std::size_t s = 0; s < kActionHorizon; ++s) {
            for (std::size_t j = 0; j < kActionDof; ++j) {
                out.q[s][j] = static_cast<float>(0.4 * std::sin(phase + 0.02 * static_cast<double>(s) +
                                                               0.1 * static_cast<double>(j)));
            }
        }
        return true;
    }

    std::uint64_t latency_ns() const noexcept { return latency_ns_; }

private:
    static std::uint64_t now_ns() noexcept {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count());
    }

    static std::uint64_t mix(std::uint64_t v) noexcept {
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return v;
    }

    std::uint64_t latency_ns_{0};
    std::uint64_t jitter_ns_{0};
};

}  // namespace det_rt
