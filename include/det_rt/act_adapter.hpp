// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "det_rt/act_aloha_stats.hpp"
#include "det_rt/rtc_controller.hpp"

namespace det_rt {

// ACT Model Adapter：把一帧真实观测（原始 RGB HWC uint8 + 14 维原始状态）转换成
// ACT 的 100×14 绝对关节目标块，并映射到 RtcController<14, 100, 8> 的时间契约。
//
// 与 det-embodied-rt 原有合成路径的关系：
//   - engine.hpp 的 50×14 合成引擎（SyntheticEngine / RtcController<14,50,8>）保留不动；
//   - ACT 是另一条真实模型路径：horizon=100（100×20ms=2s）、输入是 3×480×640 图像 + 14 维状态。
// 两者共享 RtcController 的时间契约（step_period 与 servo 分离、hold_last=0、fail-closed）。

using ActRtcController = RtcController<kActDof, kActHorizon, 8>;

// 一帧 ACT 观测。rgb 指向原始相机帧（RGB 排列、HWC、uint8），不做拷贝；
// state 是原始（未归一化）的 14 维关节/夹爪状态。
struct ActObs {
    std::uint64_t frame_id{0};
    std::uint64_t capture_ns{0};        // 观测采集时刻；动作块 start_ns 必须用它
    const std::uint8_t* rgb{nullptr};   // width*height*3 字节
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::array<float, kActDof> state{};  // 原始状态（未归一化）
};

// 一块 ACT 动作：q 是反归一化后的绝对关节目标（弧度 / 归一化夹爪目标），
// 100 步 × 20ms = 2s；默认 hold_last_ns=0（末步不保持）。
struct ActActionChunk {
    std::uint64_t generation{0};
    std::uint64_t source_frame_id{0};
    std::uint64_t start_ns{0};  // 观测采集时刻，不是推理开始时刻
    std::uint64_t infer_start_ns{0};
    std::uint64_t ready_ns{0};
    std::uint64_t step_period_ns{kActStepPeriodNs};
    std::size_t steps{kActHorizon};
    std::uint64_t hold_last_ns{0};
    std::array<std::array<float, kActDof>, kActHorizon> q{};
};

inline std::uint64_t act_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// 帧号 -> 输出代次（严格递增；首块为 1）。
inline std::uint64_t act_generation_for_frame(std::uint64_t frame_id) noexcept {
    return frame_id + 1;
}

inline bool act_image_dims_valid(std::size_t width, std::size_t height) noexcept {
    return width == kActImageWidth && height == kActImageHeight;
}

// 图像预处理：RGB HWC uint8 -> float32 /255 -> NCHW -> (x - mean) / (std + eps)。
// out_nchw 必须至少 kActImageElems 个 float。返回 false 表示指针/尺寸非法。
inline bool act_normalize_image(const std::uint8_t* rgb, std::size_t width, std::size_t height,
                                float* out_nchw) noexcept {
    if (rgb == nullptr || out_nchw == nullptr || !act_image_dims_valid(width, height)) return false;
    constexpr std::size_t kPlane = kActImageWidth * kActImageHeight;
    for (std::size_t c = 0; c < kActImageChannels; ++c) {
        const float mean = kActImageMean[c];
        const float denom = kActImageStd[c] + kActNormalizeEps;
        float* dst = out_nchw + c * kPlane;
        const std::uint8_t* src = rgb + c;
        for (std::size_t i = 0; i < kPlane; ++i, src += kActImageChannels) {
            const float x = static_cast<float>(*src) / 255.0F;
            dst[i] = (x - mean) / denom;
        }
    }
    return true;
}

// 状态归一化：raw -> (raw - mean) / (std + eps)。输入必须全部有限。
inline bool act_normalize_state(const std::array<float, kActDof>& raw,
                                std::array<float, kActDof>& out) noexcept {
    for (std::size_t j = 0; j < kActDof; ++j) {
        if (!std::isfinite(raw[j])) return false;
        const float v = (raw[j] - kActStateMean[j]) / (kActStateStd[j] + kActNormalizeEps);
        if (!std::isfinite(v)) return false;
        out[j] = v;
    }
    return true;
}

// 动作反归一化：normalized * std + mean（无 eps、不 clip）；输入/输出都要求有限。
inline bool act_unnormalize_actions(
    const float* normalized,
    std::array<std::array<float, kActDof>, kActHorizon>& out) noexcept {
    if (normalized == nullptr) return false;
    for (std::size_t s = 0; s < kActHorizon; ++s) {
        for (std::size_t j = 0; j < kActDof; ++j) {
            const float v = normalized[s * kActDof + j];
            if (!std::isfinite(v)) return false;
            const float q = v * kActActionStd[j] + kActActionMean[j];
            if (!std::isfinite(q)) return false;
            out[s][j] = q;
        }
    }
    return true;
}

// 归一化动作块（100×14 行主序）-> 反归一化动作块。
inline bool act_unnormalize_actions(
    const std::array<float, kActDof * kActHorizon>& normalized,
    std::array<std::array<float, kActDof>, kActHorizon>& out) noexcept {
    return act_unnormalize_actions(normalized.data(), out);
}

// 整块有限性校验：q 的 100×14 全部必须有限（控制器对无效块 fail-closed 拒收）。
inline bool act_chunk_is_finite(const ActActionChunk& chunk) noexcept {
    for (std::size_t s = 0; s < kActHorizon; ++s) {
        for (std::size_t j = 0; j < kActDof; ++j) {
            if (!std::isfinite(chunk.q[s][j])) return false;
        }
    }
    return true;
}

// 观测合法性：图像指针/尺寸、状态有限、采集时刻有效。
inline bool act_obs_is_valid(const ActObs& obs) noexcept {
    if (obs.rgb == nullptr || !act_image_dims_valid(obs.width, obs.height)) return false;
    for (std::size_t j = 0; j < kActDof; ++j) {
        if (!std::isfinite(obs.state[j])) return false;
    }
    return true;
}

// ActActionChunk -> RtcController<14,100,8>::Chunk。字段非法返回 false（不写 out）。
inline bool act_chunk_to_rtc(const ActActionChunk& in, ActRtcController::Chunk& out) noexcept {
    if (in.step_period_ns == 0) return false;
    if (in.steps == 0 || in.steps > kActHorizon) return false;
    if (in.ready_ns < in.infer_start_ns) return false;
    if (!act_chunk_is_finite(in)) return false;
    out.generation = in.generation;
    out.source_frame_id = in.source_frame_id;
    out.start_ns = in.start_ns;
    out.step_period_ns = in.step_period_ns;
    out.infer_start_ns = in.infer_start_ns;
    out.ready_ns = in.ready_ns;
    out.hold_last_ns = in.hold_last_ns;
    out.steps = in.steps;
    out.q = in.q;
    return true;
}

}  // namespace det_rt
