// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "det_rt/act_adapter.hpp"

namespace det_rt {

// ACT 推理后端边界：输入一帧原始观测（ActObs），输出一块反归一化动作（ActActionChunk）。
// 预处理（图像/状态归一化）与后处理（动作反归一化、时间戳、默认时间契约字段）在
// ActEngineBase 里做一次，具体后端只负责"归一化输入 -> 归一化输出"的模型前向：
//   - ORT：ONNX Runtime C++ CPU provider（src/act_ort_engine.cpp，DET_RT_HAS_ONNXRUNTIME）
//   - TRT：TensorRT 10 反序列化 .engine + enqueueV3（src/act_trt_engine.cpp，DET_RT_HAS_TENSORRT）
// 后端不拥有控制环；chunk 经 act_chunk_to_rtc() 交给 RtcController<14,100,8>。
struct ActEngineStats {
    double load_ms{0.0};          // 模型/引擎加载耗时（构造期）
    double first_forward_ms{0.0}; // 首次前向耗时（含 ORT/TRT 一次性初始化）
    double last_forward_ms{0.0};  // 最近一次前向耗时
    std::uint64_t forwards{0};    // 成功前向次数
    std::uint64_t forward_ns_total{0};
    std::uint64_t infer_calls{0};    // infer() 调用次数（含失败）
    std::uint64_t infer_failures{0}; // 失败次数（非法观测 / 后端错误 / 非有限输出）
    std::uint64_t infer_ns_total{0}; // 成功 infer() 总耗时（预处理+前向+后处理）
    std::string last_error{};
};

class IActEngine {
public:
    virtual ~IActEngine() = default;
    virtual const char* backend() const noexcept = 0;
    virtual bool healthy() const noexcept = 0;
    virtual const ActEngineStats& stats() const noexcept = 0;
    // 观测 -> 动作块。失败返回 false 并写 stderr + stats().last_error；成功时 out 完整有效。
    virtual bool infer(const ActObs& obs, ActActionChunk& out) noexcept = 0;
};

// 公共基类：预处理/后处理/计时/错误处理/默认时间契约字段（20ms、100 步、hold_last=0、start=capture）。
class ActEngineBase : public IActEngine {
public:
    ActEngineBase() : image_nchw_(kActImageElems, 0.0F), actions_norm_(kActDof * kActHorizon, 0.0F) {}

    bool infer(const ActObs& obs, ActActionChunk& out) noexcept override;
    const ActEngineStats& stats() const noexcept override { return stats_; }
    bool healthy() const noexcept override { return healthy_; }

protected:
    // 归一化输入 -> 归一化输出。image_nchw: [3,480,640] NCHW float32 已归一化；
    // state_norm: [14] 已归一化；actions_norm: [100,14] 行主序归一化输出。
    virtual bool forward_normalized(const float* image_nchw, const float* state_norm,
                                    float* actions_norm, std::string& err) = 0;

    void mark_ready() noexcept { healthy_ = true; }
    void set_load_ms(double ms) noexcept { stats_.load_ms = ms; }

    ActEngineStats stats_{};
    bool healthy_{false};

private:
    std::vector<float> image_nchw_;   // 预分配，避免每次 infer 重新分配
    std::vector<float> actions_norm_; // 预分配
};

inline bool ActEngineBase::infer(const ActObs& obs, ActActionChunk& out) noexcept {
    const std::uint64_t call_start = act_now_ns();
    ++stats_.infer_calls;
    if (!healthy_) {
        ++stats_.infer_failures;
        stats_.last_error = "engine not healthy";
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }
    if (!act_obs_is_valid(obs)) {
        ++stats_.infer_failures;
        stats_.last_error = "invalid observation (rgb pointer/size or non-finite state)";
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }
    if (!act_normalize_image(obs.rgb, obs.width, obs.height, image_nchw_.data())) {
        ++stats_.infer_failures;
        stats_.last_error = "image normalization failed (shape or pointer)";
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }
    std::array<float, kActDof> state_norm{};
    if (!act_normalize_state(obs.state, state_norm)) {
        ++stats_.infer_failures;
        stats_.last_error = "state normalization failed (non-finite state)";
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }

    const std::uint64_t forward_start = act_now_ns();
    std::string err;
    const bool ok = forward_normalized(image_nchw_.data(), state_norm.data(), actions_norm_.data(), err);
    const std::uint64_t forward_end = act_now_ns();
    if (!ok) {
        ++stats_.infer_failures;
        stats_.last_error = err.empty() ? std::string("backend forward failed") : err;
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }

    const std::uint64_t forward_ns = forward_end - forward_start;
    const double forward_ms = static_cast<double>(forward_ns) / 1.0e6;
    ++stats_.forwards;
    if (stats_.forwards == 1) stats_.first_forward_ms = forward_ms;
    stats_.last_forward_ms = forward_ms;
    stats_.forward_ns_total += forward_ns;

    // 先在局部块里完成反归一化，成功后再写 out，失败不产生半成品。
    ActActionChunk chunk{};
    if (!act_unnormalize_actions(actions_norm_.data(), chunk.q)) {
        ++stats_.infer_failures;
        stats_.last_error = "non-finite normalized action from backend";
        std::fprintf(stderr, "act_engine[%s]: infer failed: %s\n", backend(), stats_.last_error.c_str());
        return false;
    }
    chunk.generation = act_generation_for_frame(obs.frame_id);
    chunk.source_frame_id = obs.frame_id;
    chunk.start_ns = obs.capture_ns;  // 观测采集时刻，不是推理开始时刻
    chunk.infer_start_ns = forward_start;
    chunk.step_period_ns = kActStepPeriodNs;
    chunk.steps = kActHorizon;
    chunk.hold_last_ns = 0;
    const std::uint64_t ready = act_now_ns();
    chunk.ready_ns = ready;
    stats_.infer_ns_total += ready - call_start;
    out = chunk;
    return true;
}

#if defined(DET_RT_HAS_ONNXRUNTIME)
// 加载 ONNX 模型并创建 CPU provider 的 ORT 后端。失败返回 nullptr 并写 err。
std::unique_ptr<IActEngine> create_ort_act_engine(const std::string& model_path,
                                                  int intra_op_threads, std::string& err);
#endif

#if defined(DET_RT_HAS_TENSORRT)
// 反序列化 TensorRT .engine（板端用 trtexec 生成）并创建执行上下文。失败返回 nullptr 并写 err。
std::unique_ptr<IActEngine> create_trt_act_engine(const std::string& engine_path, int device_id,
                                                  std::string& err);
#endif

}  // namespace det_rt
