// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 流水线重叠分析：判断"把采集/推理/控制拆成流水线"到底能省多少。
//
// 关键区分（很多人混为一谈）：
//   **首帧延迟**（first output）= 所有阶段串一遍，重叠不减少它；
//   **稳态周期**（steady period）= 每个资源上每帧的总工作量取最大，重叠只改善这个。
// 对 1kHz 控制环，稳态周期决定能不能跟上节拍；首帧延迟决定第一次动作什么时候出来。
//
// 重叠的前提是"不同资源"：相机采集在 CPU、推理在 GPU、力矩下发在 CPU，
// 采集和推理能并行；但两个都在 CPU 的阶段只能串行。
enum class Resource : std::uint8_t { Cpu, Gpu, Bus };

inline const char* resource_name(Resource r) noexcept {
    switch (r) {
        case Resource::Cpu: return "CPU";
        case Resource::Gpu: return "GPU";
        case Resource::Bus: return "BUS";
    }
    return "?";
}

struct Stage {
    const char* name{"stage"};
    std::uint64_t latency_ns{0};
    Resource resource{Resource::Cpu};
};

struct PipelineResult {
    std::uint64_t serial_ns{0};    // 完全不重叠：一帧从头到尾串行
    std::uint64_t first_output_ns{0};  // 流水线填满所需时间（= serial_ns）
    std::uint64_t steady_period_ns{0};  // 流水线跑起来后每帧的节拍
    std::uint64_t per_resource_ns[3]{0, 0, 0};
    bool overlap_helps{false};
    bool valid{false};
};

inline PipelineResult analyze_pipeline(const std::vector<Stage>& stages) {
    PipelineResult r;
    if (stages.empty()) return r;

    for (const auto& s : stages) {
        r.serial_ns += s.latency_ns;
        r.per_resource_ns[static_cast<std::size_t>(s.resource)] += s.latency_ns;
    }
    r.first_output_ns = r.serial_ns;  // 首帧必须把所有阶段各跑一次

    // 稳态周期：每个资源每帧的工作量之和，取最大者——它是最慢的那条流水线
    std::uint64_t period = 0;
    for (auto v : r.per_resource_ns) period = std::max(period, v);
    r.steady_period_ns = period;

    r.overlap_helps = r.steady_period_ns < r.serial_ns;
    r.valid = true;
    return r;
}

// 给定稳态周期和期望节拍，算最多能撑多少 Hz；跟不上时返回 0。
inline double max_rate_hz(const PipelineResult& r, std::uint64_t period_ns) {
    if (!r.valid || period_ns == 0 || r.steady_period_ns == 0) return 0.0;
    const double hz = 1e9 / static_cast<double>(r.steady_period_ns);
    return r.steady_period_ns <= period_ns ? hz : 0.0;
}

}  // namespace det_rt
