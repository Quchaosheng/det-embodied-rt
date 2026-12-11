// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdint>

#include "det_rt/roofline.hpp"

namespace det_rt {

// 加速器（GPU / NPU）的画像：算力、片内带宽、与主机之间的搬运带宽、启动固定开销。
// transfer_gbs 是实际测出来的（pinned H2D+D2H 往返），不是 spec 值。
struct AccelProfile {
    MachineProfile compute{};
    double transfer_gbs{0.0};
    double launch_overhead_us{0.0};
};

enum class Place : std::uint8_t { Cpu, Accelerator };

inline const char* place_name(Place p) noexcept {
    return p == Place::Cpu ? "CPU" : "ACCEL";
}

struct PlacementDecision {
    Place place{Place::Cpu};
    double cpu_us{0.0};
    double accel_us{0.0};
    bool cpu_meets_deadline{false};
    bool accel_meets_deadline{false};
    // 决策理由，便于在日志/报告里解释"为什么不放到 GPU"
    const char* reason{"cpu-faster"};
};

// 估算放到加速器上的总耗时：启动开销 + 往返搬运 + 计算三者相加。
// 注意搬运是两趟（进 + 出），而且这里假设不能和计算重叠——保守估计。
inline double estimate_accel_us(const OpProfile& op, const AccelProfile& a) noexcept {
    if (a.transfer_gbs <= 0.0) return 1e30;
    const double copy_s = 2.0 * static_cast<double>(op.bytes) / (a.transfer_gbs * 1e9);
    const double compute_s = roofline_seconds(op, a.compute);
    return a.launch_overhead_us + (copy_s + compute_s) * 1e6;
}

inline double estimate_cpu_us(const OpProfile& op, const MachineProfile& cpu) noexcept {
    return roofline_seconds(op, cpu) * 1e6;
}

// 放置决策：在"能满足截止时间"的方案里挑快的；都满足不了就挑更接近的。
// 这就是 CPU–GPU 协同调度最核心的一句话：搬运成本经常吃掉加速比。
inline PlacementDecision decide(const OpProfile& op, const MachineProfile& cpu, const AccelProfile& accel,
                                double deadline_us) noexcept {
    PlacementDecision d;
    d.cpu_us = estimate_cpu_us(op, cpu);
    d.accel_us = estimate_accel_us(op, accel);
    d.cpu_meets_deadline = d.cpu_us <= deadline_us;
    d.accel_meets_deadline = d.accel_us <= deadline_us;

    if (d.cpu_meets_deadline && !d.accel_meets_deadline) {
        d.place = Place::Cpu;
        d.reason = "accel-misses-deadline";
        return d;
    }
    if (!d.cpu_meets_deadline && d.accel_meets_deadline) {
        d.place = Place::Accelerator;
        d.reason = "cpu-misses-deadline";
        return d;
    }
    d.place = d.accel_us < d.cpu_us ? Place::Accelerator : Place::Cpu;
    d.reason = d.place == Place::Accelerator ? "accel-faster" : "cpu-faster";
    return d;
}

}  // namespace det_rt
