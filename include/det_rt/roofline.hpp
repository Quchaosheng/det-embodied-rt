// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace det_rt {

// 一台机器（CPU 侧或加速器侧）的峰值画像。带宽单位 GB/s，算力单位 GFLOP/s。
// 这些数由第三方填（spec 或实测 STREAM / cuBLAS），本仓只做定界，不猜。
struct MachineProfile {
    double peak_gbs{0.0};
    double peak_gflops{0.0};

    // 机器平衡点：算力/带宽。算术强度高于它就是算力受限，低于就是带宽受限。
    double balance_flops_per_byte() const noexcept {
        return peak_gbs > 0.0 ? peak_gflops / peak_gbs : 0.0;
    }
};

// 一次计算（一个算子 / 一段流水线）的实测量。
struct OpProfile {
    std::uint64_t bytes{0};
    std::uint64_t flops{0};
    double seconds{0.0};
};

struct RooflineVerdict {
    double achieved_gbs{0.0};
    double achieved_gflops{0.0};
    double intensity{0.0};         // FLOP/Byte
    double balance{0.0};           // 机器平衡点
    double bandwidth_util{0.0};    // 0..1，实测带宽 / 峰值带宽
    bool bandwidth_bound{false};
    bool valid{false};
};

// 核心判断：这段计算是"搬数"卡住还是"算"卡住？
// 真正的用途不是给个数字，而是决定优化方向：带宽受限该去减字节数（融合、量化、零拷贝），
// 算力受限才轮到算子优化。
inline RooflineVerdict analyze(const OpProfile& op, const MachineProfile& machine) noexcept {
    RooflineVerdict v;
    if (op.seconds <= 0.0 || op.bytes == 0 || machine.peak_gbs <= 0.0 || machine.peak_gflops <= 0.0) {
        return v;
    }
    v.achieved_gbs = static_cast<double>(op.bytes) / op.seconds / 1e9;
    v.achieved_gflops = static_cast<double>(op.flops) / op.seconds / 1e9;
    v.intensity = static_cast<double>(op.flops) / static_cast<double>(op.bytes);
    v.balance = machine.balance_flops_per_byte();
    v.bandwidth_util = v.achieved_gbs / machine.peak_gbs;
    v.bandwidth_bound = v.intensity < v.balance;
    v.valid = std::isfinite(v.achieved_gbs) && std::isfinite(v.intensity);
    return v;
}

// 按 Roofline 反而算出的"这段本该多快"（取受限于哪一侧）。
inline double roofline_seconds(const OpProfile& op, const MachineProfile& machine) noexcept {
    if (machine.peak_gbs <= 0.0 || machine.peak_gflops <= 0.0) return 0.0;
    const double by_bw = static_cast<double>(op.bytes) / (machine.peak_gbs * 1e9);
    const double by_flops = static_cast<double>(op.flops) / (machine.peak_gflops * 1e9);
    return std::max(by_bw, by_flops);
}

// 距离机器上限还有多少可优化空间（0 = 已经贴满，1 = 完全没利用上）。
inline double headroom(const OpProfile& op, const MachineProfile& machine) noexcept {
    const double floor_s = roofline_seconds(op, machine);
    if (floor_s <= 0.0 || op.seconds <= 0.0) return 0.0;
    return std::clamp(1.0 - floor_s / op.seconds, 0.0, 1.0);
}

}  // namespace det_rt
