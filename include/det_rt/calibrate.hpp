// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// Roofline 自动标定：用一批实测点反推机器的带宽与算力上限，而不是靠人手填 spec。
//
// 诚实前提：拿实测反推只能得到**下界**——你没跑出更快的，不代表机器更快。
// 所以这里输出的 peak_* 一律是"实测达到过的最大值"，并显式标 lower_bound。
// 想要真峰值得上 spec 或厂商工具；本函数的作用是把"凭感觉填"换成"凭数据填"。
struct Measurement {
    std::uint64_t bytes{0};
    std::uint64_t flops{0};
    double seconds{0.0};
};

struct Calibration {
    double peak_gbs{0.0};       // 实测达到过的最大带宽
    double peak_gflops{0.0};    // 实测达到过的最大算力
    double balance{0.0};        // peak_gflops / peak_gbs
    std::size_t samples{0};
    std::size_t bandwidth_limited{0};  // 有多少点落在带宽侧
    bool lower_bound{true};            // 恒为 true：这是下界，不是真峰值
    bool valid{false};
};

inline Calibration calibrate(const std::vector<Measurement>& points) {
    Calibration c;
    if (points.empty()) return c;
    for (const auto& p : points) {
        if (p.seconds <= 0.0 || (p.bytes == 0 && p.flops == 0)) continue;
        ++c.samples;
        if (p.bytes > 0) c.peak_gbs = std::max(c.peak_gbs, static_cast<double>(p.bytes) / p.seconds / 1e9);
        if (p.flops > 0) c.peak_gflops = std::max(c.peak_gflops, static_cast<double>(p.flops) / p.seconds / 1e9);
    }
    if (c.samples == 0) return c;

    // 平衡点：用标定出的两个上限算；任一为零时无法判定
    if (c.peak_gbs > 0.0 && c.peak_gflops > 0.0) {
        c.balance = c.peak_gflops / c.peak_gbs;
        for (const auto& p : points) {
            if (p.seconds <= 0.0 || p.bytes == 0) continue;
            const double intensity = static_cast<double>(p.flops) / static_cast<double>(p.bytes);
            if (intensity < c.balance) ++c.bandwidth_limited;
        }
    }
    c.valid = c.peak_gbs > 0.0 || c.peak_gflops > 0.0;
    return c;
}

}  // namespace det_rt
