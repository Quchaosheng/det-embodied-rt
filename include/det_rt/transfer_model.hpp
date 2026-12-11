// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 传输成本模型：t(bytes) = 固定开销 + 斜率 × bytes。
//
// 为什么需要它：放置决策（placement.hpp）里"搬到 GPU 要多久"如果靠猜，
// 整个决策就是猜的。这个模型用一组实测点做最小二乘，把固定开销（启动 + 握手）
// 和每字节成本分开——两者的优化手段完全不同：前者靠减少搬运次数（合批），
// 后者靠减少字节数（量化、零拷贝）。
//
// 单位：bytes 与 us。斜率换算成 GB/s 便于和 spec 对照。
struct TransferSample {
    std::uint64_t bytes{0};
    double us{0.0};
};

struct TransferModel {
    double fixed_us{0.0};     // 每次搬运的固定开销
    double per_byte_us{0.0};  // 每字节耗时
    double gbs{0.0};          // 由斜率反推的等效带宽
    double max_residual_us{0.0};
    std::size_t samples{0};
    bool valid{false};
};

inline TransferModel fit_transfer(const std::vector<TransferSample>& samples) {
    TransferModel m;
    if (samples.size() < 2) return m;

    double sx = 0.0;
    double sy = 0.0;
    for (const auto& s : samples) {
        sx += static_cast<double>(s.bytes);
        sy += s.us;
    }
    const double n = static_cast<double>(samples.size());
    const double mx = sx / n;
    const double my = sy / n;

    double sxx = 0.0;
    double sxy = 0.0;
    for (const auto& s : samples) {
        const double dx = static_cast<double>(s.bytes) - mx;
        const double dy = s.us - my;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if (!(sxx > 0.0)) return m;  // 所有点字节数相同，拟合不出斜率

    m.per_byte_us = sxy / sxx;
    m.fixed_us = my - m.per_byte_us * mx;
    if (!(m.per_byte_us > 0.0)) return m;  // 负斜率说明数据有问题

    double worst = 0.0;
    for (const auto& s : samples) {
        const double pred = m.fixed_us + m.per_byte_us * static_cast<double>(s.bytes);
        worst = std::max(worst, std::fabs(s.us - pred));
    }
    m.max_residual_us = worst;
    m.gbs = 1e-3 / m.per_byte_us;  // us/byte -> GB/s（1e6 B/s 换算后除以 1e9）
    m.samples = samples.size();
    m.valid = std::isfinite(m.fixed_us) && std::isfinite(m.per_byte_us);
    return m;
}

inline double predict_transfer_us(const TransferModel& m, std::uint64_t bytes) {
    if (!m.valid) return 0.0;
    return m.fixed_us + m.per_byte_us * static_cast<double>(bytes);
}

}  // namespace det_rt
