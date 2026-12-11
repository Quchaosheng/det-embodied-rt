// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// A/B 显著性检验：用来回答"这次优化到底有没有效"，而不是比两个均值就下结论。
//
// 做法：百分位 bootstrap。对两组样本各自有放回重采样 B 次，算每次的差值，
// 取差值的 2.5% / 97.5% 分位当置信区间；区间跨 0 就判"没有证据说明有差异"。
// 不假设正态分布——延迟数据天然长尾，t 检验在这里是错的。
//
// 随机源用确定性的 xorshift，同样的输入永远得到同样的区间，便于复现和写进 CI。
struct ABResult {
    double delta{0.0};        // 组 B 均值 - 组 A 均值
    double ci_low{0.0};
    double ci_high{0.0};
    bool significant{false};  // 置信区间不跨 0
    std::size_t resamples{0};
    bool valid{false};
};

namespace detail {

inline std::uint64_t xorshift(std::uint64_t& s) noexcept {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

inline double mean_of(const std::vector<std::uint64_t>& v) noexcept {
    if (v.empty()) return 0.0;
    double sum = 0.0;
    for (auto x : v) sum += static_cast<double>(x);
    return sum / static_cast<double>(v.size());
}

}  // namespace detail

inline ABResult ab_test(const std::vector<std::uint64_t>& group_a, const std::vector<std::uint64_t>& group_b,
                        std::size_t resamples = 2000, double confidence = 0.95, std::uint64_t seed = 0x9E3779B97F4A7C15ULL) {
    ABResult r;
    if (group_a.size() < 2 || group_b.size() < 2 || resamples == 0 || confidence <= 0.0 || confidence >= 1.0) {
        return r;
    }
    r.delta = detail::mean_of(group_b) - detail::mean_of(group_a);

    std::vector<double> deltas;
    deltas.reserve(resamples);
    std::uint64_t state = seed;
    for (std::size_t b = 0; b < resamples; ++b) {
        double ma = 0.0;
        double mb = 0.0;
        for (std::size_t i = 0; i < group_a.size(); ++i) {
            ma += static_cast<double>(group_a[detail::xorshift(state) % group_a.size()]);
        }
        for (std::size_t i = 0; i < group_b.size(); ++i) {
            mb += static_cast<double>(group_b[detail::xorshift(state) % group_b.size()]);
        }
        ma /= static_cast<double>(group_a.size());
        mb /= static_cast<double>(group_b.size());
        deltas.push_back(mb - ma);
    }
    std::sort(deltas.begin(), deltas.end());

    const double tail = (1.0 - confidence) / 2.0;
    const std::size_t lo = static_cast<std::size_t>(tail * static_cast<double>(deltas.size()));
    const std::size_t hi = std::min(deltas.size() - 1,
                                    static_cast<std::size_t>((1.0 - tail) * static_cast<double>(deltas.size())));
    r.ci_low = deltas[lo];
    r.ci_high = deltas[hi];
    r.significant = (r.ci_low > 0.0) || (r.ci_high < 0.0);
    r.resamples = resamples;
    r.valid = std::isfinite(r.ci_low) && std::isfinite(r.ci_high);
    return r;
}

// 相对变化（%），便于写进报告："慢了 12.3%"。
inline double relative_change_pct(double delta, double baseline) noexcept {
    if (baseline == 0.0) return 0.0;
    return delta / baseline * 100.0;
}

}  // namespace det_rt
