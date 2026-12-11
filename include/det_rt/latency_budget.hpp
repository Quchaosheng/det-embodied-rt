// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 尾延迟预算分配。
//
// 一个反直觉但很关键的事实：**端到端 P99 不等于各段 P99 之和**。
// 各段的尖峰通常不在同一帧发生，所以直接相加是极度保守的高估；反过来，
// 拿"各段均值之和"当端到端均值是对的，但均值对实时系统没意义。
// 正确做法只有一条：按帧把各段样本加起来，再对总和取分位。
//
// 本文件提供三件事：
//   end_to_end_quantile  —— 正确算法（按帧求和后取分位）
//   naive_sum_quantiles  —— 错误算法，留着是为了量化"到底高估多少"
//   allocate_budget      —— 给定端到端目标，按各段贡献比例切预算

// 每段一组样本，约定 stages[s][i] 是第 i 帧在第 s 段的耗时（ns）。
// 长度不一致时按最短的截断，不猜。
inline std::uint64_t end_to_end_quantile(const std::vector<std::vector<std::uint64_t>>& stages, double q) {
    if (stages.empty()) return 0;
    std::size_t frames = stages[0].size();
    for (const auto& s : stages) frames = std::min(frames, s.size());
    if (frames == 0) return 0;

    std::vector<std::uint64_t> totals(frames, 0);
    for (std::size_t i = 0; i < frames; ++i) {
        std::uint64_t t = 0;
        for (const auto& s : stages) t += s[i];
        totals[i] = t;
    }
    const double clamped = q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q);
    const std::size_t k = std::min(frames - 1, static_cast<std::size_t>(clamped * static_cast<double>(frames)));
    std::nth_element(totals.begin(), totals.begin() + static_cast<std::ptrdiff_t>(k), totals.end());
    return totals[k];
}

// 错误算法：各段 P99 直接相加。用来对比高估幅度。
inline std::uint64_t naive_sum_quantiles(const std::vector<std::vector<std::uint64_t>>& stages, double q) {
    std::uint64_t sum = 0;
    for (const auto& s : stages) {
        if (s.empty()) continue;
        std::vector<std::uint64_t> copy = s;
        const double clamped = q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q);
        const std::size_t k = std::min(copy.size() - 1, static_cast<std::size_t>(clamped * static_cast<double>(copy.size())));
        std::nth_element(copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(k), copy.end());
        sum += copy[k];
    }
    return sum;
}

// 按"各段对端到端 P99 的贡献"分配预算。
// 贡献用该段在端到端 P99 那一帧里的实际耗时占比来算——比按均值占比准，
// 因为均值会把慢帧摊平，而预算要保的正是慢帧。
struct BudgetAllocation {
    std::vector<std::uint64_t> per_stage_ns;
    std::uint64_t sum_ns{0};
    bool feasible{false};  // 目标是否 >= 当前实测端到端 P99 的下限（各段最小值之和）
};

inline BudgetAllocation allocate_budget(const std::vector<std::vector<std::uint64_t>>& stages, double q,
                                        std::uint64_t target_ns) {
    BudgetAllocation out;
    out.per_stage_ns.assign(stages.size(), 0);
    if (stages.empty()) return out;

    std::size_t frames = stages[0].size();
    for (const auto& s : stages) frames = std::min(frames, s.size());
    if (frames == 0) return out;

    // 找到端到端 P99 落在哪一帧，用那一帧的分解作为贡献权重
    std::vector<std::uint64_t> totals(frames, 0);
    for (std::size_t i = 0; i < frames; ++i) {
        std::uint64_t t = 0;
        for (const auto& s : stages) t += s[i];
        totals[i] = t;
    }
    const double clamped = q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q);
    const std::size_t k = std::min(frames - 1, static_cast<std::size_t>(clamped * static_cast<double>(frames)));
    std::vector<std::size_t> order(frames);
    for (std::size_t i = 0; i < frames; ++i) order[i] = i;
    std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                     [&](std::size_t a, std::size_t b) { return totals[a] < totals[b]; });
    const std::size_t hot_frame = order[k];
    const std::uint64_t hot_total = totals[hot_frame];

    // 下限：每段的最小值之和（再快也不可能低于这个）
    std::uint64_t floor_ns = 0;
    for (const auto& s : stages) floor_ns += *std::min_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(frames));
    out.feasible = target_ns >= floor_ns;
    const std::uint64_t budget = out.feasible ? target_ns : floor_ns;

    if (hot_total == 0) {  // 全零样本：均分
        for (auto& v : out.per_stage_ns) v = budget / stages.size();
        out.sum_ns = (budget / stages.size()) * stages.size();
        return out;
    }

    std::uint64_t acc = 0;
    for (std::size_t s = 0; s < stages.size(); ++s) {
        const std::uint64_t share = stages[s][hot_frame];
        const std::uint64_t part =
            static_cast<std::uint64_t>(static_cast<double>(budget) * static_cast<double>(share) /
                                       static_cast<double>(hot_total));
        out.per_stage_ns[s] = part;
        acc += part;
    }
    out.sum_ns = acc;
    return out;
}

}  // namespace det_rt
