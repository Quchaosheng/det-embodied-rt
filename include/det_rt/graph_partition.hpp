// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace det_rt {

// 计算图按后端分区。设计参照两处成熟实现：
//   ONNX Runtime 的 GraphPartitioner：按 Execution Provider 的能力切子图，切点只在能力边界上；
//   llama.cpp 的 ggml_backend_sched::split_graph：连续同后端节点合并成一段，段间才付拷贝。
//
// 本仓的差别：分区代价用"实测单算子耗时 + 传输带宽 + 启动开销"显式建模，
// 而不是靠静态能力表——因为同一个算子在不同机器上该放哪边是不同的。
//
// 复杂度：DP 是 O(n·4)，重建路径 O(n)。显存预算另做一次贪心修剪（见 trim_to_budget）。

enum class Backend : std::uint8_t { Cpu, Accel };

inline const char* backend_name(Backend b) noexcept { return b == Backend::Cpu ? "CPU" : "ACCEL"; }

struct OpNode {
    std::uint32_t id{0};
    bool accel_supported{true};  // 该后端有没有这个算子的实现
    double cpu_us{0.0};          // 实测/标定的单算子耗时
    double accel_us{0.0};
    std::uint64_t accel_bytes{0};  // 放到加速器上占的显存
};

struct PartitionConfig {
    std::uint64_t accel_mem_budget{0};  // 0 = 不限
    double transfer_gbs{0.0};           // 段间搬运带宽
    double launch_overhead_us{0.0};     // 每开一段加速器要付的固定开销
};

struct Segment {
    Backend backend{Backend::Cpu};
    std::size_t begin{0};  // 闭区间 [begin, end]
    std::size_t end{0};
    double time_us{0.0};
    std::size_t ops() const noexcept { return end - begin + 1; }
};

struct PartitionPlan {
    std::vector<Segment> segments;
    double total_us{std::numeric_limits<double>::infinity()};
    std::size_t accel_ops{0};
    std::size_t cpu_ops{0};
    std::size_t transfers{0};       // 段间搬运次数
    std::uint64_t accel_bytes{0};   // 分到加速器的算子总显存
    bool budget_ok{false};
    bool valid{false};
};

namespace detail {

inline double transfer_us(std::uint64_t bytes, double gbs) noexcept {
    if (bytes == 0) return 0.0;
    if (gbs <= 0.0) return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / (gbs * 1e9) * 1e6;
}

// 给定"哪些算子被强制放 CPU"，跑一次 DP 求最小总耗时。
// 状态：第 i 个算子放在哪个后端；转移代价含段间搬运与加速器段启动开销。
inline PartitionPlan solve(const std::vector<OpNode>& ops, const std::vector<std::uint64_t>& edge_bytes,
                           const PartitionConfig& cfg, const std::vector<bool>& forced_cpu) {
    PartitionPlan plan;
    const std::size_t n = ops.size();
    if (n == 0) {
        plan.valid = true;
        plan.total_us = 0.0;
        plan.budget_ok = true;
        return plan;
    }
    if (edge_bytes.size() + 1 != n) return plan;  // 边数必须是 n-1

    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<std::array<double, 2>> dp(n, {kInf, kInf});
    std::vector<std::array<int, 2>> from(n, {-1, -1});

    const auto cost_of = [&](std::size_t i, Backend b) -> double {
        if (b == Backend::Cpu) return ops[i].cpu_us;
        return ops[i].accel_us;
    };
    const auto allowed = [&](std::size_t i, Backend b) -> bool {
        if (b == Backend::Cpu) return true;
        return ops[i].accel_supported && !forced_cpu[i];
    };

    for (int b = 0; b < 2; ++b) {
        const Backend cur = static_cast<Backend>(b);
        if (!allowed(0, cur)) continue;
        dp[0][b] = cost_of(0, cur) + (cur == Backend::Accel ? cfg.launch_overhead_us : 0.0);
    }

    for (std::size_t i = 1; i < n; ++i) {
        for (int b = 0; b < 2; ++b) {
            const Backend cur = static_cast<Backend>(b);
            if (!allowed(i, cur)) continue;
            for (int pb = 0; pb < 2; ++pb) {
                const Backend prev = static_cast<Backend>(pb);
                if (dp[i - 1][pb] == kInf) continue;
                double add = cost_of(i, cur);
                if (cur != prev) {
                    add += transfer_us(edge_bytes[i - 1], cfg.transfer_gbs);
                    if (cur == Backend::Accel) add += cfg.launch_overhead_us;  // 新开一段加速器
                }
                const double cand = dp[i - 1][pb] + add;
                if (cand < dp[i][b]) {
                    dp[i][b] = cand;
                    from[i][b] = pb;
                }
            }
        }
    }

    int best = -1;
    for (int b = 0; b < 2; ++b) {
        if (dp[n - 1][b] == kInf) continue;
        if (best < 0 || dp[n - 1][b] < dp[n - 1][best]) best = b;
    }
    if (best < 0) return plan;  // 没有任何可行分区

    std::vector<Backend> assign(n, Backend::Cpu);
    for (std::size_t i = n; i-- > 0;) {
        assign[i] = static_cast<Backend>(best);
        best = from[i][best];
        if (i > 0 && best < 0) return plan;  // 路径断了
    }

    // 合并连续同后端的算子成段
    std::size_t start = 0;
    for (std::size_t i = 1; i <= n; ++i) {
        if (i == n || assign[i] != assign[start]) {
            Segment seg;
            seg.backend = assign[start];
            seg.begin = start;
            seg.end = i - 1;
            double t = 0.0;
            for (std::size_t k = start; k < i; ++k) t += cost_of(k, assign[start]);
            if (assign[start] == Backend::Accel) t += cfg.launch_overhead_us;
            seg.time_us = t;
            plan.segments.push_back(seg);
            start = i;
        }
    }

    plan.transfers = plan.segments.size() > 0 ? plan.segments.size() - 1 : 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (assign[i] == Backend::Accel) {
            ++plan.accel_ops;
            plan.accel_bytes += ops[i].accel_bytes;
        } else {
            ++plan.cpu_ops;
        }
    }
    double total = 0.0;
    for (const auto& s : plan.segments) total += s.time_us;
    for (std::size_t i = 1; i < n; ++i) {
        if (assign[i] != assign[i - 1]) total += transfer_us(edge_bytes[i - 1], cfg.transfer_gbs);
    }
    plan.total_us = total;
    plan.valid = true;
    plan.budget_ok = cfg.accel_mem_budget == 0 || plan.accel_bytes <= cfg.accel_mem_budget;
    return plan;
}

}  // namespace detail

// 分区主入口。显存超预算时，按"单位显存换来的时间收益"从低到高把算子踢回 CPU 再重解。
// ponytail: 联合优化其实是背包问题（NP-hard）；这里用贪心修剪，实测足够且可解释。
inline PartitionPlan partition(const std::vector<OpNode>& ops, const std::vector<std::uint64_t>& edge_bytes,
                               const PartitionConfig& cfg) {
    std::vector<bool> forced_cpu(ops.size(), false);
    PartitionPlan plan = detail::solve(ops, edge_bytes, cfg, forced_cpu);
    if (!plan.valid) return plan;
    if (cfg.accel_mem_budget == 0) return plan;

    for (int round = 0; round < static_cast<int>(ops.size()) && !plan.budget_ok; ++round) {
        // 找收益/字节最低的加速器算子
        int victim = -1;
        double worst_density = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (forced_cpu[i] || !ops[i].accel_supported || ops[i].accel_bytes == 0) continue;
            const bool on_accel = std::any_of(plan.segments.begin(), plan.segments.end(), [&](const Segment& s) {
                return s.backend == Backend::Accel && i >= s.begin && i <= s.end;
            });
            if (!on_accel) continue;
            const double benefit = ops[i].cpu_us - ops[i].accel_us;
            const double density = benefit / static_cast<double>(ops[i].accel_bytes);
            if (density < worst_density) {
                worst_density = density;
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0) break;
        forced_cpu[static_cast<std::size_t>(victim)] = true;
        plan = detail::solve(ops, edge_bytes, cfg, forced_cpu);
        if (!plan.valid) return plan;
    }
    return plan;
}

}  // namespace det_rt
