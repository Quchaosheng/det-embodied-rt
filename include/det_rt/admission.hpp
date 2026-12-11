// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 准入控制：在"已经来不及"之前就降级，而不是等超时再 fail-closed。
//
// 动机：1kHz 控制环上，一次推理超期的代价不是"慢一点"，而是动作块断层。
// 与其等超时后刹停，不如在发起推理前用历史分布判断"这次大概率赶不上"，
// 直接切到轻量模式（少步去噪 / 降分辨率）或拒绝。
//
// 预测口径：用历史样本的 P99 乘安全系数，再按队列深度放大（排队是串行的）。
// 故意保守——宁可多降级一次，也不要炸一次。
enum class AdmissionAction : std::uint8_t { RunFull, RunReduced, Reject };

inline const char* admission_action_name(AdmissionAction a) noexcept {
    switch (a) {
        case AdmissionAction::RunFull: return "RunFull";
        case AdmissionAction::RunReduced: return "RunReduced";
        case AdmissionAction::Reject: return "Reject";
    }
    return "Unknown";
}

struct ModeSamples {
    std::vector<std::uint64_t> full_ns;     // 满配模式的实测耗时
    std::vector<std::uint64_t> reduced_ns;  // 降级模式的实测耗时
};

struct AdmissionInput {
    std::uint64_t remaining_ns{0};  // 距离本次动作块必须就绪还剩多久
    std::size_t queue_depth{1};     // 前面还有几个请求要跑（含自己）
    double safety{1.25};            // 安全系数
    double quantile{0.99};          // 用哪个分位做预测
};

struct AdmissionDecision {
    AdmissionAction action{AdmissionAction::Reject};
    std::uint64_t predicted_full_ns{0};
    std::uint64_t predicted_reduced_ns{0};
    const char* reason{"no-samples"};
};

namespace detail {

inline std::uint64_t quantile_of(const std::vector<std::uint64_t>& v, double q) {
    if (v.empty()) return 0;
    std::vector<std::uint64_t> copy = v;
    const double clamped = q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q);
    const std::size_t k = std::min(copy.size() - 1, static_cast<std::size_t>(clamped * static_cast<double>(copy.size())));
    std::nth_element(copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(k), copy.end());
    return copy[k];
}

// 排队是串行的：深度 n 时最坏情况要把前面 n 个都等完。
inline std::uint64_t inflate(std::uint64_t base, std::size_t depth, double safety) {
    const double d = static_cast<double>(depth == 0 ? 1 : depth);
    return static_cast<std::uint64_t>(static_cast<double>(base) * d * safety);
}

}  // namespace detail

inline AdmissionDecision admit(const ModeSamples& samples, const AdmissionInput& in) {
    AdmissionDecision d;
    if (samples.full_ns.empty() || samples.reduced_ns.empty() || in.remaining_ns == 0 || in.safety <= 0.0) {
        return d;  // Reject + no-samples
    }
    d.predicted_full_ns =
        detail::inflate(detail::quantile_of(samples.full_ns, in.quantile), in.queue_depth, in.safety);
    d.predicted_reduced_ns =
        detail::inflate(detail::quantile_of(samples.reduced_ns, in.quantile), in.queue_depth, in.safety);

    if (in.remaining_ns >= d.predicted_full_ns) {
        d.action = AdmissionAction::RunFull;
        d.reason = "fits-full";
    } else if (in.remaining_ns >= d.predicted_reduced_ns) {
        d.action = AdmissionAction::RunReduced;
        d.reason = "fits-reduced";
    } else {
        d.action = AdmissionAction::Reject;
        d.reason = "no-mode-fits";
    }
    return d;
}

}  // namespace det_rt
