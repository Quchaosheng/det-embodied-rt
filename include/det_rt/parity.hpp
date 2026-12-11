// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace det_rt {

// 数值等价门禁（parity gate）。
//
// 场景：把推理从 PyTorch 换成 TensorRT、或者打开 CUDA Graph、或者量化之后，
// "跑得对不对"必须能判定，而不是肉眼看两条曲线像不像。
// 三个指标一起看，缺一个都会漏：
//   max_abs  —— 单点最大绝对误差（抓尖峰）
//   max_rel  —— 相对误差（抓小值上的失真，绝对值小但相对偏差大）
//   cosine   —— 方向一致性（抓整体轨迹漂移，即使每点误差都不大）
//
// 三态而不是二态：输入里出现 NaN/Inf 或长度不一致时判 InsufficientEvidence，
// 不能因为"没算出差"就当成 Pass。
enum class ParityVerdict : std::uint8_t { Pass, Fail, InsufficientEvidence };

inline const char* parity_verdict_name(ParityVerdict v) noexcept {
    switch (v) {
        case ParityVerdict::Pass: return "Pass";
        case ParityVerdict::Fail: return "Fail";
        case ParityVerdict::InsufficientEvidence: return "InsufficientEvidence";
    }
    return "Unknown";
}

struct ParityThresholds {
    double max_abs{1e-3};     // 绝对误差上限
    double max_rel{0.02};     // 相对误差上限（2%）
    double min_cosine{0.999}; // 方向一致性下限
};

struct ParityReport {
    double max_abs_diff{0.0};
    double max_rel_diff{0.0};
    double cosine{0.0};
    std::size_t compared{0};
    ParityVerdict verdict{ParityVerdict::InsufficientEvidence};
    const char* reason{"no-data"};
};

inline ParityReport compare_actions(std::span<const float> reference, std::span<const float> candidate,
                                    const ParityThresholds& th = {}) {
    ParityReport r;
    if (reference.empty() || reference.size() != candidate.size()) return r;

    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double a = static_cast<double>(reference[i]);
        const double b = static_cast<double>(candidate[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) return r;  // 有 NaN 就没有可比性

        const double abs_diff = std::fabs(a - b);
        r.max_abs_diff = std::max(r.max_abs_diff, abs_diff);
        // 相对误差只在参考值不接近零时才有意义，否则会被放大成假报警
        if (std::fabs(a) > 1e-6) r.max_rel_diff = std::max(r.max_rel_diff, abs_diff / std::fabs(a));

        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    r.compared = reference.size();

    const double denom = std::sqrt(na) * std::sqrt(nb);
    r.cosine = denom > 0.0 ? dot / denom : 0.0;

    if (r.max_abs_diff <= th.max_abs && r.max_rel_diff <= th.max_rel && r.cosine >= th.min_cosine) {
        r.verdict = ParityVerdict::Pass;
        r.reason = "within-thresholds";
    } else if (r.max_abs_diff > th.max_abs) {
        r.verdict = ParityVerdict::Fail;
        r.reason = "max-abs-exceeded";
    } else if (r.max_rel_diff > th.max_rel) {
        r.verdict = ParityVerdict::Fail;
        r.reason = "max-rel-exceeded";
    } else {
        r.verdict = ParityVerdict::Fail;
        r.reason = "cosine-too-low";
    }
    return r;
}

}  // namespace det_rt
