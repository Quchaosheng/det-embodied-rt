// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace det_rt {

// 动作块量化编解码：把 float 动作压成 int16/int8 传输。
//
// 为什么需要：传输成本模型（transfer_model.hpp）里"每字节成本"那部分，
// 唯一的优化手段就是少传字节。动作块是 50×14 的 float 矩阵，从 4 字节压到 2 字节
// 就是直接省一半带宽，且误差有明确上界（对称量化下 ≤ scale/2）。
//
// 对称量化：scale = max|v| / qmax，量化后没有 zero point，
// 好处是 0 映射到 0（关节零位不产生偏置），坏处是取值范围不对称时浪费一点精度。
struct QuantParams {
    float scale{0.0F};
    std::int32_t qmax{32767};
};

// 从一批值里选 scale。全零输入返回 scale=0（表示"不用量化"）。
inline QuantParams choose_quant_params(std::span<const float> values, std::int32_t qmax = 32767) {
    QuantParams p;
    p.qmax = qmax;
    float peak = 0.0F;
    for (float v : values) {
        if (std::isfinite(v)) peak = std::max(peak, std::fabs(v));
    }
    p.scale = peak > 0.0F ? peak / static_cast<float>(qmax) : 0.0F;
    return p;
}

// 编码：非有限值直接判失败（返回 false），不静默写 0——那会让下游以为"指令是零"。
inline bool quantize(std::span<const float> src, std::span<std::int16_t> dst, const QuantParams& p) {
    if (src.size() != dst.size()) return false;
    if (p.scale <= 0.0F) {  // 全零：全部写 0
        for (auto& d : dst) d = 0;
        return true;
    }
    const float inv = 1.0F / p.scale;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (!std::isfinite(src[i])) return false;
        const float q = std::nearbyint(src[i] * inv);
        const auto clamped = std::clamp(q, -static_cast<float>(p.qmax), static_cast<float>(p.qmax));
        dst[i] = static_cast<std::int16_t>(clamped);
    }
    return true;
}

inline void dequantize(std::span<const std::int16_t> src, std::span<float> dst, const QuantParams& p) {
    const std::size_t n = std::min(src.size(), dst.size());
    for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]) * p.scale;
}

// 理论误差上界：对称量化的最大绝对误差是 scale/2。
inline double quant_error_bound(const QuantParams& p) { return static_cast<double>(p.scale) * 0.5; }

// 实测往返误差（编码再解码后与原值的最大绝对差）。
inline double measure_roundtrip_error(std::span<const float> values, std::int32_t qmax = 32767) {
    if (values.empty()) return 0.0;
    const QuantParams p = choose_quant_params(values, qmax);
    std::vector<std::int16_t> q(values.size());
    std::vector<float> back(values.size());
    if (!quantize(values, q, p)) return std::numeric_limits<double>::infinity();
    dequantize(q, back, p);
    double worst = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(values[i]) - static_cast<double>(back[i])));
    }
    return worst;
}

}  // namespace det_rt
