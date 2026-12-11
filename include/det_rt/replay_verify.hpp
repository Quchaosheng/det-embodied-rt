// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "det_rt/sha256.hpp"

namespace det_rt {

// 确定性回放校验：把一帧的控制事件链压成 SHA-256 指纹，重放时逐帧比对。
//
// 三态判定（不是二态），因为"没证据"和"被证伪"是两件事：
//   Confirmed            —— 指纹完全一致
//   Refuted              —— 有帧指纹不一致（能指出第一处不一致的帧号）
//   InsufficientEvidence —— 帧数对不上 / 有空记录（重放不完整，不能下结论）
//
// 设计动机：性能优化常常"看起来快了"，但如果动作序列变了，那就是另一回事。
// 先把"行为是否等价"变成可判定的，再谈快慢。
enum class ReplayVerdict : std::uint8_t { Confirmed, Refuted, InsufficientEvidence };

inline const char* replay_verdict_name(ReplayVerdict v) noexcept {
    switch (v) {
        case ReplayVerdict::Confirmed: return "Confirmed";
        case ReplayVerdict::Refuted: return "Refuted";
        case ReplayVerdict::InsufficientEvidence: return "InsufficientEvidence";
    }
    return "Unknown";
}

struct ReplayCheck {
    ReplayVerdict verdict{ReplayVerdict::InsufficientEvidence};
    std::uint64_t first_mismatch_frame{0};
    bool has_mismatch{false};
    std::size_t compared_frames{0};
};

// 一条记录：帧号 + 该帧事件链的原始字节（由调用方序列化，本仓不规定格式）。
struct FrameRecord {
    std::uint64_t frame_id{0};
    std::string payload{};
};

// 把一条记录压成指纹：帧号也参与哈希，防止"帧错位但内容相同"被误判为一致。
inline std::string frame_fingerprint(const FrameRecord& rec) {
    Sha256 h;
    const std::uint8_t id_be[8] = {
        static_cast<std::uint8_t>(rec.frame_id >> 56), static_cast<std::uint8_t>(rec.frame_id >> 48),
        static_cast<std::uint8_t>(rec.frame_id >> 40), static_cast<std::uint8_t>(rec.frame_id >> 32),
        static_cast<std::uint8_t>(rec.frame_id >> 24), static_cast<std::uint8_t>(rec.frame_id >> 16),
        static_cast<std::uint8_t>(rec.frame_id >> 8),  static_cast<std::uint8_t>(rec.frame_id)};
    h.update(id_be, sizeof(id_be));
    h.update(rec.payload);
    return Sha256::hex(h.finish());
}

// 逐帧比对。帧数不等或出现空记录 -> 证据不足，不判对错。
inline ReplayCheck verify_replay(const std::vector<FrameRecord>& baseline,
                                 const std::vector<FrameRecord>& replay) {
    ReplayCheck out;
    if (baseline.empty() || baseline.size() != replay.size()) {
        return out;  // InsufficientEvidence
    }
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        if (baseline[i].payload.empty() || replay[i].payload.empty()) {
            return out;  // 空记录 = 采集残缺，不能下结论
        }
    }
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        ++out.compared_frames;
        if (frame_fingerprint(baseline[i]) != frame_fingerprint(replay[i])) {
            out.verdict = ReplayVerdict::Refuted;
            out.has_mismatch = true;
            out.first_mismatch_frame = baseline[i].frame_id;
            return out;
        }
    }
    out.verdict = ReplayVerdict::Confirmed;
    return out;
}

}  // namespace det_rt
