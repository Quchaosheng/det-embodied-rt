// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 推理引擎产物缓存（engine cache）的复用判定。
//
// 对应 TensorRT 的真实行为：序列化后的 engine 与 **TensorRT 版本、GPU 架构、张量形状、
// 精度模式** 强绑定，任何一项变了都不能复用，必须重新构建。反序列化一个版本不匹配的
// engine 会直接失败（而不是"跑得慢一点"），所以判定必须在加载之前做。
//
// 这里把判定做成显式枚举而不是 bool，是为了让日志能说清"为什么重建"。
enum class CacheDecision : std::uint8_t {
    Hit,                 // 完全匹配，直接用
    MissModel,           // 换了模型
    MissShape,           // 形状变了（动态 batch 关掉后最常见）
    MissRuntimeVersion,  // TensorRT 大版本变了
    MissPrecision,       // FP16 / INT8 换了
    MissArch,            // GPU 架构变了（x86 -> Orin 必须重建）
    MissCorrupt,         // 文件缺失或哈希不符
};

inline const char* cache_decision_name(CacheDecision d) noexcept {
    switch (d) {
        case CacheDecision::Hit: return "Hit";
        case CacheDecision::MissModel: return "MissModel";
        case CacheDecision::MissShape: return "MissShape";
        case CacheDecision::MissRuntimeVersion: return "MissRuntimeVersion";
        case CacheDecision::MissPrecision: return "MissPrecision";
        case CacheDecision::MissArch: return "MissArch";
        case CacheDecision::MissCorrupt: return "MissCorrupt";
    }
    return "Unknown";
}

// 一个 engine 产物的身份。任何字段变化都意味着"不是同一个东西"。
struct EngineKey {
    std::uint64_t model_hash{0};    // 权重/图指纹
    std::uint64_t shape_hash{0};    // 所有输入形状压成的指纹
    std::uint32_t trt_major{0};     // TensorRT 主版本
    std::uint32_t arch{0};          // 目标架构（如 0=x86_64, 1=aarch64）
    std::uint8_t precision{0};      // 0=fp32, 1=fp16, 2=int8
};

// 逐字段比对，返回第一个不匹配的项——顺序即优先级（模型变了就不必再比形状）。
inline CacheDecision compare_keys(const EngineKey& cached, const EngineKey& wanted) {
    if (cached.model_hash != wanted.model_hash) return CacheDecision::MissModel;
    if (cached.arch != wanted.arch) return CacheDecision::MissArch;
    if (cached.trt_major != wanted.trt_major) return CacheDecision::MissRuntimeVersion;
    if (cached.shape_hash != wanted.shape_hash) return CacheDecision::MissShape;
    if (cached.precision != wanted.precision) return CacheDecision::MissPrecision;
    return CacheDecision::Hit;
}

// 带容量上限的缓存：满了按 LRU 淘汰。命中会刷新时间戳。
class EngineCache {
public:
    explicit EngineCache(std::size_t capacity) : capacity_(capacity) {}

    CacheDecision lookup(const EngineKey& key) noexcept {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].key.model_hash != key.model_hash) continue;
            const CacheDecision d = compare_keys(entries_[i].key, key);
            if (d == CacheDecision::Hit) entries_[i].stamp = ++clock_;
            return d;
        }
        return CacheDecision::MissModel;
    }

    // 写入或覆盖同 model 的旧条目；容量满时淘汰最久未用。
    void insert(const EngineKey& key) {
        for (auto& e : entries_) {
            if (e.key.model_hash == key.model_hash) {
                e.key = key;
                e.stamp = ++clock_;
                return;
            }
        }
        if (entries_.size() < capacity_) {
            entries_.push_back({key, ++clock_});
            return;
        }
        if (entries_.empty()) return;  // capacity == 0：什么都不存
        std::size_t victim = 0;
        for (std::size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].stamp < entries_[victim].stamp) victim = i;
        }
        entries_[victim] = {key, ++clock_};
        ++evictions_;
    }

    std::size_t size() const noexcept { return entries_.size(); }
    std::uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Entry {
        EngineKey key{};
        std::uint64_t stamp{0};
    };

    std::size_t capacity_{0};
    std::vector<Entry> entries_{};
    std::uint64_t clock_{0};
    std::uint64_t evictions_{0};
};

}  // namespace det_rt
