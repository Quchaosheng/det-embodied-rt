// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace det_rt {

// 公开 ACT 模型 lerobot/act_aloha_sim_transfer_cube_human@27aff44 的归一化统计量。
// 来源：act-baseline/reference/act_test_vector.npz 与 det-embodied-rt/tests/fixtures/act/manifest.json。
// 图像统计量为 ImageNet MEAN_STD；状态/动作统计量来自 policy_preprocessor/postprocessor 的
// normalizer/unnormalizer 处理器（与数据集 stats.json 一致）。
//
// 公式（与 act-baseline/README.md §7 一致）：
//   图像：RGB HWC uint8 -> /255 -> NCHW -> (x - image_mean[c]) / (image_std[c] + eps)
//   状态：(x - state_mean[i]) / (state_std[i] + eps)
//   动作反归一化：normalized * action_std[i] + action_mean[i]（无 eps、不 clip）
// 其中 eps = 1e-8，仅用于归一化分母；反归一化不加 eps。
inline constexpr std::size_t kActDof = 14;
inline constexpr std::size_t kActHorizon = 100;
inline constexpr std::size_t kActImageHeight = 480;
inline constexpr std::size_t kActImageWidth = 640;
inline constexpr std::size_t kActImageChannels = 3;
inline constexpr std::size_t kActImageElems = kActImageChannels * kActImageHeight * kActImageWidth;
inline constexpr float kActNormalizeEps = 1e-8F;

// ACT 策略 50Hz：一个动作步覆盖 20ms；100 步 = 2.0s。
inline constexpr std::uint64_t kActStepPeriodNs = 20'000'000ULL;
inline constexpr std::uint64_t kActChunkSpanNs = kActStepPeriodNs * kActHorizon;

// 图像归一化（ImageNet）：按 NCHW 通道顺序排列。
inline constexpr std::array<float, kActImageChannels> kActImageMean = {0.485F, 0.456F, 0.406F};
inline constexpr std::array<float, kActImageChannels> kActImageStd = {0.229F, 0.224F, 0.225F};

// 状态归一化（14 维）：raw -> (raw - mean) / (std + eps)。
inline constexpr std::array<float, kActDof> kActStateMean = {
    -0.00740268873F, -0.631877482F,   1.03566456F,   -0.0502721965F, -0.461992145F,
    -0.0746750012F,  0.474676162F,    -0.036154449F, -0.332033932F,  0.903893352F,
    -0.220607847F,   -0.310115725F,   -0.23484455F,  0.684241354F};
inline constexpr std::array<float, kActDof> kActStateStd = {
    0.0121899303F, 0.29753074F,   0.167276144F, 0.0473368429F, 0.148599967F,
    0.0878828019F, 0.317515492F,  0.104989F,    0.279329091F,  0.180935934F,
    0.26604268F,   0.3046574F,    0.52985543F,  0.255045891F};

// 动作反归一化（14 维）：normalized -> normalized * std + mean。
inline constexpr std::array<float, kActDof> kActActionMean = {
    -0.00756444642F, -0.628184319F, 1.03128338F,  -0.0466431379F, -0.472113758F,
    -0.0745269805F,  0.37389791F,   -0.0371875353F, -0.326114386F, 0.899720073F,
    -0.2137108F,     -0.318403989F, -0.233609617F, 0.551947057F};
inline constexpr std::array<float, kActDof> kActActionStd = {
    0.0125278691F, 0.29573682F,  0.167015076F, 0.0458439142F, 0.148334742F,
    0.087628074F,  0.306651682F, 0.105998129F, 0.275719792F,  0.18058084F,
    0.263040274F,  0.307077706F, 0.530527711F, 0.383800805F};

}  // namespace det_rt
