// SPDX-License-Identifier: MIT
// ACT Model Adapter 单测（零第三方依赖，不加载 ONNX）：
// 图像/状态归一化公式与 eps、动作反归一化（无 eps、不 clip）、有限性校验、
// ActActionChunk -> RtcController<14,100,8>::Chunk 映射，以及 100×20ms/1kHz/hold=0
// 时间契约在 ACT horizon 上的最小回归（含 57ms/50×1ms 迟到拒收）。
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "det_rt/act_adapter.hpp"
#include "det_rt/act_aloha_stats.hpp"
#include "det_rt/rtc_controller.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("[FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                    \
        }                                                                    \
    } while (false)

#define CHECK_NEAR(a, b, tol) \
    CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= static_cast<double>(tol))

using det_rt::ActActionChunk;
using det_rt::ActObs;
using det_rt::ActRtcController;

constexpr std::uint64_t kMs = 1'000'000ULL;

// 参考值来自 act-baseline/reference/act_test_vector.json（dataset_ep0_f0）。
constexpr std::array<float, 14> kRawState = {
    0.0F, -0.9599999785423279F, 1.159999966621399F, 0.0F, -0.30000001192092896F, 0.0F, 0.0F,
    0.0F, -0.9599999785423279F, 1.159999966621399F, 0.0F, -0.30000001192092896F, 0.0F, 0.0F};
constexpr std::array<float, 14> kNormState = {
    0.6072784662246704F, -1.1028188467025757F, 0.7432942390441895F, 1.0620096921920776F,
    1.090122103691101F, 0.8497111201286316F, -1.4949700832366943F, 0.34436413645744324F,
    -2.2481226921081543F, 1.4154545068740845F, 0.8292197585105896F, 0.03320356830954552F,
    0.44322383403778076F, -2.682816505432129F};
constexpr std::array<float, 14> kFirstStepNorm = {
    -0.766860842704773F, -1.0116124153137207F, 0.8595726490020752F, 0.9709486365318298F,
    0.9945752620697021F, 0.9742418527603149F, -0.6402088403701782F, 0.4536498785018921F,
    -2.4048314094543457F, 1.5806978940963745F, 0.8095589876174927F, 0.023862840607762337F,
    0.45187538862228394F, -0.9785485863685608F};
constexpr std::array<float, 14> kFirstStepUnnorm = {
    -0.017171578481793404F, -0.9273553490638733F, 1.1748449802398682F, -0.002131052315235138F,
    -0.3245837092399597F, 0.010843954980373383F, 0.17757679522037506F, 0.01089850440621376F,
    -0.9891740083694458F, 1.1851638555526733F, -0.0007641762495040894F, -0.31107625365257263F,
    0.006122797727584839F, 0.17637932300567627F};

void test_constants() {
    CHECK(det_rt::kActDof == 14);
    CHECK(det_rt::kActHorizon == 100);
    CHECK(det_rt::kActStepPeriodNs == 20ULL * kMs);
    CHECK(det_rt::kActChunkSpanNs == 2000ULL * kMs);
    CHECK(det_rt::kActImageElems == 480ULL * 640ULL * 3ULL);
    CHECK(det_rt::kActNormalizeEps == 1e-8F);
    CHECK(det_rt::act_image_dims_valid(640, 480));
    CHECK(!det_rt::act_image_dims_valid(480, 640));
    ActActionChunk c{};
    CHECK(c.step_period_ns == det_rt::kActStepPeriodNs);
    CHECK(c.steps == det_rt::kActHorizon);
    CHECK(c.hold_last_ns == 0);
    CHECK(det_rt::act_generation_for_frame(0) == 1);
    CHECK(det_rt::act_generation_for_frame(41) == 42);
}

void test_image_normalize() {
    // 全图用同一个 RGB 像素，逐通道核对 NCHW 布局与 ImageNet 归一化（分母 std + 1e-8）。
    const std::array<std::uint8_t, 3> px = {255, 0, 128};
    std::vector<std::uint8_t> rgb(det_rt::kActImageElems);
    for (std::size_t i = 0; i < det_rt::kActImageElems; i += 3) {
        rgb[i + 0] = px[0];
        rgb[i + 1] = px[1];
        rgb[i + 2] = px[2];
    }
    std::vector<float> out(det_rt::kActImageElems, 0.0F);
    CHECK(det_rt::act_normalize_image(rgb.data(), 640, 480, out.data()));
    const float want[3] = {
        (static_cast<float>(px[0]) / 255.0F - 0.485F) / (0.229F + 1e-8F),
        (static_cast<float>(px[1]) / 255.0F - 0.456F) / (0.224F + 1e-8F),
        (static_cast<float>(px[2]) / 255.0F - 0.406F) / (0.225F + 1e-8F),
    };
    const std::size_t plane = 640ULL * 480ULL;
    for (std::size_t c = 0; c < 3; ++c) {
        CHECK_NEAR(out[c * plane], want[c], 1e-6);
        CHECK_NEAR(out[c * plane + plane - 1], want[c], 1e-6);
        // NCHW：通道 c 的平面不应混入其它通道的值
        CHECK(out[c * plane] == out[c * plane + 12345]);
    }
    // 不同像素位置的值不同（确认按 HWC 源步长 3 读取）
    rgb[0] = 0;
    rgb[1] = 255;
    rgb[2] = 0;
    CHECK(det_rt::act_normalize_image(rgb.data(), 640, 480, out.data()));
    CHECK_NEAR(out[0], (0.0F - 0.485F) / (0.229F + 1e-8F), 1e-6);
    CHECK_NEAR(out[plane], (1.0F - 0.456F) / (0.224F + 1e-8F), 1e-6);
    CHECK(!det_rt::act_normalize_image(nullptr, 640, 480, out.data()));
    CHECK(!det_rt::act_normalize_image(rgb.data(), 640, 480, nullptr));
    CHECK(!det_rt::act_normalize_image(rgb.data(), 480, 640, out.data()));
}

void test_state_normalize() {
    std::array<float, 14> got{};
    CHECK(det_rt::act_normalize_state(kRawState, got));
    for (std::size_t j = 0; j < 14; ++j) CHECK_NEAR(got[j], kNormState[j], 1e-6);
    // 公式核对：eps 只加在分母
    for (std::size_t j = 0; j < 14; ++j) {
        const float want =
            (kRawState[j] - det_rt::kActStateMean[j]) / (det_rt::kActStateStd[j] + 1e-8F);
        CHECK(got[j] == want);
    }
    std::array<float, 14> bad = kRawState;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!det_rt::act_normalize_state(bad, got));
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK(!det_rt::act_normalize_state(bad, got));
}

void test_action_unnormalize() {
    std::array<float, 14> norm{};
    for (std::size_t j = 0; j < 14; ++j) norm[j] = kFirstStepNorm[j];
    std::array<std::array<float, 14>, det_rt::kActHorizon> q{};
    std::array<float, 14 * det_rt::kActHorizon> flat{};
    for (std::size_t j = 0; j < 14; ++j) flat[j] = norm[j];
    CHECK(det_rt::act_unnormalize_actions(flat.data(), q));
    for (std::size_t j = 0; j < 14; ++j) CHECK_NEAR(q[0][j], kFirstStepUnnorm[j], 1e-6);
    // 反归一化无 eps、不 clip：构造超大归一化值，输出应线性放大且不被夹到 [0,1]
    std::array<float, 14 * det_rt::kActHorizon> big{};
    big[0] = 100.0F;
    std::array<std::array<float, 14>, det_rt::kActHorizon> qbig{};
    CHECK(det_rt::act_unnormalize_actions(big.data(), qbig));
    CHECK_NEAR(qbig[0][0], 100.0F * det_rt::kActActionStd[0] + det_rt::kActActionMean[0], 1e-6);
    CHECK(qbig[0][0] == 100.0F * det_rt::kActActionStd[0] + det_rt::kActActionMean[0]);
    CHECK(qbig[0][0] > 1.0F || qbig[0][0] < -1.0F || det_rt::kActActionStd[0] == 0.0F);
    // NaN 输入必须拒绝
    big[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!det_rt::act_unnormalize_actions(big.data(), qbig));
    CHECK(!det_rt::act_unnormalize_actions(static_cast<const float*>(nullptr), qbig));
}

void test_chunk_and_obs_helpers() {
    ActActionChunk c{};
    c.generation = 7;
    c.source_frame_id = 6;
    c.start_ns = 1000 * kMs;
    c.infer_start_ns = 1000 * kMs;
    c.ready_ns = 1080 * kMs;
    for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) {
            c.q[s][j] = static_cast<float>(s) + 0.01F * static_cast<float>(j);
        }
    }
    CHECK(det_rt::act_chunk_is_finite(c));
    ActRtcController::Chunk rc{};
    CHECK(det_rt::act_chunk_to_rtc(c, rc));
    CHECK(rc.generation == 7 && rc.source_frame_id == 6);
    CHECK(rc.start_ns == 1000 * kMs && rc.ready_ns == 1080 * kMs);
    CHECK(rc.step_period_ns == det_rt::kActStepPeriodNs);
    CHECK(rc.steps == det_rt::kActHorizon && rc.hold_last_ns == 0);
    CHECK(rc.q[99][13] == c.q[99][13]);

    ActActionChunk nan = c;
    nan.q[50][3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!det_rt::act_chunk_is_finite(nan));
    CHECK(!det_rt::act_chunk_to_rtc(nan, rc));

    ActActionChunk bad = c;
    bad.steps = 0;
    CHECK(!det_rt::act_chunk_to_rtc(bad, rc));
    bad = c;
    bad.steps = det_rt::kActHorizon + 1;
    CHECK(!det_rt::act_chunk_to_rtc(bad, rc));
    bad = c;
    bad.step_period_ns = 0;
    CHECK(!det_rt::act_chunk_to_rtc(bad, rc));
    bad = c;
    bad.ready_ns = bad.infer_start_ns - 1;
    CHECK(!det_rt::act_chunk_to_rtc(bad, rc));

    std::vector<std::uint8_t> rgb(det_rt::kActImageElems, 0);
    ActObs obs{};
    obs.rgb = rgb.data();
    obs.width = 640;
    obs.height = 480;
    obs.state = kRawState;
    CHECK(det_rt::act_obs_is_valid(obs));
    obs.rgb = nullptr;
    CHECK(!det_rt::act_obs_is_valid(obs));
    obs.rgb = rgb.data();
    obs.width = 480;
    CHECK(!det_rt::act_obs_is_valid(obs));
    obs.width = 640;
    obs.state[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!det_rt::act_obs_is_valid(obs));
}

void test_adapter_timeline_contract() {
    // ACT：100 步 × 20ms、1kHz 伺服、1ms 步长? 不，策略步长 20ms、伺服 1ms、hold_last=0。
    ActActionChunk c{};
    c.generation = 1;
    c.source_frame_id = 0;
    c.start_ns = 0;
    c.infer_start_ns = 0;
    c.ready_ns = 80 * kMs;  // 80ms 推理 + 交接
    for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) c.q[s][j] = static_cast<float>(s);
    }
    ActRtcController::Chunk rc{};
    CHECK(det_rt::act_chunk_to_rtc(c, rc));
    ActRtcController rtc;
    std::array<float, 14> out{};
    rtc.publish(rc);

    // 80ms 就绪：已过 4 个策略步，应从第 4 步开始，不重放 0..3 步。
    CHECK(rtc.tick(80 * kMs, kMs, 0, out));
    CHECK(rtc.stats().last_step == 4);
    CHECK_NEAR(out[0], 4.0, 1e-6);  // 首拍 alpha=0，从 cursor=4 起命令
    CHECK(rtc.tick(100 * kMs, kMs, 0, out));
    CHECK(rtc.stats().last_step == 5);
    // 1999ms 落在末步 99 的有效区间 [1980,2000)；2000ms 起块过期且 hold_last=0，必须 fail-closed。
    CHECK(rtc.tick(1999 * kMs, kMs, 0, out));
    CHECK(rtc.stats().last_step == 99);
    CHECK(!rtc.tick(2000 * kMs, kMs, 0, out));
    CHECK(!rtc.tick(2001 * kMs, kMs, 0, out));
    CHECK(rtc.stats().ticks_expired == 2);
    CHECK(rtc.stats().first_age_ns == 80 * kMs);

    // 50 步 × 1ms、ready=57ms：ready 时已过期（end=50ms）→ 必须按迟到拒收，不得钳到末步。
    ActActionChunk late{};
    late.generation = 2;
    late.source_frame_id = 1;
    late.start_ns = 0;
    late.infer_start_ns = 0;
    late.ready_ns = 57 * kMs;
    late.step_period_ns = 1 * kMs;
    late.steps = 50;
    for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) late.q[s][j] = static_cast<float>(s);
    }
    ActRtcController rtc2;
    ActRtcController::Chunk rcl{};
    CHECK(det_rt::act_chunk_to_rtc(late, rcl));
    rtc2.publish(rcl);
    CHECK(!rtc2.tick(57 * kMs, kMs, 0, out));
    CHECK(rtc2.stats().chunks_rejected_late == 1);
    CHECK(rtc2.stats().actual_returns == 0);
}

}  // namespace

int main() {
    test_constants();
    test_image_normalize();
    test_state_normalize();
    test_action_unnormalize();
    test_chunk_and_obs_helpers();
    test_adapter_timeline_contract();
    if (g_failures != 0) {
        std::printf("\n%d CHECK(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("ACT adapter: ALL PASS\n");
    return 0;
}
