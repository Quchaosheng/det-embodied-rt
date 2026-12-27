// SPDX-License-Identifier: MIT
// det_rt_act_bridge：把 det-embodied-rt 的 ACT C++ 运行时（ORT/TensorRT 后端）接到
// 外部仿真/评测循环的常驻进程桥。与 det_rt_act_runner 共用同一套 ActEngineBase：
//   raw RGB 480x640 HWC uint8 + raw state[14]
//     -> 归一化 -> 后端前向 -> 反归一化 -> 100x14 绝对动作块。
//
// 用法：
//   det_rt_act_bridge --backend ort --model <onnx> [--threads N] [--warmup N]
//   det_rt_act_bridge --backend trt --engine <engine> [--device N] [--warmup N]
//   默认在 READY 前做 1 次零输入预热（--warmup 0 可关闭，用于冷启动实验）。
//
// 协议（主机小端；stdin/stdout 二进制）：
//   启动后先写一行文本握手：`READY <load_ms>\n`；初始化失败写 `ERROR <msg>\n` 并以 2 退出。
//   之后循环：
//     请求  RequestHeader{magic="DETR", version=1, flags=0, frame_id, capture_ns, state[14]}
//           + RGB 字节（480*640*3，行主序 HWC）
//     响应  ResponseHeader{magic="ACTR", status, msg_len, frame_id, steps, dof, infer_ms}
//           status==0：后接 steps*dof 个小端 float32（反归一化动作，行主序）
//           status!=0：后接 msg_len 字节 UTF-8 错误信息
//   stdin EOF 时正常退出（0）。
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "det_rt/act_adapter.hpp"
#include "det_rt/act_engine.hpp"

static_assert(std::endian::native == std::endian::little,
              "act_runtime_bridge 的二进制协议要求小端主机");

namespace {

using det_rt::ActActionChunk;
using det_rt::ActObs;
using det_rt::IActEngine;

constexpr char kReqMagic[4] = {'D', 'E', 'T', 'R'};
constexpr char kRespMagic[4] = {'A', 'C', 'T', 'R'};
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::size_t kRgbBytes = det_rt::kActImageElems;

struct RequestHeader {
    char magic[4];
    std::uint32_t version;
    std::uint32_t flags;
    std::uint64_t frame_id;
    std::uint64_t capture_ns;
    std::array<float, det_rt::kActDof> state;
};
static_assert(sizeof(RequestHeader) == 88, "请求头布局必须与 runtime_worker.py 一致");

struct ResponseHeader {
    char magic[4];
    std::uint32_t status;   // 0 = ok, 1 = engine/observation error
    std::uint32_t msg_len;  // error message bytes following the header
    std::uint64_t frame_id;
    std::uint32_t steps;
    std::uint32_t dof;
    double infer_ms;
};
static_assert(sizeof(ResponseHeader) == 40, "响应头布局必须与 runtime_worker.py 一致");

// stdout 是协议通道：写失败（对端已退出/管道断开）必须立刻停止推理并退出，
// 不能把失败的 fwrite 当成已交付响应继续跑。
bool write_stdout(const void* data, std::size_t bytes) {
    return std::fwrite(data, 1, bytes, stdout) == bytes;
}

void usage(std::FILE* out) {
    std::fprintf(out,
                 "det_rt_act_bridge — 常驻 ACT C++ 推理进程（stdin/stdout 二进制协议）\n"
                 "\n"
                 "用法:\n"
                 "  det_rt_act_bridge --backend ort --model <onnx> [--threads N] [--warmup N]\n"
                 "  det_rt_act_bridge --backend trt --engine <engine> [--device N] [--warmup N]\n"
                 "  det_rt_act_bridge --help\n"
                 "\n"
                 "协议: 启动写一行 `READY <load_ms>`；之后每次请求为 88 字节头 + 921600 字节 RGB，\n"
                 "响应为 40 字节头 + 100x14 float32（或错误信息）。默认在 READY 前预热 1 次\n"
                 "（--warmup 0 关闭），预热失败按启动失败退出。详见源文件头注释。\n");
}

bool parse_int(const std::string& s, long long& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

int parse_args(int argc, char** argv, std::string& backend, std::string& model, std::string& engine,
               int& threads, int& device, int& warmup, bool& help) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const std::string& flag, std::string& out) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", flag.c_str());
                return false;
            }
            out = argv[++i];
            return true;
        };
        if (a == "--help" || a == "-h") {
            help = true;
            return 0;
        } else if (a == "--backend") {
            if (!need(a, backend)) return 2;
        } else if (a == "--model") {
            if (!need(a, model)) return 2;
        } else if (a == "--engine") {
            if (!need(a, engine)) return 2;
        } else if (a == "--threads" || a == "--device" || a == "--warmup") {
            std::string value;
            if (!need(a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 1024) {
                std::fprintf(stderr, "error: %s must be in [0, 1024], got '%s'\n", a.c_str(), value.c_str());
                return 2;
            }
            if (a == "--threads") {
                threads = static_cast<int>(v);
            } else if (a == "--device") {
                device = static_cast<int>(v);
            } else {
                warmup = static_cast<int>(v);
            }
        } else {
            std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
            return 2;
        }
    }
    if (backend != "ort" && backend != "trt") {
        std::fprintf(stderr, "error: --backend must be 'ort' or 'trt', got '%s'\n", backend.c_str());
        return 2;
    }
    if (backend == "ort" && model.empty()) {
        std::fprintf(stderr, "error: --model <onnx> is required for --backend ort\n");
        return 2;
    }
    if (backend == "trt" && engine.empty()) {
        std::fprintf(stderr, "error: --engine <engine> is required for --backend trt\n");
        return 2;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string backend;
    std::string model;
    std::string engine_path;
    int threads = 0;
    int device = 0;
    int warmup = 1;  // 默认把首个前向的冷启动成本放在 READY 之前
    bool help = false;
    const int parse_rc = parse_args(argc, argv, backend, model, engine_path, threads, device, warmup, help);
    if (parse_rc != 0) {
        usage(stderr);
        return parse_rc;
    }
    if (help) {
        usage(stdout);
        return 0;
    }

#if !defined(DET_RT_HAS_ONNXRUNTIME)
    if (backend == "ort") {
        std::fprintf(stderr, "error: this bridge was built without the ONNX Runtime backend\n");
        return 2;
    }
#endif
#if !defined(DET_RT_HAS_TENSORRT)
    if (backend == "trt") {
        std::fprintf(stderr, "error: this bridge was built without the TensorRT backend\n");
        return 2;
    }
#endif

    std::string err;
    std::unique_ptr<IActEngine> engine;
    if (backend == "ort") {
#if defined(DET_RT_HAS_ONNXRUNTIME)
        engine = det_rt::create_ort_act_engine(model, threads, err);
#endif
    } else {
#if defined(DET_RT_HAS_TENSORRT)
        engine = det_rt::create_trt_act_engine(engine_path, device, err);
#endif
    }
    if (!engine) {
        std::printf("ERROR failed to load %s backend artifact '%s': %s\n", backend.c_str(),
                    (backend == "ort" ? model : engine_path).c_str(), err.c_str());
        std::fflush(stdout);
        return 2;
    }

    // 预热一次完整 infer（含归一化/后端/反归一化），避免首个真实请求承担
    // ORT/TRT 首次前向初始化成本。仍走同一 ActEngineBase，不改变数值配置。
    if (warmup > 0) {
        std::vector<std::uint8_t> warmup_rgb(kRgbBytes, 0);
        ActObs warmup_obs{};
        warmup_obs.frame_id = 0;
        warmup_obs.capture_ns = 0;
        warmup_obs.rgb = warmup_rgb.data();
        warmup_obs.width = det_rt::kActImageWidth;
        warmup_obs.height = det_rt::kActImageHeight;
        warmup_obs.state.fill(0.0F);
        for (int i = 0; i < warmup; ++i) {
            ActActionChunk warmup_chunk{};
            if (!engine->infer(warmup_obs, warmup_chunk)) {
                std::fprintf(stderr, "act_runtime_bridge: warmup inference failed: %s\n",
                             engine->stats().last_error.c_str());
                return 2;
            }
        }
    }
    std::printf("READY %.3f\n", engine->stats().load_ms);
    std::fflush(stdout);

    std::vector<std::uint8_t> rgb(kRgbBytes);
    for (;;) {
        RequestHeader req{};
        const std::size_t got = std::fread(&req, 1, sizeof(req), stdin);
        if (got == 0) break;  // clean EOF
        if (got != sizeof(req)) {
            std::fprintf(stderr, "act_runtime_bridge: truncated request header (%zu/%zu bytes)\n", got, sizeof(req));
            return 2;
        }
        if (std::memcmp(req.magic, kReqMagic, sizeof(req.magic)) != 0 || req.version != kProtocolVersion) {
            std::fprintf(stderr, "act_runtime_bridge: bad request magic/version\n");
            return 2;
        }
        if (std::fread(rgb.data(), 1, rgb.size(), stdin) != rgb.size()) {
            std::fprintf(stderr, "act_runtime_bridge: truncated RGB payload\n");
            return 2;
        }

        ActObs obs{};
        obs.frame_id = req.frame_id;
        obs.capture_ns = req.capture_ns;
        obs.rgb = rgb.data();
        obs.width = det_rt::kActImageWidth;
        obs.height = det_rt::kActImageHeight;
        obs.state = req.state;

        ActActionChunk chunk{};
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = engine->infer(obs, chunk);
        const double infer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        ResponseHeader resp{};
        std::memcpy(resp.magic, kRespMagic, sizeof(resp.magic));
        resp.frame_id = req.frame_id;
        resp.infer_ms = infer_ms;
        if (!ok) {
            const std::string msg = engine->stats().last_error.empty() ? "infer failed" : engine->stats().last_error;
            resp.status = 1;
            resp.msg_len = static_cast<std::uint32_t>(msg.size());
            if (!write_stdout(&resp, sizeof(resp)) || !write_stdout(msg.data(), msg.size()) ||
                std::fflush(stdout) != 0) {
                std::fprintf(stderr, "act_runtime_bridge: failed to write error response to stdout\n");
                return 2;
            }
            continue;
        }
        resp.status = 0;
        resp.msg_len = 0;
        resp.steps = static_cast<std::uint32_t>(det_rt::kActHorizon);
        resp.dof = static_cast<std::uint32_t>(det_rt::kActDof);
        if (!write_stdout(&resp, sizeof(resp))) {
            std::fprintf(stderr, "act_runtime_bridge: failed to write response header to stdout\n");
            return 2;
        }
        for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
            if (!write_stdout(chunk.q[s].data(), sizeof(float) * det_rt::kActDof)) {
                std::fprintf(stderr, "act_runtime_bridge: failed to write response actions to stdout\n");
                return 2;
            }
        }
        if (std::fflush(stdout) != 0) {
            std::fprintf(stderr, "act_runtime_bridge: failed to flush response to stdout\n");
            return 2;
        }
    }
    return 0;
}
