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
//
// 可选共享内存传输（Linux）：--transport shm --shm-name /<name> [--shm-eventfd <fd>]
//   布局见 include/det_rt/act_bridge_shm.hpp；启动仍向 stdout 写 `READY <load_ms>` 握手，
//   之后每帧走双槽 SHM（Python 直接写 RGB 到 SHM，C++ 从 SHM 指针直接送预处理，无管道拷贝），
//   响应写回响应槽并在提供 --shm-eventfd 时写 eventfd 唤醒客户端；客户端置 stop 标志退出。
//   协议语义（RequestHeader/ResponseHeader/状态码）与 stdin/stdout 完全一致；保留 pipe 兼容。
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include "det_rt/act_bridge_shm.hpp"
#endif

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
                 "  det_rt_act_bridge --backend mock [--warmup N]   # 传输/协议自测与 IPC 基准（非模型推理）\n"
                 "  det_rt_act_bridge ... --transport shm --shm-name /<name> [--shm-eventfd <fd>]\n"
                 "  det_rt_act_bridge --help\n"
                 "\n"
                 "协议: 启动写一行 `READY <load_ms>`；之后每次请求为 88 字节头 + 921600 字节 RGB，\n"
                 "响应为 40 字节头 + 100x14 float32（或错误信息）。默认在 READY 前预热 1 次\n"
                 "（--warmup 0 关闭），预热失败按启动失败退出。\n"
                 "  --transport pipe|shm   数据通道（默认 pipe=stdin/stdout；shm=POSIX 共享内存双槽）\n"
                 "  --shm-name /<name>     shm 对象名（需以 / 开头，不能含其它 /）\n"
                 "  --shm-eventfd <fd>     shm 模式可选：继承来的 eventfd 描述符，每帧响应后写 1 唤醒客户端\n");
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
               int& threads, int& device, int& warmup, std::string& transport, std::string& shm_name,
               int& shm_eventfd, bool& help) {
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
        } else if (a == "--transport") {
            if (!need(a, transport)) return 2;
        } else if (a == "--shm-name") {
            if (!need(a, shm_name)) return 2;
        } else if (a == "--shm-eventfd") {
            std::string value;
            if (!need(a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 1048576) {
                std::fprintf(stderr, "error: --shm-eventfd must be in [0, 1048576], got '%s'\n", value.c_str());
                return 2;
            }
            shm_eventfd = static_cast<int>(v);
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
    if (backend != "ort" && backend != "trt" && backend != "mock") {
        std::fprintf(stderr, "error: --backend must be 'ort', 'trt' or 'mock', got '%s'\n", backend.c_str());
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
    if (transport != "pipe" && transport != "shm") {
        std::fprintf(stderr, "error: --transport must be 'pipe' or 'shm', got '%s'\n", transport.c_str());
        return 2;
    }
    if (transport == "shm") {
        if (shm_name.size() < 2 || shm_name[0] != '/' || shm_name.find('/', 1) != std::string::npos ||
            shm_name.size() > 250) {
            std::fprintf(stderr, "error: --shm-name must look like /<name> (leading '/', no other '/', <=250 chars)\n");
            return 2;
        }
    } else {
        if (!shm_name.empty()) {
            std::fprintf(stderr, "error: --shm-name requires --transport shm\n");
            return 2;
        }
        if (shm_eventfd >= 0) {
            std::fprintf(stderr, "error: --shm-eventfd requires --transport shm\n");
            return 2;
        }
    }
    return 0;
}

// 诊断后端：走完整 ActEngineBase 预处理/反归一化，但前向不做真实模型计算，
// 只把归一化 state 复制到每个动作步（可复现）。用于无 ONNX/TRT 环境下的
// 协议回归与 pipe vs shm 传输延迟基准，绝不用于机器人控制。
class MockActEngine final : public det_rt::ActEngineBase {
public:
    MockActEngine() {
        set_load_ms(0.0);
        mark_ready();
    }
    const char* backend() const noexcept override { return "mock"; }

protected:
    bool forward_normalized(const float* image_nchw, const float* state_norm, float* actions_norm,
                            std::string& err) override {
        (void)image_nchw;
        for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
            for (std::size_t d = 0; d < det_rt::kActDof; ++d) {
                actions_norm[s * det_rt::kActDof + d] = state_norm[d];
            }
        }
        err.clear();
        return true;
    }
};

struct InferOutcome {
    bool ok{false};
    double infer_ms{0.0};
    std::string error;
    ActActionChunk chunk{};
};

// 两个传输通道共用的一次推理：pipe 传 vector 缓冲指针，shm 直接传 SHM 槽位内的 RGB 指针。
InferOutcome run_inference(IActEngine& engine, const RequestHeader& req, const std::uint8_t* rgb) {
    InferOutcome out;
    ActObs obs{};
    obs.frame_id = req.frame_id;
    obs.capture_ns = req.capture_ns;
    obs.rgb = rgb;
    obs.width = det_rt::kActImageWidth;
    obs.height = det_rt::kActImageHeight;
    obs.state = req.state;
    const auto t0 = std::chrono::steady_clock::now();
    out.ok = engine.infer(obs, out.chunk);
    out.infer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!out.ok) {
        out.error = engine.stats().last_error.empty() ? "infer failed" : engine.stats().last_error;
    }
    return out;
}

void fill_response_header(ResponseHeader& resp, const RequestHeader& req, const InferOutcome& out,
                          std::size_t max_msg_bytes) {
    std::memcpy(resp.magic, kRespMagic, sizeof(resp.magic));
    resp.status = out.ok ? 0U : 1U;
    resp.frame_id = req.frame_id;
    resp.steps = out.ok ? static_cast<std::uint32_t>(det_rt::kActHorizon) : 0U;
    resp.dof = out.ok ? static_cast<std::uint32_t>(det_rt::kActDof) : 0U;
    resp.infer_ms = out.infer_ms;
    resp.msg_len = out.ok ? 0U : static_cast<std::uint32_t>(std::min(out.error.size(), max_msg_bytes));
}

int run_pipe(IActEngine& engine) {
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
        const InferOutcome out = run_inference(engine, req, rgb.data());
        ResponseHeader resp{};
        fill_response_header(resp, req, out, out.error.max_size());
        if (!out.ok) {
            if (!write_stdout(&resp, sizeof(resp)) || (resp.msg_len > 0 && !write_stdout(out.error.data(), resp.msg_len)) ||
                std::fflush(stdout) != 0) {
                std::fprintf(stderr, "act_runtime_bridge: failed to write error response to stdout\n");
                return 2;
            }
            continue;
        }
        if (!write_stdout(&resp, sizeof(resp))) {
            std::fprintf(stderr, "act_runtime_bridge: failed to write response header to stdout\n");
            return 2;
        }
        for (std::size_t s = 0; s < det_rt::kActHorizon; ++s) {
            if (!write_stdout(out.chunk.q[s].data(), sizeof(float) * det_rt::kActDof)) {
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

#if defined(__linux__)
namespace {
volatile std::sig_atomic_t g_shm_signal = 0;
void on_shm_signal(int) { g_shm_signal = 1; }

std::uint64_t shm_align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

// 共享内存数据通道：POSIX shm_open + mmap，双槽请求/响应环 + 单调序号（req_seq/resp_seq）。
// 服务端不拷贝 RGB：run_inference 直接把 SHM 请求槽位中的 RGB 指针交给 engine。
int run_shm(IActEngine& engine, const std::string& raw_name, int eventfd_fd) {
    using namespace det_rt::act_bridge_shm;
    const char* path = raw_name.c_str();
    int fd = ::shm_open(path, O_CREAT | O_EXCL | O_RDWR, 0660);
    if (fd < 0) {
        std::fprintf(stderr,
                     "act_runtime_bridge: shm_open(%s) failed: %s (stale object? remove /dev/shm/%s and retry)\n",
                     path, std::strerror(errno), raw_name.c_str() + 1);
        return 2;
    }
    const std::uint64_t req_stride = shm_align_up(sizeof(RequestHeader) + kRgbBytes, kShmAlign);
    const std::uint64_t resp_payload = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(det_rt::kActHorizon) * det_rt::kActDof * sizeof(float), kMaxErrorBytes);
    const std::uint64_t resp_stride = shm_align_up(sizeof(ResponseHeader) + resp_payload, kShmAlign);
    const std::uint64_t req_off = kControlBytes;
    const std::uint64_t resp_off = req_off + req_stride * kSlots;
    const std::uint64_t total = resp_off + resp_stride * kSlots;

    void* base = MAP_FAILED;
    auto cleanup = [&]() {
        if (base != MAP_FAILED) ::munmap(base, static_cast<std::size_t>(total));
        ::close(fd);
        ::shm_unlink(path);
    };
    if (::ftruncate(fd, static_cast<off_t>(total)) != 0) {
        std::fprintf(stderr, "act_runtime_bridge: ftruncate(shm, %llu) failed: %s\n",
                     static_cast<unsigned long long>(total), std::strerror(errno));
        cleanup();
        return 2;
    }
    base = ::mmap(nullptr, static_cast<std::size_t>(total), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "act_runtime_bridge: mmap(shm) failed: %s\n", std::strerror(errno));
        cleanup();
        return 2;
    }
    auto* base_bytes = static_cast<std::uint8_t*>(base);
    auto* ctrl = reinterpret_cast<ShmControl*>(base);
    ctrl->version = kVersion;
    ctrl->slots = kSlots;
    ctrl->server_pid = static_cast<std::uint32_t>(::getpid());
    ctrl->req_region_off = req_off;
    ctrl->resp_region_off = resp_off;
    ctrl->req_slot_stride = req_stride;
    ctrl->resp_slot_stride = resp_stride;
    ctrl->total_bytes = total;
    std::atomic_ref<std::uint32_t>(ctrl->req_seq).store(0, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(ctrl->resp_seq).store(0, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(ctrl->stop).store(0, std::memory_order_relaxed);
    std::atomic_ref<std::uint32_t>(ctrl->magic).store(kMagic, std::memory_order_release);

    std::signal(SIGINT, on_shm_signal);
    std::signal(SIGTERM, on_shm_signal);

    std::printf("READY %.3f\n", engine.stats().load_ms);
    std::fprintf(stderr, "act_runtime_bridge: shm ready name=%s bytes=%llu slots=%u eventfd=%d\n", path,
                 static_cast<unsigned long long>(total), kSlots, eventfd_fd);
    std::fflush(stdout);

    // 共享序号字的读取必须“确认后再判断”。实测（Linux 7.0.0-44-generic，tmpfs 上的
    // MAP_SHARED 页）跨进程写入瞬间，映射读可能瞬时返回 0/旧值：同一时刻对同一文件的
    // pread 读到的是新值，且紧接着重读映射也恢复正常，说明是映射页的瞬时脏读而不是写入
    // 端丢了数据。序号单调递增，因此任何低于已处理进度的读值都只能是脏读，重读确认即可。
    auto load_seq = [](std::uint32_t* word) -> std::uint32_t {
        return std::atomic_ref<std::uint32_t>(*word).load(std::memory_order_acquire);
    };
    auto load_seq_confirmed = [&load_seq](std::uint32_t* word, std::uint32_t floor) -> std::uint32_t {
        std::uint32_t v = load_seq(word);
        for (int retry = 0; retry < 64 && v < floor; ++retry) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            v = load_seq(word);
        }
        return v;
    };

    std::uint32_t served = 0;
    int rc = 0;
    for (;;) {
        if (g_shm_signal != 0) break;
        if (std::atomic_ref<std::uint32_t>(ctrl->stop).load(std::memory_order_acquire) != 0) break;
        const std::uint32_t latest = load_seq_confirmed(&ctrl->req_seq, served);
        if (latest < served) continue;  // 仍是瞬时脏读（序号不可能回退），本次跳过
        if (latest == served) {
            // 混合等待：先短自旋吃低延迟，再 sleep 让出 CPU（空闲不烧核）。
            bool seen = false;
            for (int spin = 0; spin < 2000 && !seen; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                seen = std::atomic_ref<std::uint32_t>(ctrl->req_seq).load(std::memory_order_acquire) != served;
            }
            if (!seen) std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        const std::uint32_t next = served + 1;
        if (latest - served > kSlots) {
            // 超出双槽窗口：先确认不是瞬时脏读，再判协议违规（真实违规会稳定复现）。
            const std::uint32_t confirmed = load_seq_confirmed(&ctrl->req_seq, served);
            if (confirmed - served <= kSlots) continue;
            std::fprintf(stderr, "act_runtime_bridge: shm protocol violation req_seq=%u served=%u slots=%u\n", confirmed,
                         served, kSlots);
            rc = 2;
            break;
        }
        const std::uint32_t slot = (next - 1) % kSlots;
        const std::uint8_t* req_slot = base_bytes + req_off + static_cast<std::size_t>(slot) * req_stride;
        RequestHeader req{};
        std::memcpy(&req, req_slot, sizeof(req));
        if (std::memcmp(req.magic, kReqMagic, sizeof(req.magic)) != 0 || req.version != kProtocolVersion) {
            std::fprintf(stderr, "act_runtime_bridge: bad shm request magic/version in seq %u\n", next);
            rc = 2;
            break;
        }
        const std::uint8_t* rgb = req_slot + sizeof(RequestHeader);  // 直接引用 SHM，无桥内拷贝
        const InferOutcome out = run_inference(engine, req, rgb);
        std::uint8_t* resp_slot = base_bytes + resp_off + static_cast<std::size_t>(slot) * resp_stride;
        ResponseHeader resp{};
        fill_response_header(resp, req, out, kMaxErrorBytes);
        std::memcpy(resp_slot, &resp, sizeof(resp));
        std::uint8_t* payload = resp_slot + sizeof(ResponseHeader);
        if (out.ok) {
            static_assert(sizeof(out.chunk.q) ==
                              static_cast<std::size_t>(det_rt::kActHorizon) * det_rt::kActDof * sizeof(float),
                          "动作块必须连续布局以便整块 memcpy 到响应槽");
            std::memcpy(payload, out.chunk.q.data(), sizeof(out.chunk.q));
        } else if (resp.msg_len > 0) {
            std::memcpy(payload, out.error.data(), resp.msg_len);
        }
        std::atomic_ref<std::uint32_t>(ctrl->resp_seq).store(next, std::memory_order_release);
        if (eventfd_fd >= 0) {
            const std::uint64_t one = 1;
            const ssize_t w = ::write(eventfd_fd, &one, sizeof(one));
            (void)w;  // 非阻塞 eventfd 计数饱和（EAGAIN）不影响序号协议
        }
        served = next;
    }
    cleanup();
    return rc;
}
}  // namespace
#endif

}  // namespace

int main(int argc, char** argv) {
    std::string backend;
    std::string model;
    std::string engine_path;
    std::string transport = "pipe";
    std::string shm_name;
    int shm_eventfd = -1;
    int threads = 0;
    int device = 0;
    int warmup = 1;  // 默认把首个前向的冷启动成本放在 READY 之前
    bool help = false;
    const int parse_rc = parse_args(argc, argv, backend, model, engine_path, threads, device, warmup, transport,
                                    shm_name, shm_eventfd, help);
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
    if (backend == "mock") {
        engine = std::make_unique<MockActEngine>();
    } else if (backend == "ort") {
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
    if (transport == "shm") {
#if defined(__linux__)
        return run_shm(*engine, shm_name, shm_eventfd);
#else
        std::fprintf(stderr, "error: --transport shm is only supported on Linux\n");
        return 2;
#endif
    }
    std::printf("READY %.3f\n", engine->stats().load_ms);
    std::fflush(stdout);
    return run_pipe(*engine);
}
