// SPDX-License-Identifier: MIT
// det_rt_act_runner：公开 ACT（AlohaTransferCube）C++ 运行时的预检 / parity / benchmark /
// timeline / live 工具。板端脚本（oss/board）按固定 CLI 调用本程序。
//
// 固定 CLI：
//   det_rt_act_runner --backend ort|trt (--model <onnx> | --engine <engine>) --fixtures <dir>
//                     [--case NAME|all] [--tolerance 1e-3]
//                     [--parity] [--benchmark [--iterations N] [--warmup W]]
//                     [--timeline [--latency-ms X] [--chunks K]]
//                     [--live [--seconds S]]
//                     [--json <path>] [--threads N] [--device N]
//
// 数据流（parity）：fixtures/<case>.rgb + .state.f32 -> act_normalize_image/state ->
//   ORT/TensorRT 前向（actions[1,100,14] 归一化）-> act_unnormalize_actions（x*std+mean）
//   -> 与 .expected.f32（已反归一化）比较。timeline/live 额外把块映射到
//   RtcController<14,100,8>（20ms 步长、100 步=2s、1ms 伺服、hold_last=0）。
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

#include "det_rt/act_adapter.hpp"
#include "det_rt/act_aloha_stats.hpp"
#include "det_rt/act_engine.hpp"
#include "det_rt/jerk_limiter.hpp"
#include "det_rt/malloc_guard.hpp"
#include "det_rt/rtc_controller.hpp"

static_assert(std::endian::native == std::endian::little,
              "fixtures 的 .f32 为 little-endian float32，本运行器要求 little-endian 主机");

namespace {

using det_rt::ActActionChunk;
using det_rt::ActObs;
using det_rt::ActRtcController;
using det_rt::IActEngine;

constexpr double kDefaultTolerance = 1e-3;
constexpr double kDefaultCosineMin = 0.9999;
constexpr std::uint64_t kServoNs = 1'000'000ULL;  // 1kHz 伺服
constexpr double kChunkSpanMs = static_cast<double>(det_rt::kActChunkSpanNs) / 1.0e6;  // 2000ms

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct Options {
    std::string backend;   // ort | trt
    std::string model;     // --model（ort）
    std::string engine;    // --engine（trt）
    std::string fixtures;  // --fixtures
    std::string case_name{"all"};
    bool tolerance_set{false};
    double tolerance{kDefaultTolerance};
    bool parity{false};
    bool benchmark{false};
    bool timeline{false};
    bool live{false};
    int iterations{20};
    int warmup{3};
    bool latency_set{false};
    double latency_ms{0.0};
    int chunks{4};
    double seconds{5.0};
    std::string json_path;
    int threads{0};
    int device{0};
    int ctrl_cpu{-1};      // --ctrl-cpu：live 控制线程绑核（Linux）
    int infer_cpu{-1};     // --infer-cpu：live 推理线程绑核（Linux）
    bool mlock{false};     // --mlock：尽力 mlockall(MCL_CURRENT)，失败降级告警
    bool jerk_limiter{false};           // --jerk-limiter：timeline/live 逐关节 JerkLimiter
    std::string export_trace;           // --export-trace：live 的 CLOCK_MONOTONIC NDJSON 打点
};

void print_usage(std::FILE* out) {
    std::fprintf(
        out,
        "det_rt_act_runner — ACT (AlohaTransferCube) C++ 运行时预检 / parity / benchmark / timeline / live\n"
        "\n"
        "用法:\n"
        "  det_rt_act_runner --backend ort|trt (--model <onnx> | --engine <engine>) --fixtures <dir>\n"
        "                    [--case NAME|all] [--tolerance 1e-3]\n"
        "                    [--parity] [--benchmark [--iterations N] [--warmup W]]\n"
        "                    [--timeline [--latency-ms X] [--chunks K]]\n"
        "                    [--live [--seconds S]]\n"
        "                    [--json <path>] [--threads N] [--device N]\n"
        "\n"
        "模式（可组合，按顺序执行）:\n"
        "  --parity      对每个 case 读 raw 输入 -> 预处理 -> 后端 -> 反归一化 -> 与 .expected.f32 比较；\n"
        "                逐 case 打印 PARITY case=... max_abs=... mean_abs=... cosine=...，\n"
        "                末行 PARITY PASS / PARITY FAIL；不通过退出码 1。\n"
        "  --benchmark   跑 N 次真实推理，统计 ms min/mean/P50/P95/P99/max（默认 --iterations 20 --warmup 3）。\n"
        "  --timeline    用实测（或 --latency-ms 指定）延迟驱动 RtcController<14,100,8>：50Hz/20ms 步长、\n"
        "                100 步=2s、1kHz 伺服、hold_last=0、supply_period=2000ms-latency（默认 --chunks 4）。\n"
        "  --live        真实时钟 1kHz 控制线程 + 后台推理线程持续供给（默认 --seconds 5）；\n"
        "                可用 --ctrl-cpu/--infer-cpu 绑核、--mlock、--jerk-limiter、--export-trace。\n"
        "\n"
        "选项:\n"
        "  --backend ort|trt       后端；ort 用 --model 加载 ONNX，trt 用 --engine 加载 .engine。\n"
        "  --model <onnx>          ONNX 模型（input image[1,3,480,640] + state[1,14]，output actions[1,100,14]）。\n"
        "  --engine <engine>       TensorRT 序列化引擎（板端 trtexec 生成，fp32/fp16 均可）。\n"
        "  --fixtures <dir>        fixtures 目录（manifest.json + <case>.{rgb,state.f32,expected.f32}）。\n"
        "  --case NAME|all         选择 case；默认 all（benchmark/timeline/live 用第一个选中 case）。\n"
        "  --tolerance <float>     parity 的 max_abs 容差；默认取 manifest tolerances.fp32.max_abs（1e-3）。\n"
        "  --iterations N          benchmark 实测次数（默认 20）。\n"
        "  --warmup W              benchmark 预热次数（默认 3）。\n"
        "  --latency-ms X          timeline 指定推理延迟（毫秒）；默认实测均值。\n"
        "  --chunks K              timeline 供给块数（默认 4）。\n"
        "  --seconds S             live 运行秒数（默认 5）。\n"
        "  --ctrl-cpu ID           live：把 1kHz 控制线程绑到 CPU ID（Linux pthread_setaffinity_np）。\n"
        "  --infer-cpu ID          live：把推理线程绑到 CPU ID（Linux）。\n"
        "  --mlock                 live：尽量 mlockall(MCL_CURRENT)，失败告警并继续（Linux）。\n"
        "  --jerk-limiter          timeline/live：对 RTC 输出逐关节施加 JerkLimiter（默认关，用于对比）。\n"
        "  --export-trace <path>   live：把推理线程 obs_capture/infer_start/infer_end/publish 与控制线程\n"
        "                          servo_wake/rtc_tick/cmd_emit 的 CLOCK_MONOTONIC 纳秒事件写成 NDJSON。\n"
        "  --json <path>           把本次所有模式结果写入单个 JSON 对象（python3 json.load 可读）。\n"
        "  --threads N             ORT intra-op 线程数（0=ORT 默认；仅 --backend ort）。\n"
        "  --device N              TensorRT 设备号（默认 0；仅 --backend trt）。\n"
        "  --help, -h              显示本帮助。\n"
        "\n"
        "退出码: 0=成功；1=parity 不通过；2=用法/IO/模型加载/运行错误。\n"
        "示例:\n"
        "  det_rt_act_runner --backend ort --model ../act-baseline/export/act_aloha_fp32.onnx \\\n"
        "      --fixtures tests/fixtures/act --parity\n"
        "  det_rt_act_runner --backend ort --model ../act-baseline/export/act_aloha_fp32.onnx \\\n"
        "      --fixtures tests/fixtures/act --benchmark --json bench.json\n"
        "  det_rt_act_runner --backend trt --engine act_aloha_fp16.engine \\\n"
        "      --fixtures tests/fixtures/act --parity --tolerance 5e-2 --json parity-fp16.json\n");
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

bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// 返回 0=解析成功（可能 help），2=用法错误（已打印 usage）。
int parse_args(int argc, char** argv, Options& o, bool& help) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            help = true;
            return 0;
        }
    }
    auto need_value = [&](int& i, const std::string& flag, std::string& out) -> bool {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s requires a value\n", flag.c_str());
            return false;
        }
        out = argv[++i];
        return true;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string value;
        if (a == "--backend") {
            if (!need_value(i, a, value)) return 2;
            o.backend = value;
        } else if (a == "--model") {
            if (!need_value(i, a, o.model)) return 2;
        } else if (a == "--engine") {
            if (!need_value(i, a, o.engine)) return 2;
        } else if (a == "--fixtures") {
            if (!need_value(i, a, o.fixtures)) return 2;
        } else if (a == "--case") {
            if (!need_value(i, a, o.case_name)) return 2;
        } else if (a == "--tolerance") {
            if (!need_value(i, a, value)) return 2;
            if (!parse_double(value, o.tolerance) || o.tolerance <= 0.0) {
                std::fprintf(stderr, "error: --tolerance must be a positive number, got '%s'\n", value.c_str());
                return 2;
            }
            o.tolerance_set = true;
        } else if (a == "--iterations") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 1 || v > 100000) {
                std::fprintf(stderr, "error: --iterations must be in [1, 100000], got '%s'\n", value.c_str());
                return 2;
            }
            o.iterations = static_cast<int>(v);
        } else if (a == "--warmup") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 10000) {
                std::fprintf(stderr, "error: --warmup must be in [0, 10000], got '%s'\n", value.c_str());
                return 2;
            }
            o.warmup = static_cast<int>(v);
        } else if (a == "--latency-ms") {
            if (!need_value(i, a, value)) return 2;
            if (!parse_double(value, o.latency_ms) || o.latency_ms <= 0.0) {
                std::fprintf(stderr, "error: --latency-ms must be a positive number, got '%s'\n", value.c_str());
                return 2;
            }
            o.latency_set = true;
        } else if (a == "--chunks") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 1 || v > 1000) {
                std::fprintf(stderr, "error: --chunks must be in [1, 1000], got '%s'\n", value.c_str());
                return 2;
            }
            o.chunks = static_cast<int>(v);
        } else if (a == "--seconds") {
            if (!need_value(i, a, value)) return 2;
            if (!parse_double(value, o.seconds) || o.seconds <= 0.0 || o.seconds > 3600.0) {
                std::fprintf(stderr, "error: --seconds must be in (0, 3600], got '%s'\n", value.c_str());
                return 2;
            }
        } else if (a == "--json") {
            if (!need_value(i, a, o.json_path)) return 2;
        } else if (a == "--threads") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 1024) {
                std::fprintf(stderr, "error: --threads must be in [0, 1024], got '%s'\n", value.c_str());
                return 2;
            }
            o.threads = static_cast<int>(v);
        } else if (a == "--device") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 1024) {
                std::fprintf(stderr, "error: --device must be in [0, 1024], got '%s'\n", value.c_str());
                return 2;
            }
            o.device = static_cast<int>(v);
        } else if (a == "--ctrl-cpu") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 4095) {
                std::fprintf(stderr, "error: --ctrl-cpu must be in [0, 4095], got '%s'\n", value.c_str());
                return 2;
            }
            o.ctrl_cpu = static_cast<int>(v);
        } else if (a == "--infer-cpu") {
            if (!need_value(i, a, value)) return 2;
            long long v = 0;
            if (!parse_int(value, v) || v < 0 || v > 4095) {
                std::fprintf(stderr, "error: --infer-cpu must be in [0, 4095], got '%s'\n", value.c_str());
                return 2;
            }
            o.infer_cpu = static_cast<int>(v);
        } else if (a == "--mlock") {
            o.mlock = true;
        } else if (a == "--jerk-limiter") {
            o.jerk_limiter = true;
        } else if (a == "--export-trace") {
            if (!need_value(i, a, o.export_trace)) return 2;
            if (o.export_trace.empty()) {
                std::fprintf(stderr, "error: --export-trace requires a non-empty path\n");
                return 2;
            }
        } else if (a == "--parity") {
            o.parity = true;
        } else if (a == "--benchmark") {
            o.benchmark = true;
        } else if (a == "--timeline") {
            o.timeline = true;
        } else if (a == "--live") {
            o.live = true;
        } else {
            std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
            return 2;
        }
    }

    if (o.backend.empty()) {
        std::fprintf(stderr, "error: --backend is required (ort or trt)\n");
        return 2;
    }
    if (o.backend != "ort" && o.backend != "trt") {
        std::fprintf(stderr, "error: --backend must be 'ort' or 'trt', got '%s'\n", o.backend.c_str());
        return 2;
    }
    if (o.backend == "ort") {
        if (o.model.empty()) {
            std::fprintf(stderr, "error: --model <onnx> is required for --backend ort\n");
            return 2;
        }
        if (!o.engine.empty()) {
            std::fprintf(stderr, "error: --engine is only valid for --backend trt\n");
            return 2;
        }
    } else {
        if (o.engine.empty()) {
            std::fprintf(stderr, "error: --engine <engine> is required for --backend trt\n");
            return 2;
        }
        if (!o.model.empty()) {
            std::fprintf(stderr, "error: --model is only valid for --backend ort\n");
            return 2;
        }
    }
    if (o.fixtures.empty()) {
        std::fprintf(stderr, "error: --fixtures <dir> is required\n");
        return 2;
    }
    if (o.case_name.empty()) {
        std::fprintf(stderr, "error: --case must be a case name or 'all'\n");
        return 2;
    }
    if (!o.parity && !o.benchmark && !o.timeline && !o.live) {
        std::fprintf(stderr, "error: at least one mode is required (--parity, --benchmark, --timeline, --live)\n");
        return 2;
    }
    if (!o.export_trace.empty() && !o.live) {
        std::fprintf(stderr, "error: --export-trace requires --live\n");
        return 2;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 文件 / 极简 JSON 读取（只为 manifest.json 提取 cases 与统计量校验）
// ---------------------------------------------------------------------------
bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file: " + path;
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (f.bad()) {
        err = "failed while reading: " + path;
        return false;
    }
    return true;
}

bool read_binary_file(const std::string& path, std::vector<std::uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open file: " + path;
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "cannot determine file size: " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(end));
    f.seekg(0, std::ios::beg);
    if (end > 0 && !f.read(reinterpret_cast<char*>(out.data()), end)) {
        err = "failed while reading: " + path;
        return false;
    }
    return true;
}

void skip_ws(const std::string& s, std::size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
}

bool parse_json_string_at(const std::string& s, std::size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 > s.size()) return false;
                    pos += 4;
                    out.push_back('?');
                    break;
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

// 返回与 s[open_pos] 匹配的闭括号下标（跳过字符串内容）；open_pos 必须指向 '{' 或 '['。
std::size_t find_matching(const std::string& s, std::size_t open_pos) {
    if (open_pos >= s.size()) return std::string::npos;
    std::vector<char> stack;
    bool in_string = false;
    for (std::size_t i = open_pos; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            stack.push_back(c);
        } else if (c == '}' || c == ']') {
            if (stack.empty()) return std::string::npos;
            const char want = c == '}' ? '{' : '[';
            if (stack.back() != want) return std::string::npos;
            stack.pop_back();
            if (stack.empty()) return i;
        }
    }
    return std::string::npos;
}

// 找到 "key" 后紧跟的对象值（{...}），返回对象子串。
bool find_json_object(const std::string& text, const std::string& key, std::size_t from,
                      std::string& out_obj, std::size_t* value_pos = nullptr) {
    const std::string pattern = "\"" + key + "\"";
    std::size_t pos = text.find(pattern, from);
    while (pos != std::string::npos) {
        std::size_t p = pos + pattern.size();
        skip_ws(text, p);
        if (p < text.size() && text[p] == ':') {
            ++p;
            skip_ws(text, p);
            if (p < text.size() && text[p] == '{') {
                const std::size_t end = find_matching(text, p);
                if (end != std::string::npos) {
                    out_obj = text.substr(p, end - p + 1);
                    if (value_pos != nullptr) *value_pos = p;
                    return true;
                }
            }
        }
        pos = text.find(pattern, pos + 1);
    }
    return false;
}

bool find_json_number(const std::string& text, const std::string& key, std::size_t from, double& out) {
    const std::string pattern = "\"" + key + "\"";
    std::size_t pos = text.find(pattern, from);
    while (pos != std::string::npos) {
        std::size_t p = pos + pattern.size();
        skip_ws(text, p);
        if (p < text.size() && text[p] == ':') {
            ++p;
            skip_ws(text, p);
            const char* start = text.c_str() + p;
            char* end = nullptr;
            errno = 0;
            const double v = std::strtod(start, &end);
            if (errno == 0 && end != start && std::isfinite(v)) {
                out = v;
                return true;
            }
        }
        pos = text.find(pattern, pos + 1);
    }
    return false;
}

bool find_json_array(const std::string& text, const std::string& key, std::size_t from,
                     std::vector<double>& out) {
    const std::string pattern = "\"" + key + "\"";
    std::size_t pos = text.find(pattern, from);
    while (pos != std::string::npos) {
        std::size_t p = pos + pattern.size();
        skip_ws(text, p);
        if (p < text.size() && text[p] == ':') {
            ++p;
            skip_ws(text, p);
            if (p < text.size() && text[p] == '[') {
                const std::size_t end = find_matching(text, p);
                if (end == std::string::npos) return false;
                out.clear();
                std::size_t q = p + 1;
                while (q < end) {
                    skip_ws(text, q);
                    if (q >= end) break;
                    if (text[q] == ',') {
                        ++q;
                        continue;
                    }
                    const char* start = text.c_str() + q;
                    char* num_end = nullptr;
                    errno = 0;
                    const double v = std::strtod(start, &num_end);
                    if (errno != 0 || num_end == start) return false;
                    out.push_back(v);
                    q = static_cast<std::size_t>(num_end - text.c_str());
                }
                return true;
            }
        }
        pos = text.find(pattern, pos + 1);
    }
    return false;
}

// 从 manifest 的 "cases" 数组提取 case 名（支持 ["a","b"] 与 [{"name":"a"},...]）。
bool extract_case_names(const std::string& text, std::vector<std::string>& names) {
    names.clear();
    const std::string pattern = "\"cases\"";
    const std::size_t pos = text.find(pattern);
    if (pos == std::string::npos) return false;
    std::size_t p = pos + pattern.size();
    skip_ws(text, p);
    if (p >= text.size() || text[p] != ':') return false;
    ++p;
    skip_ws(text, p);
    if (p >= text.size() || text[p] != '[') return false;
    const std::size_t end = find_matching(text, p);
    if (end == std::string::npos) return false;
    std::size_t q = p + 1;
    while (q < end) {
        skip_ws(text, q);
        if (q >= end) break;
        if (text[q] == ',') {
            ++q;
            continue;
        }
        if (text[q] == '"') {
            std::string name;
            if (!parse_json_string_at(text, q, name)) return false;
            names.push_back(name);
        } else if (text[q] == '{') {
            const std::size_t obj_end = find_matching(text, q);
            if (obj_end == std::string::npos || obj_end > end) return false;
            const std::string obj = text.substr(q, obj_end - q + 1);
            double dummy = 0.0;
            (void)dummy;
            std::size_t np = obj.find("\"name\"");
            if (np == std::string::npos) return false;
            np += std::strlen("\"name\"");
            skip_ws(obj, np);
            if (np >= obj.size() || obj[np] != ':') return false;
            ++np;
            skip_ws(obj, np);
            std::string name;
            if (!parse_json_string_at(obj, np, name)) return false;
            names.push_back(name);
            q = obj_end + 1;
        } else {
            ++q;
        }
    }
    return !names.empty();
}

struct ManifestInfo {
    std::vector<std::string> case_names;
    bool have_tolerance{false};
    double tolerance{kDefaultTolerance};
    bool have_cosine_min{false};
    double cosine_min{kDefaultCosineMin};
};

bool check_manifest_stats(const std::string& text, std::string& err) {
    auto check_array = [&](const char* key, const auto& want) -> bool {
        std::vector<double> got;
        if (!find_json_array(text, key, 0, got)) return true;  // manifest 未提供该字段则跳过
        const std::size_t n = static_cast<std::size_t>(want.size());
        if (got.size() != n) {
            err = std::string("manifest ") + key + " has " + std::to_string(got.size()) +
                  " values, compiled stats have " + std::to_string(n);
            return false;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double w = static_cast<double>(want[i]);
            if (std::fabs(got[i] - w) > 1e-6) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "manifest %s[%zu]=%.9g != compiled %.9g", key, i, got[i], w);
                err = buf;
                return false;
            }
        }
        return true;
    };
    if (!check_array("image_mean_chw", det_rt::kActImageMean)) return false;
    if (!check_array("image_std_chw", det_rt::kActImageStd)) return false;
    if (!check_array("state_mean", det_rt::kActStateMean)) return false;
    if (!check_array("state_std", det_rt::kActStateStd)) return false;
    if (!check_array("action_mean", det_rt::kActActionMean)) return false;
    if (!check_array("action_std", det_rt::kActActionStd)) return false;
    double eps = 0.0;
    if (find_json_number(text, "eps", 0, eps)) {
        if (std::fabs(eps - static_cast<double>(det_rt::kActNormalizeEps)) > 1e-12) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "manifest eps=%.9g != compiled %.9g", eps,
                          static_cast<double>(det_rt::kActNormalizeEps));
            err = buf;
            return false;
        }
    }
    return true;
}

void parse_manifest_info(const std::string& text, ManifestInfo& info) {
    info = ManifestInfo{};
    (void)extract_case_names(text, info.case_names);
    std::string tolerances;
    if (find_json_object(text, "tolerances", 0, tolerances)) {
        std::string fp32;
        if (find_json_object(tolerances, "fp32", 0, fp32)) {
            double v = 0.0;
            if (find_json_number(fp32, "max_abs", 0, v) && v > 0.0) {
                info.tolerance = v;
                info.have_tolerance = true;
            }
        }
        double cm = 0.0;
        if (find_json_number(tolerances, "cosine_min", 0, cm) && cm >= -1.0 && cm <= 1.0) {
            info.cosine_min = cm;
            info.have_cosine_min = true;
        }
    }
}

// ---------------------------------------------------------------------------
// fixtures 加载
// ---------------------------------------------------------------------------
struct CaseData {
    std::string name;
    std::vector<std::uint8_t> rgb;
    std::vector<float> state;
    std::vector<float> expected;
    std::array<float, det_rt::kActDof> state_arr{};
};

bool all_finite(const float* data, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

bool load_case(const std::string& dir, const std::string& name, CaseData& out, std::string& err) {
    const std::string base = dir + "/" + name;
    out.name = name;

    std::vector<std::uint8_t> rgb;
    if (!read_binary_file(base + ".rgb", rgb, err)) return false;
    if (rgb.size() != det_rt::kActImageElems) {
        err = "fixture " + name + ".rgb has " + std::to_string(rgb.size()) + " bytes, expected " +
              std::to_string(det_rt::kActImageElems) + " (480*640*3)";
        return false;
    }

    std::vector<std::uint8_t> state_bytes;
    if (!read_binary_file(base + ".state.f32", state_bytes, err)) return false;
    if (state_bytes.size() != det_rt::kActDof * sizeof(float)) {
        err = "fixture " + name + ".state.f32 has " + std::to_string(state_bytes.size()) +
              " bytes, expected 56 (14 float32)";
        return false;
    }
    out.state.resize(det_rt::kActDof);
    std::memcpy(out.state.data(), state_bytes.data(), det_rt::kActDof * sizeof(float));
    if (!all_finite(out.state.data(), out.state.size())) {
        err = "fixture " + name + ".state.f32 contains non-finite values";
        return false;
    }
    for (std::size_t j = 0; j < det_rt::kActDof; ++j) out.state_arr[j] = out.state[j];

    std::vector<std::uint8_t> expected_bytes;
    if (!read_binary_file(base + ".expected.f32", expected_bytes, err)) return false;
    const std::size_t expected_elems = det_rt::kActDof * det_rt::kActHorizon;
    if (expected_bytes.size() != expected_elems * sizeof(float)) {
        err = "fixture " + name + ".expected.f32 has " + std::to_string(expected_bytes.size()) +
              " bytes, expected 5600 (100*14 float32)";
        return false;
    }
    out.expected.resize(expected_elems);
    std::memcpy(out.expected.data(), expected_bytes.data(), expected_elems * sizeof(float));
    if (!all_finite(out.expected.data(), out.expected.size())) {
        err = "fixture " + name + ".expected.f32 contains non-finite values";
        return false;
    }

    out.rgb = std::move(rgb);
    return true;
}

bool discover_cases(const std::string& dir, std::vector<std::string>& names, std::string& err) {
    names.clear();
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec) {
        err = "cannot list fixtures directory '" + dir + "': " + ec.message();
        return false;
    }
    const std::string suffix = ".expected.f32";
    for (const auto& entry : it) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.size() > suffix.size() &&
            fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
            names.push_back(fname.substr(0, fname.size() - suffix.size()));
        }
    }
    std::sort(names.begin(), names.end());
    if (names.empty()) {
        err = "no <case>.expected.f32 files found in fixtures directory: " + dir;
        return false;
    }
    return true;
}

bool load_fixtures(const std::string& dir, const std::string& requested_case, ManifestInfo& info,
                   std::vector<CaseData>& cases, std::string& err) {
    std::string manifest_text;
    if (!read_text_file(dir + "/manifest.json", manifest_text, err)) return false;
    parse_manifest_info(manifest_text, info);
    if (!check_manifest_stats(manifest_text, err)) return false;

    std::vector<std::string> on_disk;
    if (!discover_cases(dir, on_disk, err)) return false;

    std::vector<std::string> names;
    if (!info.case_names.empty()) {
        names = info.case_names;
        std::vector<std::string> manifest_sorted = names;
        std::sort(manifest_sorted.begin(), manifest_sorted.end());
        if (manifest_sorted != on_disk) {
            std::string m_list;
            for (const auto& n : manifest_sorted) m_list += n + " ";
            std::string d_list;
            for (const auto& n : on_disk) d_list += n + " ";
            err = "manifest cases [" + m_list + "] do not match files on disk [" + d_list + "]";
            return false;
        }
    } else {
        names = on_disk;
    }

    if (requested_case != "all") {
        if (std::find(names.begin(), names.end(), requested_case) == names.end()) {
            std::string avail;
            for (const auto& n : names) avail += n + " ";
            err = "case '" + requested_case + "' not found; available: " + avail;
            return false;
        }
        names = {requested_case};
    }

    cases.clear();
    cases.reserve(names.size());
    for (const auto& n : names) {
        CaseData c;
        if (!load_case(dir, n, c, err)) return false;
        cases.push_back(std::move(c));
    }
    return true;
}

ActObs make_obs(const CaseData& c, std::uint64_t frame_id, std::uint64_t capture_ns) {
    ActObs obs{};
    obs.frame_id = frame_id;
    obs.capture_ns = capture_ns;
    obs.rgb = c.rgb.data();
    obs.width = static_cast<std::uint32_t>(det_rt::kActImageWidth);
    obs.height = static_cast<std::uint32_t>(det_rt::kActImageHeight);
    obs.state = c.state_arr;
    return obs;
}

// ---------------------------------------------------------------------------
// 极简 JSON 输出器（保证合法 JSON，NaN/Inf 写成 null）
// ---------------------------------------------------------------------------
class JsonWriter {
public:
    void begin_object() {
        prefix();
        out_ += '{';
        first_.push_back(true);
        ++depth_;
    }
    void end_object() {
        const bool empty = first_.empty() || first_.back();
        if (!first_.empty()) first_.pop_back();
        --depth_;
        if (!empty) {
            out_ += '\n';
            out_ += indent();
        }
        out_ += '}';
    }
    void begin_array() {
        prefix();
        out_ += '[';
        first_.push_back(true);
        ++depth_;
    }
    void end_array() {
        const bool empty = first_.empty() || first_.back();
        if (!first_.empty()) first_.pop_back();
        --depth_;
        if (!empty) {
            out_ += '\n';
            out_ += indent();
        }
        out_ += ']';
    }
    void key(const std::string& k) {
        prefix();
        out_ += '"';
        out_ += escape(k);
        out_ += "\":";
        after_key_ = true;
    }
    void num(double v) {
        prefix();
        if (!std::isfinite(v)) {
            out_ += "null";
            return;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.12g", v);
        out_ += buf;
    }
    void u64(std::uint64_t v) {
        prefix();
        out_ += std::to_string(v);
    }
    void i64(long long v) {
        prefix();
        out_ += std::to_string(v);
    }
    void boolean(bool v) {
        prefix();
        out_ += v ? "true" : "false";
    }
    void str(const std::string& v) {
        prefix();
        out_ += '"';
        out_ += escape(v);
        out_ += '"';
    }
    void null_value() {
        prefix();
        out_ += "null";
    }
    std::string finish() { return out_ + "\n"; }

private:
    void prefix() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (!first_.empty()) {
            if (!first_.back()) out_ += ',';
            first_.back() = false;
        }
        if (!first_.empty()) {
            out_ += '\n';
            out_ += indent();
        }
    }
    std::string indent() const { return std::string(static_cast<std::size_t>(depth_) * 2, ' '); }
    static std::string escape(const std::string& s) {
        std::string r;
        r.reserve(s.size() + 8);
        for (const char c : s) {
            const unsigned char u = static_cast<unsigned char>(c);
            switch (c) {
                case '"': r += "\\\""; break;
                case '\\': r += "\\\\"; break;
                case '\b': r += "\\b"; break;
                case '\f': r += "\\f"; break;
                case '\n': r += "\\n"; break;
                case '\r': r += "\\r"; break;
                case '\t': r += "\\t"; break;
                default:
                    if (u < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", u);
                        r += buf;
                    } else {
                        r.push_back(c);
                    }
                    break;
            }
        }
        return r;
    }

    std::string out_;
    std::vector<bool> first_;
    int depth_{0};
    bool after_key_{false};
};

// ---------------------------------------------------------------------------
// 统计工具
// ---------------------------------------------------------------------------
double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    double rank = std::ceil(p / 100.0 * static_cast<double>(values.size()));
    if (rank < 1.0) rank = 1.0;
    if (rank > static_cast<double>(values.size())) rank = static_cast<double>(values.size());
    return values[static_cast<std::size_t>(rank - 1.0)];
}

double min_of(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}
double max_of(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
}
double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

// ---------------------------------------------------------------------------
// parity
// ---------------------------------------------------------------------------
struct ParityCaseResult {
    std::string name;
    double max_abs{0.0};
    double mean_abs{0.0};
    double cosine{0.0};
    bool finite{false};
    bool pass{false};
};

struct ParityResult {
    bool executed{false};
    bool pass{false};
    double tolerance{kDefaultTolerance};
    double cosine_min{kDefaultCosineMin};
    double max_abs{0.0};
    double mean_abs{0.0};
    double cosine{0.0};
    std::vector<ParityCaseResult> cases;
};

ParityCaseResult compare_parity_case(const ActActionChunk& got, const std::vector<float>& expected,
                                     double tolerance, double cosine_min) {
    ParityCaseResult r;
    const std::size_t n = det_rt::kActDof * det_rt::kActHorizon;
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    bool finite = true;
    for (std::size_t s = 0; s < det_rt::kActHorizon && finite; ++s) {
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) {
            const double a = static_cast<double>(got.q[s][j]);
            const double b = static_cast<double>(expected[s * det_rt::kActDof + j]);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                finite = false;
                break;
            }
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            sum_abs += d;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
    }
    r.finite = finite;
    if (!finite) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        r.max_abs = nan;
        r.mean_abs = nan;
        r.cosine = nan;
        r.pass = false;
        return r;
    }
    r.max_abs = max_abs;
    r.mean_abs = sum_abs / static_cast<double>(n);
    const double denom = std::sqrt(na) * std::sqrt(nb);
    r.cosine = denom > 0.0 ? dot / denom : 0.0;
    r.pass = (r.max_abs <= tolerance) && (r.cosine >= cosine_min);
    return r;
}

bool run_parity(IActEngine& engine, const std::vector<CaseData>& cases, double tolerance,
                double cosine_min, ParityResult& out) {
    out = ParityResult{};
    out.executed = true;
    out.tolerance = tolerance;
    out.cosine_min = cosine_min;
    out.pass = true;
    bool any = false;
    for (const auto& c : cases) {
        ActObs obs = make_obs(c, 0, 0);
        ActActionChunk chunk{};
        ParityCaseResult r;
        r.name = c.name;
        if (!engine.infer(obs, chunk)) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            r.max_abs = nan;
            r.mean_abs = nan;
            r.cosine = nan;
            r.finite = false;
            r.pass = false;
            std::fprintf(stderr, "error: parity inference failed for case %s: %s\n", c.name.c_str(),
                         engine.stats().last_error.c_str());
        } else {
            r = compare_parity_case(chunk, c.expected, tolerance, cosine_min);
            r.name = c.name;
        }
        std::printf("PARITY case=%s max_abs=%.6g mean_abs=%.6g cosine=%.9f\n", r.name.c_str(), r.max_abs,
                    r.mean_abs, r.cosine);
        out.pass = out.pass && r.pass;
        if (!any) {
            out.max_abs = r.max_abs;
            out.mean_abs = r.mean_abs;
            out.cosine = r.cosine;
            any = true;
        } else {
            out.max_abs = std::fmax(out.max_abs, r.max_abs);
            out.mean_abs = (out.mean_abs + r.mean_abs) / 2.0;  // 简化：逐 case 等权；两 case 时即均值
            out.cosine = std::fmin(out.cosine, r.cosine);
        }
        out.cases.push_back(r);
    }
    std::printf("PARITY %s\n", out.pass ? "PASS" : "FAIL");
    return out.pass;
}

// ---------------------------------------------------------------------------
// benchmark
// ---------------------------------------------------------------------------
struct BenchResult {
    bool executed{false};
    int iterations{0};
    int warmup{0};
    double load_ms{0.0};
    double first_infer_ms{0.0};
    double forward_mean_ms{0.0};
    std::vector<double> samples_ms;
    double min_ms{0.0};
    double mean_ms{0.0};
    double p50_ms{0.0};
    double p95_ms{0.0};
    double p99_ms{0.0};
    double max_ms{0.0};
};

bool run_benchmark(IActEngine& engine, const CaseData& c, const Options& o, BenchResult& out,
                   std::string& err) {
    out = BenchResult{};
    out.executed = true;
    out.iterations = o.iterations;
    out.warmup = o.warmup;
    out.load_ms = engine.stats().load_ms;

    ActObs obs = make_obs(c, 0, 0);
    double first_infer = -1.0;
    for (int i = 0; i < o.warmup; ++i) {
        obs.frame_id = static_cast<std::uint64_t>(i + 1);
        obs.capture_ns = det_rt::act_now_ns();
        ActActionChunk chunk{};
        const std::uint64_t t0 = det_rt::act_now_ns();
        if (!engine.infer(obs, chunk)) {
            err = "benchmark warmup inference failed: " + engine.stats().last_error;
            return false;
        }
        const std::uint64_t t1 = det_rt::act_now_ns();
        if (i == 0) first_infer = static_cast<double>(t1 - t0) / 1.0e6;
    }

    const det_rt::ActEngineStats before = engine.stats();
    out.samples_ms.reserve(static_cast<std::size_t>(o.iterations));
    for (int i = 0; i < o.iterations; ++i) {
        obs.frame_id = static_cast<std::uint64_t>(o.warmup + i + 1);
        obs.capture_ns = det_rt::act_now_ns();
        ActActionChunk chunk{};
        const std::uint64_t t0 = det_rt::act_now_ns();
        if (!engine.infer(obs, chunk)) {
            err = "benchmark inference failed at iteration " + std::to_string(i) + ": " +
                  engine.stats().last_error;
            return false;
        }
        const std::uint64_t t1 = det_rt::act_now_ns();
        const double ms = static_cast<double>(t1 - t0) / 1.0e6;
        out.samples_ms.push_back(ms);
        if (first_infer < 0.0) first_infer = ms;
    }
    const det_rt::ActEngineStats after = engine.stats();
    const std::uint64_t d_forwards = after.forwards - before.forwards;
    const std::uint64_t d_ns = after.forward_ns_total - before.forward_ns_total;
    out.first_infer_ms = first_infer < 0.0 ? 0.0 : first_infer;
    out.forward_mean_ms = d_forwards > 0 ? static_cast<double>(d_ns) / static_cast<double>(d_forwards) / 1.0e6 : 0.0;
    out.min_ms = min_of(out.samples_ms);
    out.mean_ms = mean_of(out.samples_ms);
    out.p50_ms = percentile(out.samples_ms, 50.0);
    out.p95_ms = percentile(out.samples_ms, 95.0);
    out.p99_ms = percentile(out.samples_ms, 99.0);
    out.max_ms = max_of(out.samples_ms);

    std::printf(
        "BENCH backend=%s iterations=%d warmup=%d load_ms=%.3f first_infer_ms=%.3f forward_mean_ms=%.3f "
        "min_ms=%.3f mean_ms=%.3f p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f\n",
        engine.backend(), o.iterations, o.warmup, out.load_ms, out.first_infer_ms, out.forward_mean_ms,
        out.min_ms, out.mean_ms, out.p50_ms, out.p95_ms, out.p99_ms, out.max_ms);
    return true;
}

// ---------------------------------------------------------------------------
// 线程隔离 / 追踪打点 / 运动学指标辅助
// ---------------------------------------------------------------------------
constexpr std::size_t kBoundaryWindowTicks = 12;  // 块切换后 12 拍（12ms）视为过渡窗口

#if defined(__linux__)
bool pin_current_thread(int cpu, std::string& err) {
    if (cpu < 0) return true;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<std::size_t>(cpu), &set);
    const int rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
    if (rc != 0) {
        err = "pthread_setaffinity_np(cpu=" + std::to_string(cpu) + ") failed: " + std::strerror(rc);
        return false;
    }
    return true;
}
int current_cpu() noexcept {
    const int c = ::sched_getcpu();
    return c >= 0 ? c : -1;
}
#else
bool pin_current_thread(int cpu, std::string&) {
    (void)cpu;
    return true;
}
int current_cpu() noexcept { return -1; }
#endif

std::int32_t current_pid() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    return static_cast<std::int32_t>(::getpid());
#else
    return 0;
#endif
}

// 与 RoboTraceOpt 对齐的最小追踪事件：CLOCK_MONOTONIC 纳秒时间戳（ts_ns/end_ns），
// 瞬态事件 end_ns == ts_ns；thread=infer|ctrl。按 ts_ns 排序后逐行写成 NDJSON。
struct TraceEvent {
    std::uint64_t ts_ns{0};
    std::uint64_t end_ns{0};
    std::uint64_t frame_id{0};
    std::uint64_t generation{0};
    const char* name{""};
    std::int32_t cpu{-1};
    std::int32_t pid{0};
    std::uint8_t thread{0};  // 0 = infer（推理线程），1 = ctrl（1kHz 控制线程）
    bool ok{true};
};

bool write_trace_ndjson(const std::string& path, std::vector<TraceEvent>& events, std::string& err) {
    std::stable_sort(events.begin(), events.end(),
                     [](const TraceEvent& a, const TraceEvent& b) { return a.ts_ns < b.ts_ns; });
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open trace output for writing: " + path;
        return false;
    }
    char line[320];
    for (const TraceEvent& e : events) {
        const std::uint64_t end_ns = e.end_ns >= e.ts_ns ? e.end_ns : e.ts_ns;
        const int n = std::snprintf(
            line, sizeof(line),
            "{\"ts_ns\":%llu,\"end_ns\":%llu,\"name\":\"%s\",\"thread\":\"%s\",\"frame_id\":%llu,"
            "\"generation\":%llu,\"cpu\":%d,\"pid\":%d,\"ok\":%s}\n",
            static_cast<unsigned long long>(e.ts_ns), static_cast<unsigned long long>(end_ns), e.name,
            e.thread == 0 ? "infer" : "ctrl", static_cast<unsigned long long>(e.frame_id),
            static_cast<unsigned long long>(e.generation), static_cast<int>(e.cpu), static_cast<int>(e.pid),
            e.ok ? "true" : "false");
        if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(line)) {
            err = "trace line formatting overflow";
            return false;
        }
        f.write(line, static_cast<std::streamsize>(n));
    }
    if (!f) {
        err = "failed while writing trace output: " + path;
        return false;
    }
    return true;
}

// 每拍调用一次的增量运动学统计（全部栈上数组、无堆分配）：
//   max_abs_delta_q / max_jerk             全窗口最大 |Δq|、|jerk|
//   boundary_max_abs_delta_q / boundary_max_jerk  块切换后 kBoundaryWindowTicks 拍内的最大值
//   max_tracking_error                     jerk 限幅输出相对 RTC 原始目标的最大偏差
struct MotionMetrics {
    bool have_prev{false};
    bool have_vel{false};
    bool have_acc{false};
    std::array<double, det_rt::kActDof> prev_cmd{};
    std::array<double, det_rt::kActDof> prev_vel{};
    std::array<double, det_rt::kActDof> prev_acc{};
    std::uint64_t prev_gen{0};
    std::uint64_t boundaries{0};
    std::size_t since_gen{0};
    double max_abs_delta_q{0.0};
    double boundary_max_abs_delta_q{0.0};
    double max_jerk{0.0};
    double boundary_max_jerk{0.0};
    double max_tracking_error{0.0};

    void update(const std::array<float, det_rt::kActDof>& cmd, const std::array<float, det_rt::kActDof>& target,
                std::uint64_t generation, double dt_s) noexcept {
        std::array<double, det_rt::kActDof> vel{};
        std::array<double, det_rt::kActDof> acc{};
        double delta = 0.0;
        double jerk_tick = 0.0;
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) {
            const double q = static_cast<double>(cmd[j]);
            vel[j] = have_prev ? (q - prev_cmd[j]) / dt_s : 0.0;
            acc[j] = have_vel ? (vel[j] - prev_vel[j]) / dt_s : 0.0;
            if (have_acc) {
                const double jk = (acc[j] - prev_acc[j]) / dt_s;
                jerk_tick = std::max(jerk_tick, std::fabs(jk));
            }
            if (have_prev) delta = std::max(delta, std::fabs(q - prev_cmd[j]));
            max_tracking_error = std::max(max_tracking_error, std::fabs(q - static_cast<double>(target[j])));
        }
        if (have_prev) {
            max_abs_delta_q = std::max(max_abs_delta_q, delta);
            if (generation != prev_gen) {
                ++boundaries;
                since_gen = 0;
            } else {
                ++since_gen;
            }
            if (since_gen < kBoundaryWindowTicks) {
                boundary_max_abs_delta_q = std::max(boundary_max_abs_delta_q, delta);
                if (have_acc) boundary_max_jerk = std::max(boundary_max_jerk, jerk_tick);
            }
        }
        if (have_acc) max_jerk = std::max(max_jerk, jerk_tick);
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) prev_cmd[j] = static_cast<double>(cmd[j]);
        prev_vel = vel;
        prev_acc = acc;
        prev_gen = generation;
        have_prev = true;
        have_vel = true;
        have_acc = true;
    }
};

// 对 RTC 输出逐关节施加 JerkLimiter；失败（非有限/非法输入）返回 false，由调用方 fail-closed。
bool apply_jerk_limiter(std::array<det_rt::JerkLimiter, det_rt::kActDof>& limiters, bool& initialized,
                        const std::array<float, det_rt::kActDof>& target, double dt_s,
                        const det_rt::MotionLimits& limits,
                        std::array<float, det_rt::kActDof>& out) noexcept {
    if (!initialized) {
        for (std::size_t j = 0; j < det_rt::kActDof; ++j) limiters[j].reset(static_cast<double>(target[j]));
        initialized = true;
    }
    for (std::size_t j = 0; j < det_rt::kActDof; ++j) {
        double y = 0.0;
        if (!limiters[j].step(static_cast<double>(target[j]), dt_s, limits, y) || !std::isfinite(y)) {
            return false;
        }
        out[j] = static_cast<float>(y);
    }
    return true;
}

// ---------------------------------------------------------------------------
// timeline：实测/指定延迟驱动 RtcController<14,100,8>
// ---------------------------------------------------------------------------
// 一组「过渡开/关 × jerk 限幅开/关」配置在给定块序列上的实测指标。
struct TransitionVariant {
    bool blend{true};
    bool jerk_limiter{false};
    std::uint64_t boundaries{0};
    std::uint64_t downstream_commands{0};
    std::uint64_t nonfinite_commands{0};
    double max_abs_delta_q{0.0};
    double boundary_max_abs_delta_q{0.0};
    double max_jerk{0.0};
    double boundary_max_jerk{0.0};
    double max_tracking_error{0.0};
};

struct TimelineResult {
    bool executed{false};
    double latency_ms{0.0};
    bool latency_measured{true};
    double supply_period_ms{0.0};
    double chunk_span_ms{kChunkSpanMs};
    double servo_period_ms{1.0};
    int chunks{0};
    std::uint64_t ticks{0};
    double duration_ms{0.0};
    std::uint64_t expected_returns{0};
    std::uint64_t actual_returns{0};
    double valid_ratio{0.0};
    std::uint64_t no_chunk{0};
    std::uint64_t not_ready{0};
    std::uint64_t expired{0};
    std::uint64_t chunks_received{0};
    std::uint64_t chunks_accepted{0};
    std::uint64_t chunks_rejected_late{0};
    std::uint64_t chunks_rejected_stale{0};
    std::uint64_t chunks_rejected_old{0};
    std::uint64_t chunks_rejected_invalid{0};
    std::uint64_t steps_applied{0};
    double first_age_ms{0.0};
    double max_age_ms{0.0};
    double mean_age_ms{0.0};
    std::uint64_t held_ticks{0};
    std::uint64_t last_generation{0};
    std::uint64_t last_step{0};
    std::uint64_t downstream_commands{0};
    std::uint64_t nonfinite_commands{0};
    // 块间过渡 / jerk 限幅实测指标（见 MotionMetrics）
    bool jerk_limiter{false};
    std::uint64_t boundaries{0};
    double max_abs_delta_q{0.0};
    double boundary_max_abs_delta_q{0.0};
    double max_jerk{0.0};
    double boundary_max_jerk{0.0};
    double max_tracking_error{0.0};
    double boundary_window_ms{0.0};
    std::array<TransitionVariant, 4> transition_compare{};
};

template <typename Controller>
bool timeline_chunk_to_rtc(const ActActionChunk& in, typename Controller::Chunk& out) noexcept {
    if (in.step_period_ns == 0 || in.steps == 0 || in.steps > det_rt::kActHorizon ||
        in.ready_ns < in.infer_start_ns || !det_rt::act_chunk_is_finite(in)) {
        return false;
    }
    out.generation = in.generation;
    out.source_frame_id = in.source_frame_id;
    out.start_ns = in.start_ns;
    out.step_period_ns = in.step_period_ns;
    out.infer_start_ns = in.infer_start_ns;
    out.ready_ns = in.ready_ns;
    out.hold_last_ns = in.hold_last_ns;
    out.steps = in.steps;
    out.q = in.q;
    return true;
}

template <std::size_t BlendTicks>
bool run_timeline_variant(const std::vector<ActActionChunk>& chunks, std::uint64_t end_ns, bool use_jerk_limiter,
                          TransitionVariant& out) {
    using Controller = det_rt::RtcController<det_rt::kActDof, det_rt::kActHorizon, BlendTicks>;
    Controller rtc;
    std::array<float, det_rt::kActDof> raw{};
    std::array<float, det_rt::kActDof> cmd{};
    std::array<det_rt::JerkLimiter, det_rt::kActDof> limiters{};
    bool limiter_init = false;
    const det_rt::MotionLimits limits{};
    const double dt_s = static_cast<double>(kServoNs) / 1.0e9;
    MotionMetrics metrics;
    std::size_t next = 0;
    for (std::uint64_t t = 0; t < end_ns; t += kServoNs) {
        while (next < chunks.size() && chunks[next].ready_ns <= t) {
            typename Controller::Chunk rc{};
            if (!timeline_chunk_to_rtc<Controller>(chunks[next], rc)) return false;
            rtc.publish(rc);
            ++next;
        }
        const bool ok = rtc.tick(t, kServoNs, 0, raw);
        if (!ok) continue;
        bool finite = true;
        for (float v : raw) finite = finite && std::isfinite(v);
        if (!finite) {
            ++out.nonfinite_commands;
            continue;
        }
        if (use_jerk_limiter) {
            if (!apply_jerk_limiter(limiters, limiter_init, raw, dt_s, limits, cmd)) {
                ++out.nonfinite_commands;
                continue;
            }
        } else {
            cmd = raw;
        }
        ++out.downstream_commands;
        metrics.update(cmd, raw, rtc.generation(), dt_s);
    }
    out.boundaries = metrics.boundaries;
    out.max_abs_delta_q = metrics.max_abs_delta_q;
    out.boundary_max_abs_delta_q = metrics.boundary_max_abs_delta_q;
    out.max_jerk = metrics.max_jerk;
    out.boundary_max_jerk = metrics.boundary_max_jerk;
    out.max_tracking_error = metrics.max_tracking_error;
    return true;
}

bool measure_latency_ms(IActEngine& engine, const CaseData& c, int warmup, int samples, double& out_ms,
                        std::string& err) {
    ActObs obs = make_obs(c, 0, 0);
    for (int i = 0; i < warmup; ++i) {
        obs.frame_id = static_cast<std::uint64_t>(i + 1);
        obs.capture_ns = det_rt::act_now_ns();
        ActActionChunk chunk{};
        if (!engine.infer(obs, chunk)) {
            err = "latency warmup inference failed: " + engine.stats().last_error;
            return false;
        }
    }
    double sum = 0.0;
    int done = 0;
    for (int i = 0; i < samples; ++i) {
        obs.frame_id = static_cast<std::uint64_t>(warmup + i + 1);
        obs.capture_ns = det_rt::act_now_ns();
        ActActionChunk chunk{};
        const std::uint64_t t0 = det_rt::act_now_ns();
        if (!engine.infer(obs, chunk)) {
            err = "latency measurement inference failed: " + engine.stats().last_error;
            return false;
        }
        const std::uint64_t t1 = det_rt::act_now_ns();
        sum += static_cast<double>(t1 - t0) / 1.0e6;
        ++done;
    }
    out_ms = done > 0 ? sum / static_cast<double>(done) : 0.0;
    return done > 0;
}

bool run_timeline(IActEngine& engine, const CaseData& c, const Options& o, TimelineResult& out,
                  std::string& err) {
    out = TimelineResult{};
    out.executed = true;
    out.chunks = o.chunks;
    out.servo_period_ms = static_cast<double>(kServoNs) / 1.0e6;
    out.chunk_span_ms = kChunkSpanMs;

    double latency_ms = 0.0;
    if (o.latency_set) {
        latency_ms = o.latency_ms;
        out.latency_measured = false;
    } else {
        if (!measure_latency_ms(engine, c, 2, 5, latency_ms, err)) return false;
        out.latency_measured = true;
    }
    if (!(latency_ms > 0.0) || latency_ms >= kChunkSpanMs) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "timeline requires 0 < latency_ms < %.0f (chunk span); got %.3f ms", kChunkSpanMs,
                      latency_ms);
        err = buf;
        return false;
    }
    out.latency_ms = latency_ms;
    const std::uint64_t latency_ns = static_cast<std::uint64_t>(std::llround(latency_ms * 1.0e6));
    const std::uint64_t supply_period_ns = det_rt::kActChunkSpanNs - latency_ns;
    out.supply_period_ms = static_cast<double>(supply_period_ns) / 1.0e6;

    // 用真实推理产出 K 块动作；时间戳按虚拟时间线覆盖为 start=i*supply、ready=start+latency。
    std::vector<ActActionChunk> chunks;
    chunks.reserve(static_cast<std::size_t>(o.chunks));
    for (int i = 0; i < o.chunks; ++i) {
        const std::uint64_t start_ns = static_cast<std::uint64_t>(i) * supply_period_ns;
        ActObs obs = make_obs(c, static_cast<std::uint64_t>(i), start_ns);
        ActActionChunk chunk{};
        if (!engine.infer(obs, chunk)) {
            err = "timeline inference failed at chunk " + std::to_string(i) + ": " +
                  engine.stats().last_error;
            return false;
        }
        chunk.generation = static_cast<std::uint64_t>(i + 1);
        chunk.source_frame_id = static_cast<std::uint64_t>(i);
        chunk.start_ns = start_ns;
        chunk.infer_start_ns = start_ns;
        chunk.ready_ns = start_ns + latency_ns;
        chunk.step_period_ns = det_rt::kActStepPeriodNs;
        chunk.steps = det_rt::kActHorizon;
        chunk.hold_last_ns = 0;
        chunks.push_back(chunk);
    }

    const std::uint64_t end_ns = static_cast<std::uint64_t>(o.chunks - 1) * supply_period_ns +
                                 det_rt::kActChunkSpanNs;
    ActRtcController rtc;
    std::array<float, det_rt::kActDof> raw_cmd{};
    std::array<float, det_rt::kActDof> cmd{};
    std::array<det_rt::JerkLimiter, det_rt::kActDof> limiters{};
    bool limiter_init = false;
    const det_rt::MotionLimits limits{};
    const double dt_s = static_cast<double>(kServoNs) / 1.0e9;
    std::size_t next = 0;
    std::uint64_t downstream = 0;
    std::uint64_t nonfinite = 0;
    std::uint64_t ticks = 0;
    for (std::uint64_t t = 0; t < end_ns; t += kServoNs) {
        while (next < chunks.size() && chunks[next].ready_ns <= t) {
            ActRtcController::Chunk rc{};
            if (!det_rt::act_chunk_to_rtc(chunks[next], rc)) {
                err = "act_chunk_to_rtc rejected chunk " + std::to_string(next);
                return false;
            }
            rtc.publish(rc);
            ++next;
        }
        const bool ok = rtc.tick(t, kServoNs, 0, raw_cmd);
        bool emitted = ok;
        if (ok) {
            bool finite = true;
            for (float v : raw_cmd) finite = finite && std::isfinite(v);
            if (!finite) {
                ++nonfinite;
                emitted = false;
            }
        }
        if (emitted && o.jerk_limiter) {
            if (!apply_jerk_limiter(limiters, limiter_init, raw_cmd, dt_s, limits, cmd)) {
                ++nonfinite;
                emitted = false;
            }
        } else if (emitted) {
            cmd = raw_cmd;
        }
        if (emitted) ++downstream;
        ++ticks;
    }

    // 同一条块序列上再跑 4 个过渡/限幅配置：blend{on,off} × jerk_limiter{off,on}。
    out.jerk_limiter = o.jerk_limiter;
    out.boundary_window_ms = static_cast<double>(kBoundaryWindowTicks * kServoNs) / 1.0e6;
    const std::array<bool, 4> blend_flags{true, false, true, false};
    const std::array<bool, 4> jerk_flags{false, false, true, true};
    for (std::size_t vi = 0; vi < out.transition_compare.size(); ++vi) {
        TransitionVariant& v = out.transition_compare[vi];
        v = TransitionVariant{};
        v.blend = blend_flags[vi];
        v.jerk_limiter = jerk_flags[vi];
        const bool vok = blend_flags[vi] ? run_timeline_variant<8>(chunks, end_ns, jerk_flags[vi], v)
                                         : run_timeline_variant<0>(chunks, end_ns, jerk_flags[vi], v);
        if (!vok) {
            err = "timeline transition variant rejected chunk (invalid chunk)";
            return false;
        }
        if (blend_flags[vi] && jerk_flags[vi] == o.jerk_limiter) {
            out.boundaries = v.boundaries;
            out.max_abs_delta_q = v.max_abs_delta_q;
            out.boundary_max_abs_delta_q = v.boundary_max_abs_delta_q;
            out.max_jerk = v.max_jerk;
            out.boundary_max_jerk = v.boundary_max_jerk;
            out.max_tracking_error = v.max_tracking_error;
        }
    }

    const auto& st = rtc.stats();
    out.ticks = ticks;
    out.duration_ms = static_cast<double>(end_ns) / 1.0e6;
    out.expected_returns = st.expected_returns;
    out.actual_returns = st.actual_returns;
    out.valid_ratio = st.expected_returns > 0
                          ? static_cast<double>(st.actual_returns) / static_cast<double>(st.expected_returns)
                          : 0.0;
    out.no_chunk = st.ticks_no_chunk;
    out.not_ready = st.ticks_not_ready;
    out.expired = st.ticks_expired;
    out.chunks_received = st.chunks_received;
    out.chunks_accepted = st.chunks_accepted;
    out.chunks_rejected_late = st.chunks_rejected_late;
    out.chunks_rejected_stale = st.chunks_rejected_stale;
    out.chunks_rejected_old = st.chunks_rejected_old;
    out.chunks_rejected_invalid = st.chunks_rejected_invalid;
    out.steps_applied = st.steps_applied;
    out.first_age_ms = static_cast<double>(st.first_age_ns) / 1.0e6;
    out.max_age_ms = static_cast<double>(st.max_age_ns) / 1.0e6;
    out.mean_age_ms = st.actual_returns > 0
                          ? static_cast<double>(st.sum_age_ns) / static_cast<double>(st.actual_returns) / 1.0e6
                          : 0.0;
    out.held_ticks = st.held_ticks;
    out.last_generation = st.last_generation;
    out.last_step = static_cast<std::uint64_t>(st.last_step);
    out.downstream_commands = downstream;
    out.nonfinite_commands = nonfinite;

    std::printf(
        "TIMELINE latency_ms=%.3f source=%s supply_period_ms=%.3f chunk_span_ms=%.3f servo_period_ms=%.3f "
        "chunks=%d ticks=%llu expected=%llu actual=%llu valid_ratio=%.6f no_chunk=%llu not_ready=%llu "
        "expired=%llu chunks_received=%llu chunks_accepted=%llu steps_applied=%llu first_age_ms=%.3f "
        "max_age_ms=%.3f mean_age_ms=%.3f held_ticks=%llu downstream=%llu nonfinite=%llu "
        "last_generation=%llu last_step=%llu\n",
        out.latency_ms, out.latency_measured ? "measured" : "specified", out.supply_period_ms,
        out.chunk_span_ms, out.servo_period_ms, o.chunks, static_cast<unsigned long long>(out.ticks),
        static_cast<unsigned long long>(out.expected_returns),
        static_cast<unsigned long long>(out.actual_returns), out.valid_ratio,
        static_cast<unsigned long long>(out.no_chunk), static_cast<unsigned long long>(out.not_ready),
        static_cast<unsigned long long>(out.expired), static_cast<unsigned long long>(out.chunks_received),
        static_cast<unsigned long long>(out.chunks_accepted),
        static_cast<unsigned long long>(out.steps_applied), out.first_age_ms, out.max_age_ms,
        out.mean_age_ms, static_cast<unsigned long long>(out.held_ticks),
        static_cast<unsigned long long>(out.downstream_commands),
        static_cast<unsigned long long>(out.nonfinite_commands),
        static_cast<unsigned long long>(out.last_generation),
        static_cast<unsigned long long>(out.last_step));
    for (const TransitionVariant& v : out.transition_compare) {
        std::printf(
            "TIMELINE_TRANSITION blend=%s jerk_limiter=%s boundaries=%llu boundary_max_abs_delta_q=%.6g "
            "boundary_max_jerk=%.6g max_abs_delta_q=%.6g max_jerk=%.6g max_tracking_error=%.6g "
            "downstream=%llu nonfinite=%llu\n",
            v.blend ? "on" : "off", v.jerk_limiter ? "on" : "off",
            static_cast<unsigned long long>(v.boundaries), v.boundary_max_abs_delta_q, v.boundary_max_jerk,
            v.max_abs_delta_q, v.max_jerk, v.max_tracking_error,
            static_cast<unsigned long long>(v.downstream_commands),
            static_cast<unsigned long long>(v.nonfinite_commands));
    }
    return true;
}

// ---------------------------------------------------------------------------
// live：真实时钟 1kHz 控制线程 + 后台推理线程持续供给
// ---------------------------------------------------------------------------
struct LiveResult {
    bool executed{false};
    double seconds{0.0};
    double servo_period_ms{1.0};
    std::uint64_t ticks{0};
    std::uint64_t expected_returns{0};
    std::uint64_t actual_returns{0};
    double valid_ratio{0.0};
    std::uint64_t fail_closed_ticks{0};
    std::uint64_t chunks_inferred{0};
    std::uint64_t chunks_published{0};
    std::uint64_t chunks_accepted{0};
    std::uint64_t chunks_received{0};
    std::uint64_t chunks_rejected_late{0};
    std::uint64_t chunks_rejected_stale{0};
    std::uint64_t chunks_rejected_old{0};
    std::uint64_t chunks_rejected_invalid{0};
    std::uint64_t infer_failures{0};
    std::uint64_t steps_applied{0};
    double first_age_ms{0.0};
    double max_age_ms{0.0};
    double mean_age_ms{0.0};
    std::uint64_t held_ticks{0};
    std::uint64_t last_generation{0};
    double tick_jitter_mean_us{0.0};
    double tick_jitter_p99_us{0.0};
    double tick_jitter_p999_us{0.0};
    double tick_jitter_max_us{0.0};
    double tick_period_min_ms{0.0};
    double tick_period_mean_ms{0.0};
    double tick_period_max_ms{0.0};
    std::vector<double> infer_latency_ms;
    double infer_min_ms{0.0};
    double infer_mean_ms{0.0};
    double infer_p50_ms{0.0};
    double infer_p95_ms{0.0};
    double infer_p99_ms{0.0};
    double infer_max_ms{0.0};
    std::uint64_t downstream_commands{0};
    std::uint64_t nonfinite_commands{0};
    // 实时隔离 / 零分配 / 追踪 / 过渡指标
    int ctrl_cpu{-1};
    int infer_cpu{-1};
    bool pin_attempted{false};
    bool pin_ok{true};
    bool mlock_requested{false};
    bool mlock_ok{false};
    bool jerk_limiter{false};
    std::uint64_t ctrl_guard_allocations{0};
    std::uint64_t ctrl_guard_violations{0};
    std::uint64_t trace_events{0};
    std::uint64_t boundaries{0};
    double boundary_window_ms{0.0};
    double max_abs_delta_q{0.0};
    double boundary_max_abs_delta_q{0.0};
    double max_jerk{0.0};
    double boundary_max_jerk{0.0};
    double max_tracking_error{0.0};
};

bool run_live(IActEngine& engine, const CaseData& c, const Options& o, LiveResult& out,
              std::string& err) {
    out = LiveResult{};
    out.executed = true;
    out.seconds = o.seconds;
    out.servo_period_ms = static_cast<double>(kServoNs) / 1.0e6;
    out.ctrl_cpu = o.ctrl_cpu;
    out.infer_cpu = o.infer_cpu;
    out.mlock_requested = o.mlock;
    out.jerk_limiter = o.jerk_limiter;
    out.boundary_window_ms = static_cast<double>(kBoundaryWindowTicks * kServoNs) / 1.0e6;

#if !defined(__linux__)
    if (o.ctrl_cpu >= 0 || o.infer_cpu >= 0) {
        std::fprintf(stderr, "warning: --ctrl-cpu/--infer-cpu are only supported on Linux; ignored\n");
    }
    if (o.mlock) {
        std::fprintf(stderr, "warning: --mlock is only supported on Linux; ignored\n");
    }
#endif

    // 可选 --mlock：尽力而为；无权限/RLIMIT_MEMLOCK 不足时降级告警，不中断。
#if defined(__linux__)
    if (o.mlock) {
        if (::mlockall(MCL_CURRENT) == 0) {
            out.mlock_ok = true;
        } else {
            std::fprintf(stderr, "warning: --mlock: mlockall(MCL_CURRENT) failed: %s (continuing without mlock)\n",
                         std::strerror(errno));
        }
    }
#endif

    // 预热 1 次（不发布）：把模型首次分配/页表开销移出 live 窗口；live 的延迟只统计真实持续推理。
    {
        ActObs warm = make_obs(c, 0, det_rt::act_now_ns());
        ActActionChunk chunk{};
        if (!engine.infer(warm, chunk)) {
            err = "live warmup inference failed: " + engine.stats().last_error;
            return false;
        }
    }

    // 控制线程绑核：调用 run_live 的线程就是 1kHz 伺服控制线程。
    if (o.ctrl_cpu >= 0) {
        out.pin_attempted = true;
#if defined(__linux__)
        if (!pin_current_thread(o.ctrl_cpu, err)) return false;
#endif
    }
    if (o.infer_cpu >= 0) out.pin_attempted = true;

    // --export-trace 先探测可写性，避免跑完 live 才发现路径不可写。
    const bool trace_on = !o.export_trace.empty();
    if (trace_on) {
        std::ofstream probe(o.export_trace, std::ios::binary | std::ios::trunc);
        if (!probe) {
            err = "cannot open trace output for writing: " + o.export_trace;
            return false;
        }
    }

    ActRtcController rtc;
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> next_frame{1};
    std::vector<double> infer_latencies;
    std::vector<TraceEvent> infer_events;
    std::uint64_t chunks_inferred = 0;
    std::uint64_t chunks_published = 0;
    std::uint64_t infer_failures = 0;
    bool producer_pin_failed = false;
    std::string producer_pin_err;
    std::atomic<bool> producer_ready{false};

    std::thread producer([&]() {
        if (o.infer_cpu >= 0) {
#if defined(__linux__)
            std::string perr;
            if (!pin_current_thread(o.infer_cpu, perr)) {
                producer_pin_failed = true;
                producer_pin_err = perr;
            }
#endif
        }
        producer_ready.store(true, std::memory_order_release);
        if (producer_pin_failed) return;

        ActObs obs = make_obs(c, 0, 0);
        while (!stop.load(std::memory_order_relaxed)) {
            obs.frame_id = next_frame.fetch_add(1, std::memory_order_relaxed);
            obs.capture_ns = det_rt::act_now_ns();
            if (trace_on) {
                infer_events.push_back(TraceEvent{obs.capture_ns, obs.capture_ns, obs.frame_id, 0,
                                                  "obs_capture", current_cpu(), current_pid(), 0, true});
            }
            ActActionChunk chunk{};
            const std::uint64_t t0 = det_rt::act_now_ns();
            const bool ok = engine.infer(obs, chunk);
            const std::uint64_t t1 = det_rt::act_now_ns();
            ++chunks_inferred;
            if (trace_on) {
                infer_events.push_back(
                    TraceEvent{t0, t0, obs.frame_id, 0, "infer_start", current_cpu(), current_pid(), 0, true});
                infer_events.push_back(
                    TraceEvent{t1, t1, obs.frame_id, 0, "infer_end", current_cpu(), current_pid(), 0, ok});
            }
            if (!ok) {
                ++infer_failures;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            ActRtcController::Chunk rc{};
            if (!det_rt::act_chunk_to_rtc(chunk, rc)) {
                ++infer_failures;
                continue;
            }
            rtc.publish(rc);  // 单写者（推理线程）-> 单读者（控制线程），三缓冲无锁
            const std::uint64_t t2 = det_rt::act_now_ns();
            ++chunks_published;
            infer_latencies.push_back(static_cast<double>(t1 - t0) / 1.0e6);
            if (trace_on) {
                infer_events.push_back(TraceEvent{t2, t2, obs.frame_id, rc.generation, "publish", current_cpu(),
                                                  current_pid(), 0, true});
            }
        }
    });

    // 等推理线程完成绑核（若有）再开始计时，避免首拍落在错误核上。
    while (!producer_ready.load(std::memory_order_acquire)) std::this_thread::yield();
    if (producer_pin_failed) {
        stop.store(true, std::memory_order_relaxed);
        producer.join();
        err = "failed to pin inference thread: " + producer_pin_err;
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    const std::uint64_t start_ns = det_rt::act_now_ns();
    const std::uint64_t duration_ns = static_cast<std::uint64_t>(o.seconds * 1.0e9);
    const std::uint64_t end_ns = start_ns + duration_ns;
    // 控制线程循环理论拍数（target < end_ns），预留 16 拍余量覆盖边界取整。
    const std::size_t expected_ticks = static_cast<std::size_t>(duration_ns / kServoNs) + 16;

    // 热路径所有容器在进入循环前一次性 reserve；循环内 push_back 不再触发堆分配。
    std::vector<double> jitter_us;
    std::vector<double> period_ms;
    std::vector<TraceEvent> ctrl_events;
    jitter_us.reserve(expected_ticks);
    period_ms.reserve(expected_ticks);
    if (trace_on) ctrl_events.reserve(expected_ticks * 3);

    std::array<float, det_rt::kActDof> raw_cmd{};
    std::array<float, det_rt::kActDof> cmd{};
    std::array<det_rt::JerkLimiter, det_rt::kActDof> limiters{};
    bool limiter_init = false;
    const det_rt::MotionLimits limits{};
    const double dt_s = static_cast<double>(kServoNs) / 1.0e9;
    MotionMetrics metrics;
    std::uint64_t ticks = 0;
    std::uint64_t downstream = 0;
    std::uint64_t nonfinite = 0;
    std::uint64_t prev_actual = 0;
    std::uint64_t k = 0;
    const std::int32_t ctrl_pid = current_pid();

    // 控制热路径零堆分配验证：thread_local guard 只锁本线程，推理线程的 ORT 分配互不影响。
    det_rt::malloc_guard::reset();
    det_rt::malloc_guard::lock();
    while (true) {
        const std::uint64_t target = start_ns + k * kServoNs;
        if (target >= end_ns) break;
        std::this_thread::sleep_until(start + std::chrono::nanoseconds(static_cast<std::int64_t>(k * kServoNs)));
        const std::uint64_t actual = det_rt::act_now_ns();
        const double jitter = static_cast<double>(static_cast<std::int64_t>(actual) - static_cast<std::int64_t>(target)) / 1.0e3;
        jitter_us.push_back(std::fabs(jitter));
        if (k > 0) period_ms.push_back(static_cast<double>(actual - prev_actual) / 1.0e6);
        prev_actual = actual;
        if (trace_on) {
            ctrl_events.push_back(
                TraceEvent{actual, actual, 0, rtc.generation(), "servo_wake", current_cpu(), ctrl_pid, 1, true});
        }
        const std::uint64_t tick_begin = trace_on ? det_rt::act_now_ns() : 0;
        const bool ok = rtc.tick(actual, kServoNs, 0, raw_cmd);
        const std::uint64_t tick_end = trace_on ? det_rt::act_now_ns() : 0;
        const std::uint64_t generation = rtc.generation();
        bool emitted = ok;
        if (ok) {
            bool finite = true;
            for (float v : raw_cmd) finite = finite && std::isfinite(v);
            if (!finite) {
                ++nonfinite;
                emitted = false;
            }
        }
        if (trace_on) {
            ctrl_events.push_back(
                TraceEvent{tick_begin, tick_end, 0, generation, "rtc_tick", current_cpu(), ctrl_pid, 1, ok});
        }
        if (emitted && o.jerk_limiter) {
            if (!apply_jerk_limiter(limiters, limiter_init, raw_cmd, dt_s, limits, cmd)) {
                ++nonfinite;
                emitted = false;
            }
        } else if (emitted) {
            cmd = raw_cmd;
        }
        if (emitted) {
            ++downstream;
            metrics.update(cmd, raw_cmd, generation, dt_s);
            if (trace_on) {
                ctrl_events.push_back(
                    TraceEvent{tick_end, tick_end, 0, generation, "cmd_emit", current_cpu(), ctrl_pid, 1, true});
            }
        }
        ++ticks;
        ++k;
    }
    det_rt::malloc_guard::unlock();
    out.ctrl_guard_allocations = det_rt::malloc_guard::allocations();
    out.ctrl_guard_violations = det_rt::malloc_guard::violations();

    stop.store(true, std::memory_order_relaxed);
    producer.join();

    const auto& st = rtc.stats();
    out.ticks = ticks;
    out.expected_returns = st.expected_returns;
    out.actual_returns = st.actual_returns;
    out.valid_ratio = st.expected_returns > 0
                          ? static_cast<double>(st.actual_returns) / static_cast<double>(st.expected_returns)
                          : 0.0;
    out.fail_closed_ticks = out.expected_returns >= out.actual_returns ? out.expected_returns - out.actual_returns : 0;
    out.chunks_inferred = chunks_inferred;
    out.chunks_published = chunks_published;
    out.chunks_accepted = st.chunks_accepted;
    out.chunks_received = st.chunks_received;
    out.chunks_rejected_late = st.chunks_rejected_late;
    out.chunks_rejected_stale = st.chunks_rejected_stale;
    out.chunks_rejected_old = st.chunks_rejected_old;
    out.chunks_rejected_invalid = st.chunks_rejected_invalid;
    out.infer_failures = infer_failures;
    out.steps_applied = st.steps_applied;
    out.first_age_ms = static_cast<double>(st.first_age_ns) / 1.0e6;
    out.max_age_ms = static_cast<double>(st.max_age_ns) / 1.0e6;
    out.mean_age_ms = st.actual_returns > 0
                          ? static_cast<double>(st.sum_age_ns) / static_cast<double>(st.actual_returns) / 1.0e6
                          : 0.0;
    out.held_ticks = st.held_ticks;
    out.last_generation = st.last_generation;
    out.tick_jitter_mean_us = mean_of(jitter_us);
    out.tick_jitter_p99_us = percentile(jitter_us, 99.0);
    out.tick_jitter_p999_us = percentile(jitter_us, 99.9);
    out.tick_jitter_max_us = max_of(jitter_us);
    out.tick_period_min_ms = min_of(period_ms);
    out.tick_period_mean_ms = mean_of(period_ms);
    out.tick_period_max_ms = max_of(period_ms);
    out.infer_latency_ms = std::move(infer_latencies);
    out.infer_min_ms = min_of(out.infer_latency_ms);
    out.infer_mean_ms = mean_of(out.infer_latency_ms);
    out.infer_p50_ms = percentile(out.infer_latency_ms, 50.0);
    out.infer_p95_ms = percentile(out.infer_latency_ms, 95.0);
    out.infer_p99_ms = percentile(out.infer_latency_ms, 99.0);
    out.infer_max_ms = max_of(out.infer_latency_ms);
    out.downstream_commands = downstream;
    out.nonfinite_commands = nonfinite;
    out.boundaries = metrics.boundaries;
    out.max_abs_delta_q = metrics.max_abs_delta_q;
    out.boundary_max_abs_delta_q = metrics.boundary_max_abs_delta_q;
    out.max_jerk = metrics.max_jerk;
    out.boundary_max_jerk = metrics.boundary_max_jerk;
    out.max_tracking_error = metrics.max_tracking_error;

    if (trace_on) {
        std::vector<TraceEvent> all;
        all.reserve(infer_events.size() + ctrl_events.size());
        all.insert(all.end(), infer_events.begin(), infer_events.end());
        all.insert(all.end(), ctrl_events.begin(), ctrl_events.end());
        if (!write_trace_ndjson(o.export_trace, all, err)) return false;
        out.trace_events = static_cast<std::uint64_t>(all.size());
    }

    std::printf(
        "LIVE backend=%s seconds=%.3f ticks=%llu expected=%llu actual=%llu valid_ratio=%.6f fail_closed=%llu "
        "chunks_inferred=%llu chunks_published=%llu chunks_accepted=%llu infer_failures=%llu "
        "infer_p50_ms=%.3f infer_p95_ms=%.3f infer_p99_ms=%.3f infer_mean_ms=%.3f "
        "tick_jitter_mean_us=%.3f tick_jitter_p99_us=%.3f tick_jitter_p999_us=%.3f tick_jitter_max_us=%.3f "
        "first_age_ms=%.3f max_age_ms=%.3f mean_age_ms=%.3f held_ticks=%llu downstream=%llu nonfinite=%llu "
        "ctrl_cpu=%d infer_cpu=%d pin_ok=%d mlock=%d jerk_limiter=%d ctrl_guard_alloc=%llu "
        "ctrl_guard_viol=%llu boundaries=%llu boundary_max_abs_delta_q=%.6g boundary_max_jerk=%.6g "
        "max_abs_delta_q=%.6g max_jerk=%.6g max_tracking_error=%.6g trace_events=%llu\n",
        engine.backend(), out.seconds, static_cast<unsigned long long>(out.ticks),
        static_cast<unsigned long long>(out.expected_returns),
        static_cast<unsigned long long>(out.actual_returns), out.valid_ratio,
        static_cast<unsigned long long>(out.fail_closed_ticks),
        static_cast<unsigned long long>(out.chunks_inferred),
        static_cast<unsigned long long>(out.chunks_published),
        static_cast<unsigned long long>(out.chunks_accepted),
        static_cast<unsigned long long>(out.infer_failures), out.infer_p50_ms, out.infer_p95_ms,
        out.infer_p99_ms, out.infer_mean_ms, out.tick_jitter_mean_us, out.tick_jitter_p99_us,
        out.tick_jitter_p999_us, out.tick_jitter_max_us, out.first_age_ms, out.max_age_ms, out.mean_age_ms,
        static_cast<unsigned long long>(out.held_ticks),
        static_cast<unsigned long long>(out.downstream_commands),
        static_cast<unsigned long long>(out.nonfinite_commands), out.ctrl_cpu, out.infer_cpu,
        out.pin_ok ? 1 : 0, out.mlock_ok ? 1 : 0, out.jerk_limiter ? 1 : 0,
        static_cast<unsigned long long>(out.ctrl_guard_allocations),
        static_cast<unsigned long long>(out.ctrl_guard_violations),
        static_cast<unsigned long long>(out.boundaries), out.boundary_max_abs_delta_q,
        out.boundary_max_jerk, out.max_abs_delta_q, out.max_jerk, out.max_tracking_error,
        static_cast<unsigned long long>(out.trace_events));
    if (trace_on) {
        std::printf("TRACE written: %s events=%llu\n", o.export_trace.c_str(),
                    static_cast<unsigned long long>(out.trace_events));
    }
    return true;
}

// ---------------------------------------------------------------------------
// JSON 输出
// ---------------------------------------------------------------------------
void emit_parity(JsonWriter& w, const ParityResult& p) {
    w.key("parity");
    w.begin_object();
    w.key("pass");
    w.boolean(p.pass);
    w.key("tolerance");
    w.num(p.tolerance);
    w.key("cosine_min");
    w.num(p.cosine_min);
    w.key("max_abs");
    w.num(p.max_abs);
    w.key("mean_abs");
    w.num(p.mean_abs);
    w.key("cosine");
    w.num(p.cosine);
    w.key("cases");
    w.begin_array();
    for (const auto& c : p.cases) {
        w.begin_object();
        w.key("name");
        w.str(c.name);
        w.key("max_abs");
        w.num(c.max_abs);
        w.key("mean_abs");
        w.num(c.mean_abs);
        w.key("cosine");
        w.num(c.cosine);
        w.key("finite");
        w.boolean(c.finite);
        w.key("tolerance");
        w.num(p.tolerance);
        w.key("cosine_min");
        w.num(p.cosine_min);
        w.key("pass");
        w.boolean(c.pass);
        w.end_object();
    }
    w.end_array();
    w.end_object();
}

void emit_benchmark(JsonWriter& w, const BenchResult& b, const det_rt::ActEngineStats& st) {
    w.key("benchmark");
    w.begin_object();
    w.key("iterations");
    w.i64(b.iterations);
    w.key("warmup");
    w.i64(b.warmup);
    w.key("load_ms");
    w.num(b.load_ms);
    w.key("first_infer_ms");
    w.num(b.first_infer_ms);
    w.key("forward_mean_ms");
    w.num(b.forward_mean_ms);
    w.key("model_forwards");
    w.u64(st.forwards);
    w.key("latency_ms");
    w.begin_object();
    w.key("min");
    w.num(b.min_ms);
    w.key("mean");
    w.num(b.mean_ms);
    w.key("p50");
    w.num(b.p50_ms);
    w.key("p95");
    w.num(b.p95_ms);
    w.key("p99");
    w.num(b.p99_ms);
    w.key("max");
    w.num(b.max_ms);
    w.end_object();
    w.key("samples_ms");
    w.begin_array();
    for (double v : b.samples_ms) w.num(v);
    w.end_array();
    w.end_object();
}

void emit_timeline(JsonWriter& w, const TimelineResult& t) {
    w.key("timeline");
    w.begin_object();
    w.key("latency_ms");
    w.num(t.latency_ms);
    w.key("latency_source");
    w.str(t.latency_measured ? "measured" : "specified");
    w.key("supply_period_ms");
    w.num(t.supply_period_ms);
    w.key("chunk_span_ms");
    w.num(t.chunk_span_ms);
    w.key("servo_period_ms");
    w.num(t.servo_period_ms);
    w.key("chunks");
    w.i64(t.chunks);
    w.key("ticks");
    w.u64(t.ticks);
    w.key("duration_ms");
    w.num(t.duration_ms);
    w.key("expected_returns");
    w.u64(t.expected_returns);
    w.key("actual_returns");
    w.u64(t.actual_returns);
    w.key("valid_ratio");
    w.num(t.valid_ratio);
    w.key("no_chunk");
    w.u64(t.no_chunk);
    w.key("not_ready");
    w.u64(t.not_ready);
    w.key("expired");
    w.u64(t.expired);
    w.key("chunks_received");
    w.u64(t.chunks_received);
    w.key("chunks_accepted");
    w.u64(t.chunks_accepted);
    w.key("chunks_rejected_late");
    w.u64(t.chunks_rejected_late);
    w.key("chunks_rejected_stale");
    w.u64(t.chunks_rejected_stale);
    w.key("chunks_rejected_old");
    w.u64(t.chunks_rejected_old);
    w.key("chunks_rejected_invalid");
    w.u64(t.chunks_rejected_invalid);
    w.key("steps_applied");
    w.u64(t.steps_applied);
    w.key("first_age_ms");
    w.num(t.first_age_ms);
    w.key("max_age_ms");
    w.num(t.max_age_ms);
    w.key("mean_age_ms");
    w.num(t.mean_age_ms);
    w.key("held_ticks");
    w.u64(t.held_ticks);
    w.key("last_generation");
    w.u64(t.last_generation);
    w.key("last_step");
    w.u64(t.last_step);
    w.key("downstream_commands");
    w.u64(t.downstream_commands);
    w.key("nonfinite_commands");
    w.u64(t.nonfinite_commands);
    w.key("jerk_limiter");
    w.boolean(t.jerk_limiter);
    w.key("boundaries");
    w.u64(t.boundaries);
    w.key("boundary_window_ms");
    w.num(t.boundary_window_ms);
    w.key("max_abs_delta_q");
    w.num(t.max_abs_delta_q);
    w.key("boundary_max_abs_delta_q");
    w.num(t.boundary_max_abs_delta_q);
    w.key("max_jerk");
    w.num(t.max_jerk);
    w.key("boundary_max_jerk");
    w.num(t.boundary_max_jerk);
    w.key("max_tracking_error");
    w.num(t.max_tracking_error);
    w.key("transition_compare");
    w.begin_array();
    for (const TransitionVariant& v : t.transition_compare) {
        w.begin_object();
        w.key("blend");
        w.boolean(v.blend);
        w.key("jerk_limiter");
        w.boolean(v.jerk_limiter);
        w.key("boundaries");
        w.u64(v.boundaries);
        w.key("downstream_commands");
        w.u64(v.downstream_commands);
        w.key("nonfinite_commands");
        w.u64(v.nonfinite_commands);
        w.key("max_abs_delta_q");
        w.num(v.max_abs_delta_q);
        w.key("boundary_max_abs_delta_q");
        w.num(v.boundary_max_abs_delta_q);
        w.key("max_jerk");
        w.num(v.max_jerk);
        w.key("boundary_max_jerk");
        w.num(v.boundary_max_jerk);
        w.key("max_tracking_error");
        w.num(v.max_tracking_error);
        w.end_object();
    }
    w.end_array();
    w.end_object();
}

void emit_live(JsonWriter& w, const LiveResult& l) {
    w.key("live");
    w.begin_object();
    w.key("seconds");
    w.num(l.seconds);
    w.key("servo_period_ms");
    w.num(l.servo_period_ms);
    w.key("ticks");
    w.u64(l.ticks);
    w.key("expected_returns");
    w.u64(l.expected_returns);
    w.key("actual_returns");
    w.u64(l.actual_returns);
    w.key("valid_ratio");
    w.num(l.valid_ratio);
    w.key("fail_closed_ticks");
    w.u64(l.fail_closed_ticks);
    w.key("chunks_inferred");
    w.u64(l.chunks_inferred);
    w.key("chunks_published");
    w.u64(l.chunks_published);
    w.key("chunks_accepted");
    w.u64(l.chunks_accepted);
    w.key("chunks_received");
    w.u64(l.chunks_received);
    w.key("chunks_rejected_late");
    w.u64(l.chunks_rejected_late);
    w.key("chunks_rejected_stale");
    w.u64(l.chunks_rejected_stale);
    w.key("chunks_rejected_old");
    w.u64(l.chunks_rejected_old);
    w.key("chunks_rejected_invalid");
    w.u64(l.chunks_rejected_invalid);
    w.key("infer_failures");
    w.u64(l.infer_failures);
    w.key("steps_applied");
    w.u64(l.steps_applied);
    w.key("first_age_ms");
    w.num(l.first_age_ms);
    w.key("max_age_ms");
    w.num(l.max_age_ms);
    w.key("mean_age_ms");
    w.num(l.mean_age_ms);
    w.key("held_ticks");
    w.u64(l.held_ticks);
    w.key("last_generation");
    w.u64(l.last_generation);
    w.key("tick_jitter_us");
    w.begin_object();
    w.key("mean");
    w.num(l.tick_jitter_mean_us);
    w.key("p99");
    w.num(l.tick_jitter_p99_us);
    w.key("p999");
    w.num(l.tick_jitter_p999_us);
    w.key("max");
    w.num(l.tick_jitter_max_us);
    w.end_object();
    w.key("tick_period_ms");
    w.begin_object();
    w.key("min");
    w.num(l.tick_period_min_ms);
    w.key("mean");
    w.num(l.tick_period_mean_ms);
    w.key("max");
    w.num(l.tick_period_max_ms);
    w.end_object();
    w.key("infer_latency_ms");
    w.begin_object();
    w.key("min");
    w.num(l.infer_min_ms);
    w.key("mean");
    w.num(l.infer_mean_ms);
    w.key("p50");
    w.num(l.infer_p50_ms);
    w.key("p95");
    w.num(l.infer_p95_ms);
    w.key("p99");
    w.num(l.infer_p99_ms);
    w.key("max");
    w.num(l.infer_max_ms);
    w.end_object();
    w.key("infer_samples");
    w.u64(l.infer_latency_ms.size());
    w.key("downstream_commands");
    w.u64(l.downstream_commands);
    w.key("nonfinite_commands");
    w.u64(l.nonfinite_commands);
    w.key("ctrl_cpu");
    w.i64(l.ctrl_cpu);
    w.key("infer_cpu");
    w.i64(l.infer_cpu);
    w.key("pin_attempted");
    w.boolean(l.pin_attempted);
    w.key("pin_ok");
    w.boolean(l.pin_ok);
    w.key("mlock_requested");
    w.boolean(l.mlock_requested);
    w.key("mlock_ok");
    w.boolean(l.mlock_ok);
    w.key("jerk_limiter");
    w.boolean(l.jerk_limiter);
    w.key("ctrl_guard_allocations");
    w.u64(l.ctrl_guard_allocations);
    w.key("ctrl_guard_violations");
    w.u64(l.ctrl_guard_violations);
    w.key("trace_events");
    w.u64(l.trace_events);
    w.key("boundaries");
    w.u64(l.boundaries);
    w.key("boundary_window_ms");
    w.num(l.boundary_window_ms);
    w.key("max_abs_delta_q");
    w.num(l.max_abs_delta_q);
    w.key("boundary_max_abs_delta_q");
    w.num(l.boundary_max_abs_delta_q);
    w.key("max_jerk");
    w.num(l.max_jerk);
    w.key("boundary_max_jerk");
    w.num(l.boundary_max_jerk);
    w.key("max_tracking_error");
    w.num(l.max_tracking_error);
    w.end_object();
}

bool write_json(const std::string& path, const Options& o, const ManifestInfo& minfo, double effective_tolerance,
                const det_rt::ActEngineStats& engine_stats, const ParityResult& parity,
                const BenchResult& bench, const TimelineResult& timeline, const LiveResult& live,
                std::string& err) {
#if defined(DET_RT_HAS_ONNXRUNTIME)
    const bool has_ort = true;
#else
    const bool has_ort = false;
#endif
#if defined(DET_RT_HAS_TENSORRT)
    const bool has_trt = true;
#else
    const bool has_trt = false;
#endif
    JsonWriter w;
    w.begin_object();
    w.key("schema");
    w.str("det-rt-act-runner/1");
    w.key("tool");
    w.str("det_rt_act_runner");
    w.key("backend");
    w.str(o.backend);
    w.key("model");
    w.str(o.backend == "ort" ? o.model : o.engine);
    w.key("fixtures");
    w.str(o.fixtures);
    w.key("case");
    w.str(o.case_name);
    w.key("tolerance");
    w.num(effective_tolerance);
    w.key("cosine_min");
    w.num(minfo.cosine_min);
    w.key("capabilities");
    w.begin_object();
    w.key("ort");
    w.boolean(has_ort);
    w.key("trt");
    w.boolean(has_trt);
    w.end_object();
    w.key("load_ms");
    w.num(engine_stats.load_ms);
    w.key("first_forward_ms");
    w.num(engine_stats.first_forward_ms);
    if (parity.executed) emit_parity(w, parity);
    if (bench.executed) emit_benchmark(w, bench, engine_stats);
    if (timeline.executed) emit_timeline(w, timeline);
    if (live.executed) emit_live(w, live);
    w.end_object();

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open JSON output for writing: " + path;
        return false;
    }
    const std::string text = w.finish();
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) {
        err = "failed while writing JSON output: " + path;
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opts;
    bool help = false;
    const int parse_rc = parse_args(argc, argv, opts, help);
    if (parse_rc != 0) {
        print_usage(stderr);
        return parse_rc;
    }
    if (help) {
        print_usage(stdout);
        return 0;
    }

    // 后端是否编译进本二进制
#if !defined(DET_RT_HAS_ONNXRUNTIME)
    if (opts.backend == "ort") {
        std::fprintf(stderr,
                     "error: this runner was built without the ONNX Runtime backend; rebuild with "
                     "-DDET_RT_ENABLE_ONNXRUNTIME=ON (see build_act.sh)\n");
        return 2;
    }
#endif
#if !defined(DET_RT_HAS_TENSORRT)
    if (opts.backend == "trt") {
        std::fprintf(stderr,
                     "error: this runner was built without the TensorRT backend; rebuild with "
                     "-DDET_RT_ENABLE_TENSORRT=ON on a machine with CUDA + TensorRT 10 (see build_act.sh --trt)\n");
        return 2;
    }
#endif

    std::string err;
    ManifestInfo minfo;
    std::vector<CaseData> cases;
    if (!load_fixtures(opts.fixtures, opts.case_name, minfo, cases, err)) {
        std::fprintf(stderr, "error: fixtures: %s\n", err.c_str());
        return 2;
    }
    const double tolerance = opts.tolerance_set ? opts.tolerance : minfo.tolerance;
    const double cosine_min = minfo.cosine_min;

    std::unique_ptr<IActEngine> engine;
    if (opts.backend == "ort") {
#if defined(DET_RT_HAS_ONNXRUNTIME)
        engine = det_rt::create_ort_act_engine(opts.model, opts.threads, err);
#endif
    } else {
#if defined(DET_RT_HAS_TENSORRT)
        engine = det_rt::create_trt_act_engine(opts.engine, opts.device, err);
#endif
    }
    if (!engine) {
        std::fprintf(stderr, "error: failed to load %s backend artifact '%s': %s\n", opts.backend.c_str(),
                     (opts.backend == "ort" ? opts.model : opts.engine).c_str(), err.c_str());
        return 2;
    }
    std::printf("ACT runner: backend=%s artifact=%s fixtures=%s cases=%zu tolerance=%.6g cosine_min=%.6g load_ms=%.3f\n",
                opts.backend.c_str(), (opts.backend == "ort" ? opts.model : opts.engine).c_str(),
                opts.fixtures.c_str(), cases.size(), tolerance, cosine_min, engine->stats().load_ms);

    ParityResult parity;
    BenchResult bench;
    TimelineResult timeline;
    LiveResult live;
    bool parity_failed = false;

    if (opts.parity) {
        if (!run_parity(*engine, cases, tolerance, cosine_min, parity)) parity_failed = true;
    }
    if (opts.benchmark) {
        if (!run_benchmark(*engine, cases.front(), opts, bench, err)) {
            std::fprintf(stderr, "error: benchmark: %s\n", err.c_str());
            return 2;
        }
    }
    if (opts.timeline) {
        if (!run_timeline(*engine, cases.front(), opts, timeline, err)) {
            std::fprintf(stderr, "error: timeline: %s\n", err.c_str());
            return 2;
        }
    }
    if (opts.live) {
        if (!run_live(*engine, cases.front(), opts, live, err)) {
            std::fprintf(stderr, "error: live: %s\n", err.c_str());
            return 2;
        }
    }

    if (!opts.json_path.empty()) {
        if (!write_json(opts.json_path, opts, minfo, tolerance, engine->stats(), parity, bench, timeline, live,
                        err)) {
            std::fprintf(stderr, "error: json: %s\n", err.c_str());
            return 2;
        }
        std::printf("JSON written: %s\n", opts.json_path.c_str());
    }
    return parity_failed ? 1 : 0;
}
