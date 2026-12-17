#!/usr/bin/env bash
# ACT 运行时一键构建（det_rt_act_runner + det_rt_act_bridge）：
#   - 默认（ORT）：自动下载 ONNX Runtime C++ 1.32.0 到 third_party/（Linux x64/aarch64、macOS arm64/x86_64），
#     配置 build-act-ort，编译 runner/bridge，并用 act-baseline/export/act_aloha_fp32.onnx 跑 --parity。
#   - --trt：用系统 / 指定路径的 CUDA + TensorRT 10 配置 build-act-trt（板端用；本机无卡时预期失败）。
# 零依赖核心 ./build.sh 与 CMake 默认构建不受本脚本影响。
set -euo pipefail
cd "$(dirname "$0")"

SCRIPT_DIR="$(pwd)"
ORT_VERSION="1.32.0"
MODE="ort"
JOBS="$( (nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4) )"
RUN_PARITY=1
CLEAN=0
default_onnx_model() {
    if [ -n "${ACT_BASELINE_DIR:-}" ] && [ -f "${ACT_BASELINE_DIR}/export/act_aloha_fp32.onnx" ]; then
        printf '%s\n' "${ACT_BASELINE_DIR}/export/act_aloha_fp32.onnx"
        return
    fi
    local cand
    for cand in "${SCRIPT_DIR}/../act-baseline/export/act_aloha_fp32.onnx" \
                "${SCRIPT_DIR}/../支撑资料/act-baseline/export/act_aloha_fp32.onnx"; do
        if [ -f "$cand" ]; then
            printf '%s\n' "$cand"
            return
        fi
    done
    printf '%s\n' "${SCRIPT_DIR}/../act-baseline/export/act_aloha_fp32.onnx"
}
ONNX_MODEL="${ONNX_MODEL:-$(default_onnx_model)}"
FIXTURES="${SCRIPT_DIR}/tests/fixtures/act"
ORT_ROOT=""
TRT_ROOT=""
CUDA_ROOT=""
ENGINE_PATH=""
TOLERANCE=""

usage() {
    cat <<'USAGE'
build_act.sh — 构建 det-embodied-rt 的 ACT C++ 运行时（det_rt_act_runner）

用法:
  ./build_act.sh [选项]                 # 默认 ORT 构建（本机 x86 / 板端 aarch64）
  ./build_act.sh --trt [选项]           # TensorRT 构建（板端；需系统 CUDA + TensorRT 10）
  ./build_act.sh --help

选项:
  --backend ort|trt     选择后端；等价于默认 / --trt。
  --trt                 等价于 --backend trt。
  --ort                 等价于 --backend ort。
  --model <onnx>        ORT parity 使用的 ONNX；默认自动找 ../act-baseline 或 ../支撑资料/act-baseline
                        下的 export/act_aloha_fp32.onnx（也可设 ACT_BASELINE_DIR）。
  --fixtures <dir>      fixtures 目录；默认 tests/fixtures/act。
  --engine <engine>     TRT 模式下若给出且存在，构建后用它跑 --parity（fp32 引擎用 --tolerance 1e-3，
                        fp16 引擎建议 --tolerance 5e-2）。
  --tolerance <float>   parity 容差；默认由 manifest 决定（fp32 = 1e-3）。
  --ort-root <dir>      使用已有 ONNX Runtime C++ 根目录（含 include/ 与 lib/），跳过下载。
  --trt-root <dir>      TensorRT 根目录（含 include/ 与 lib/）；默认搜索系统路径。
  --cuda-root <dir>     CUDA Toolkit 根目录（如 /usr/local/cuda）；默认由 CMake 搜索。
  --no-run              只构建，不自动跑 --parity。
  --clean               先删除对应构建目录（build-act-ort / build-act-trt）。
  --jobs <N>            并行编译数；默认 nproc。
  --help, -h            显示本帮助。

构建产物:
  build-act-ort/det_rt_act_runner   （ORT 后端；也可同时含 TRT）
  build-act-ort/det_rt_act_bridge   （常驻推理桥，供仿真闭环按帧调用同一 ACT 运行时）
  build-act-trt/det_rt_act_runner   （TensorRT 后端）
  build-act-ort/act_parity.json     （默认自动跑 parity 时的 JSON 证据）

板端 TensorRT 引擎（在目标板生成，不要在 x86 上为 Orin 生成）:
  trtexec --onnx=../act-baseline/export/act_aloha_fp32.onnx \
          --saveEngine=act_aloha_fp16.engine --fp16
  ./build_act.sh --trt --engine act_aloha_fp16.engine --tolerance 5e-2

退出码: 0 成功；非 0 构建/下载/parity 失败。
USAGE
}

die() { echo "build_act.sh: $*" >&2; exit 1; }
log() { echo "[build_act] $*"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --trt) MODE="trt"; shift ;;
        --ort) MODE="ort"; shift ;;
        --backend)
            [ $# -ge 2 ] || die "--backend 需要一个值 (ort|trt)"
            MODE="$2"; shift 2 ;;
        --model)
            [ $# -ge 2 ] || die "--model 需要一个路径"
            ONNX_MODEL="$2"; shift 2 ;;
        --fixtures)
            [ $# -ge 2 ] || die "--fixtures 需要一个目录"
            FIXTURES="$2"; shift 2 ;;
        --engine)
            [ $# -ge 2 ] || die "--engine 需要一个路径"
            ENGINE_PATH="$2"; shift 2 ;;
        --tolerance)
            [ $# -ge 2 ] || die "--tolerance 需要一个数值"
            TOLERANCE="$2"; shift 2 ;;
        --ort-root)
            [ $# -ge 2 ] || die "--ort-root 需要一个目录"
            ORT_ROOT="$2"; shift 2 ;;
        --trt-root)
            [ $# -ge 2 ] || die "--trt-root 需要一个目录"
            TRT_ROOT="$2"; shift 2 ;;
        --cuda-root)
            [ $# -ge 2 ] || die "--cuda-root 需要一个目录"
            CUDA_ROOT="$2"; shift 2 ;;
        --no-run) RUN_PARITY=0; shift ;;
        --clean) CLEAN=1; shift ;;
        --jobs)
            [ $# -ge 2 ] || die "--jobs 需要一个正整数"
            JOBS="$2"; shift 2 ;;
        *) die "未知参数 '$1'（用 --help 查看用法）" ;;
    esac
done
case "$MODE" in
    ort|trt) ;;
    *) die "--backend 只支持 ort 或 trt，收到 '$MODE'" ;;
esac
case "$JOBS" in
    ''|*[!0-9]*) die "--jobs 必须是正整数" ;;
esac
[ "$JOBS" -ge 1 ] || die "--jobs 必须是正整数"

download_ort() {
    local os arch ort_arch ort_lib url tarball dest_dir
    os="$(uname -s)"
    arch="$(uname -m)"
    case "${os}:${arch}" in
        Linux:x86_64|Linux:amd64) ort_arch="linux-x64"; ort_lib="libonnxruntime.so" ;;
        Linux:aarch64|Linux:arm64) ort_arch="linux-aarch64"; ort_lib="libonnxruntime.so" ;;
        Darwin:arm64|Darwin:aarch64) ort_arch="osx-arm64"; ort_lib="libonnxruntime.dylib" ;;
        Darwin:x86_64) ort_arch="osx-x86_64"; ort_lib="libonnxruntime.dylib" ;;
        *) die "不支持的平台/架构 '${os}/${arch}'（支持 Linux x86_64/aarch64、macOS arm64/x86_64）" ;;
    esac
    dest_dir="${SCRIPT_DIR}/third_party/onnxruntime-${ort_arch}-${ORT_VERSION}"
    if [ -f "${dest_dir}/include/onnxruntime_cxx_api.h" ] && [ -e "${dest_dir}/lib/${ort_lib}" ]; then
        log "复用已下载的 ONNX Runtime: ${dest_dir}"
        ORT_ROOT="$dest_dir"
        return 0
    fi
    mkdir -p "${SCRIPT_DIR}/third_party"
    tarball="${SCRIPT_DIR}/third_party/onnxruntime-${ort_arch}-${ORT_VERSION}.tgz"
    url="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-${ort_arch}-${ORT_VERSION}.tgz"
    log "下载 ONNX Runtime C++ ${ORT_VERSION} (${ort_arch}) -> ${tarball}"
    if command -v curl >/dev/null 2>&1; then
        # 支持断点续传：上次中断后重跑不会从头下载。
        curl -fL --retry 5 --retry-delay 2 -C - -o "${tarball}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        wget -c -O "${tarball}" "${url}"
    else
        die "需要 curl 或 wget 下载 ONNX Runtime；也可以手动下载解压到 third_party/ 后用 --ort-root 指定"
    fi
    tar -xzf "${tarball}" -C "${SCRIPT_DIR}/third_party"
    [ -f "${dest_dir}/include/onnxruntime_cxx_api.h" ] || die "解压后未找到 ${dest_dir}/include/onnxruntime_cxx_api.h"
    [ -e "${dest_dir}/lib/${ort_lib}" ] || die "解压后未找到 ${dest_dir}/lib/${ort_lib}"
    ORT_ROOT="$dest_dir"
}

build_ort() {
    local build_dir="${SCRIPT_DIR}/build-act-ort"
    local ort_dir="$ORT_ROOT"
    if [ -z "$ort_dir" ]; then
        download_ort
        ort_dir="$ORT_ROOT"
    else
        [ -f "${ort_dir}/include/onnxruntime_cxx_api.h" ] || die "--ort-root '${ort_dir}' 缺少 include/onnxruntime_cxx_api.h"
        if [ ! -e "${ort_dir}/lib/libonnxruntime.so" ] && [ ! -e "${ort_dir}/lib/libonnxruntime.dylib" ]; then
            die "--ort-root '${ort_dir}' 缺少 lib/libonnxruntime.so 或 lib/libonnxruntime.dylib"
        fi
        log "使用指定 ONNX Runtime: ${ort_dir}"
    fi
    [ "$CLEAN" = 1 ] && rm -rf "$build_dir"
    log "CMake 配置 build-act-ort (DET_RT_ENABLE_ONNXRUNTIME=ON)"
    cmake -S "$SCRIPT_DIR" -B "$build_dir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DDET_RT_ENABLE_ONNXRUNTIME=ON \
        -DONNXRUNTIME_ROOT="$ort_dir"
    log "编译全部目标（核心 + ACT adapter 测试 + det_rt_act_runner + det_rt_act_bridge）"
    cmake --build "$build_dir" -j "$JOBS"
    local bin="${build_dir}/det_rt_act_runner"
    [ -x "$bin" ] || die "构建完成但未找到 $bin"
    [ -x "${build_dir}/det_rt_act_bridge" ] || die "构建完成但未找到 ${build_dir}/det_rt_act_bridge"
    log "运行 ctest（det_rt_core / det_rt_act_adapter / det_rt_act_cli_help）"
    ctest --test-dir "$build_dir" --output-on-failure
    log "构建成功: $bin"
    if [ "$RUN_PARITY" = 1 ]; then
        if [ ! -f "$ONNX_MODEL" ]; then
            log "SKIP parity：ONNX 不存在: $ONNX_MODEL（用 --model 指定，或先在 act-baseline 导出）"
            return 0
        fi
        if [ ! -f "${FIXTURES}/manifest.json" ]; then
            log "SKIP parity：fixtures 不存在: ${FIXTURES}"
            return 0
        fi
        log "运行 ORT parity: $ONNX_MODEL"
        local tol_args=()
        [ -n "$TOLERANCE" ] && tol_args=(--tolerance "$TOLERANCE")
        "$bin" --backend ort --model "$ONNX_MODEL" --fixtures "$FIXTURES" --parity \
            ${tol_args[@]+"${tol_args[@]}"} --json "${build_dir}/act_parity.json"
        log "parity JSON: ${build_dir}/act_parity.json"
    fi
}

build_trt() {
    local build_dir="${SCRIPT_DIR}/build-act-trt"
    local cmake_extra=()
    if ! command -v nvcc >/dev/null 2>&1 && [ -z "$CUDA_ROOT" ] && [ ! -d /usr/local/cuda ]; then
        echo "build_act.sh: 未检测到 CUDA Toolkit（nvcc 与 /usr/local/cuda 均不可用）。" >&2
        echo "  TensorRT 后端仅能在装有 CUDA + TensorRT 10 的机器/板端（如 Jetson Orin）上编译。" >&2
        echo "  可传 --cuda-root <dir>、--trt-root <dir>；本机无卡时请改用默认 ORT 构建: ./build_act.sh" >&2
        exit 1
    fi
    [ -n "$TRT_ROOT" ] && cmake_extra+=(-DTENSORRT_ROOT="$TRT_ROOT")
    [ -n "$CUDA_ROOT" ] && cmake_extra+=(-DCUDAToolkit_ROOT="$CUDA_ROOT")
    [ "$CLEAN" = 1 ] && rm -rf "$build_dir"
    log "CMake 配置 build-act-trt (DET_RT_ENABLE_TENSORRT=ON)"
    if ! cmake -S "$SCRIPT_DIR" -B "$build_dir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DDET_RT_ENABLE_TENSORRT=ON \
        ${cmake_extra[@]+"${cmake_extra[@]}"}; then
        echo "build_act.sh: TensorRT 配置失败。" >&2
        echo "  检查：TensorRT 10 头文件 (NvInfer.h) 与库 (libnvinfer.so)、CUDA Toolkit (cudart)；" >&2
        echo "  Jetson Orin 上通常已随 JetPack 安装；可用 --trt-root / --cuda-root 指定非标准路径。" >&2
        exit 1
    fi
    log "编译全部目标（核心 + ACT adapter 测试 + det_rt_act_runner）"
    if ! cmake --build "$build_dir" -j "$JOBS"; then
        echo "build_act.sh: TensorRT 构建失败（见上方编译错误）。" >&2
        exit 1
    fi
    local bin="${build_dir}/det_rt_act_runner"
    [ -x "$bin" ] || die "构建完成但未找到 $bin"
    log "运行 ctest（det_rt_core / det_rt_act_adapter / det_rt_act_cli_help）"
    ctest --test-dir "$build_dir" --output-on-failure
    log "构建成功: $bin"
    if [ "$RUN_PARITY" = 1 ] && [ -n "$ENGINE_PATH" ]; then
        [ -f "$ENGINE_PATH" ] || die "--engine 指定的文件不存在: $ENGINE_PATH"
        [ -f "${FIXTURES}/manifest.json" ] || die "fixtures 不存在: ${FIXTURES}"
        local tol_args=()
        [ -n "$TOLERANCE" ] && tol_args=(--tolerance "$TOLERANCE")
        log "运行 TensorRT parity: $ENGINE_PATH"
        "$bin" --backend trt --engine "$ENGINE_PATH" --fixtures "$FIXTURES" --parity \
            ${tol_args[@]+"${tol_args[@]}"} --json "${build_dir}/act_parity.json"
        log "parity JSON: ${build_dir}/act_parity.json"
    else
        log "下一步（板端）: 用 trtexec 生成 .engine 后运行"
        log "  $bin --backend trt --engine <engine> --fixtures ${FIXTURES} --parity --tolerance 1e-3 --json parity.json"
        log "  fp16 引擎用 --tolerance 5e-2 作参考；fp32 引擎保持 1e-3。"
    fi
}

case "$MODE" in
    ort) build_ort ;;
    trt) build_trt ;;
esac
