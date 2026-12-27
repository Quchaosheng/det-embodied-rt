#!/usr/bin/env bash
# 没有 cmake 时的等价构建入口；有 cmake 的机器直接用 CMakeLists.txt。
set -euo pipefail
cd "$(dirname "$0")"

CXX=${CXX:-/usr/bin/clang++}
if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "找不到 $CXX。macOS 自带 clang；Ubuntu 上装：sudo apt-get install -y clang" >&2
    echo "（也可以用 CXX=g++ ./build.sh，但 g++ 的告警集合与 clang 不同，-Werror 可能多报）" >&2
    exit 1
fi
FLAGS=(-std=c++20 -O2 -Wall -Wextra -Werror -Iinclude)

mkdir -p build
"$CXX" "${FLAGS[@]}" -c src/malloc_guard.cpp -o build/malloc_guard.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_bench.cpp -o build/det_rt_bench.o
"$CXX" "${FLAGS[@]}" -c tests/test_core.cpp -o build/test_core.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_demo.cpp -o build/det_rt_demo.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_uma_bench.cpp -o build/det_rt_uma_bench.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_pipeline_demo.cpp -o build/det_rt_pipeline_demo.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_timeline_demo.cpp -o build/det_rt_timeline_demo.o
"$CXX" "${FLAGS[@]}" -c tests/test_act_adapter.cpp -o build/test_act_adapter.o
"$CXX" "${FLAGS[@]}" -c tests/test_skill_runtime.cpp -o build/test_skill_runtime.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_skill_runner.cpp -o build/det_rt_skill_runner.o

"$CXX" build/malloc_guard.o build/test_core.o -o build/test_core -pthread
"$CXX" build/malloc_guard.o build/det_rt_bench.o -o build/det_rt_bench -pthread
"$CXX" build/malloc_guard.o build/det_rt_demo.o -o build/det_rt_demo -pthread
"$CXX" build/malloc_guard.o build/det_rt_uma_bench.o -o build/det_rt_uma_bench -pthread
"$CXX" build/malloc_guard.o build/det_rt_pipeline_demo.o -o build/det_rt_pipeline_demo -pthread
"$CXX" build/malloc_guard.o build/det_rt_timeline_demo.o -o build/det_rt_timeline_demo -pthread
"$CXX" build/test_act_adapter.o -o build/test_act_adapter -pthread
"$CXX" build/test_skill_runtime.o -o build/test_skill_runtime
"$CXX" build/det_rt_skill_runner.o -o build/det_rt_skill_runner

./build/test_core
./build/test_act_adapter
./build/test_skill_runtime
