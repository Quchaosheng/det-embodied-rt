#!/usr/bin/env bash
# 没有 cmake 时的等价构建入口；有 cmake 的机器直接用 CMakeLists.txt。
set -euo pipefail
cd "$(dirname "$0")"

CXX=${CXX:-/usr/bin/clang++}
FLAGS=(-std=c++20 -O2 -Wall -Wextra -Werror -Iinclude)

mkdir -p build
"$CXX" "${FLAGS[@]}" -c src/malloc_guard.cpp -o build/malloc_guard.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_bench.cpp -o build/det_rt_bench.o
"$CXX" "${FLAGS[@]}" -c tests/test_core.cpp -o build/test_core.o
"$CXX" "${FLAGS[@]}" -c src/det_rt_demo.cpp -o build/det_rt_demo.o

"$CXX" build/malloc_guard.o build/test_core.o -o build/test_core -pthread
"$CXX" build/malloc_guard.o build/det_rt_bench.o -o build/det_rt_bench -pthread
"$CXX" build/malloc_guard.o build/det_rt_demo.o -o build/det_rt_demo -pthread

./build/test_core
