cmake_minimum_required(VERSION 3.20)
project(det_embodied_rt VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DET_RT_ENABLE_CUDA "编译 CUDA Green Contexts SM 切片路径（需要 CUDA 12.4+ 与 NVIDIA 设备）" OFF)
option(DET_RT_ENABLE_TENSORRT "编译 TensorRT IGpuAllocator 适配器与 ACT TensorRT 后端（需要 TensorRT 10）" OFF)
option(DET_RT_ENABLE_ONNXRUNTIME "编译 ACT 的 ONNX Runtime 后端与 det_rt_act_runner（需要 ORT C++ 1.32.0；默认 OFF，不影响零依赖核心）" OFF)
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-1.32.0" CACHE PATH "ONNX Runtime C++ 根目录（含 include/ 与 lib/）")
set(TENSORRT_ROOT "" CACHE PATH "TensorRT 根目录（含 include/ 与 lib/；为空则用系统路径）")

add_library(det_rt_core INTERFACE)
target_include_directories(det_rt_core INTERFACE include)

add_library(det_rt_malloc_guard STATIC src/malloc_guard.cpp)
target_link_libraries(det_rt_malloc_guard PRIVATE det_rt_core)

if(DET_RT_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(det_rt_core INTERFACE DET_RT_HAS_CUDA=1)
  target_link_libraries(det_rt_core INTERFACE CUDA::cuda_driver)
endif()

if(DET_RT_ENABLE_TENSORRT)
  find_package(CUDAToolkit REQUIRED)
  if(TENSORRT_ROOT)
    find_library(TENSORRT_LIBRARY nvinfer
                 PATHS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64"
                 NO_DEFAULT_PATH REQUIRED)
  else()
    find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
  endif()
  target_compile_definitions(det_rt_core INTERFACE DET_RT_HAS_TENSORRT=1)
  target_link_libraries(det_rt_core INTERFACE CUDA::cudart ${TENSORRT_LIBRARY})
endif()

enable_testing()

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(test_core PRIVATE -Wall -Wextra -Werror)
add_test(NAME det_rt_core COMMAND test_core)

add_executable(det_rt_bench src/det_rt_bench.cpp)
target_link_libraries(det_rt_bench PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(det_rt_bench PRIVATE -Wall -Wextra -Werror)

add_executable(det_rt_demo src/det_rt_demo.cpp)
target_link_libraries(det_rt_demo PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(det_rt_demo PRIVATE -Wall -Wextra -Werror)

add_executable(det_rt_pipeline_demo src/det_rt_pipeline_demo.cpp)
target_link_libraries(det_rt_pipeline_demo PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(det_rt_pipeline_demo PRIVATE -Wall -Wextra -Werror)

add_executable(det_rt_uma_bench src/det_rt_uma_bench.cpp)
target_link_libraries(det_rt_uma_bench PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(det_rt_uma_bench PRIVATE -Wall -Wextra -Werror)

add_executable(det_rt_timeline_demo src/det_rt_timeline_demo.cpp)
target_link_libraries(det_rt_timeline_demo PRIVATE det_rt_core det_rt_malloc_guard pthread)
target_compile_options(det_rt_timeline_demo PRIVATE -Wall -Wextra -Werror)

# ---------------------------------------------------------------------------
# ACT 运行时（可选）：det_rt_act_runner + ORT / TensorRT 后端
# 默认 OFF；只有显式打开 DET_RT_ENABLE_ONNXRUNTIME 或 DET_RT_ENABLE_TENSORRT 时才构建，
# 不影响上面的零依赖核心目标与默认 ./build.sh 行为。
# ---------------------------------------------------------------------------
if(DET_RT_ENABLE_ONNXRUNTIME OR DET_RT_ENABLE_TENSORRT)
  add_executable(det_rt_act_runner src/det_rt_act_runner.cpp)
  # 常驻推理桥：同一套 ActEngineBase，供 Python 仿真闭环按帧请求（stdin/stdout 二进制协议）。
  add_executable(det_rt_act_bridge src/act_runtime_bridge.cpp)
  foreach(act_target det_rt_act_runner det_rt_act_bridge)
    target_link_libraries(${act_target} PRIVATE det_rt_core det_rt_malloc_guard pthread)
    target_compile_options(${act_target} PRIVATE -Wall -Wextra -Werror)
    target_include_directories(${act_target} PRIVATE include)
  endforeach()

  if(DET_RT_ENABLE_ONNXRUNTIME)
    if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
      message(FATAL_ERROR
        "ONNX Runtime C++ 头文件未找到：${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h。"
        "请运行 ./build_act.sh（自动下载 ORT 1.32.0 到 third_party/），或用 -DONNXRUNTIME_ROOT=<dir> 指定。")
    endif()
    find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
                 PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    foreach(act_target det_rt_act_runner det_rt_act_bridge)
      target_sources(${act_target} PRIVATE src/act_ort_engine.cpp)
      target_compile_definitions(${act_target} PRIVATE DET_RT_HAS_ONNXRUNTIME=1)
      target_include_directories(${act_target} PRIVATE "${ONNXRUNTIME_ROOT}/include")
      target_link_libraries(${act_target} PRIVATE "${ONNXRUNTIME_LIBRARY}")
      set_target_properties(${act_target} PROPERTIES
                            BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
                            INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib")
    endforeach()
  endif()

  if(DET_RT_ENABLE_TENSORRT)
    if(TENSORRT_ROOT)
      find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATHS "${TENSORRT_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    else()
      find_path(TENSORRT_INCLUDE_DIR NvInfer.h REQUIRED)
    endif()
    foreach(act_target det_rt_act_runner det_rt_act_bridge)
      target_sources(${act_target} PRIVATE src/act_trt_engine.cpp)
      target_compile_definitions(${act_target} PRIVATE DET_RT_HAS_TENSORRT=1)
      target_include_directories(${act_target} PRIVATE "${TENSORRT_INCLUDE_DIR}")
    endforeach()
    # CUDA::cudart 与 nvinfer 已由 det_rt_core 的 INTERFACE 链接传入。
  endif()

  add_test(NAME det_rt_act_cli_help COMMAND det_rt_act_runner --help)
  add_test(NAME det_rt_act_bridge_help COMMAND det_rt_act_bridge --help)
endif()

# ACT Model Adapter 单测零第三方依赖：默认构建/CI 也跑（不加载 ONNX/ORT/TRT）。
add_executable(test_act_adapter tests/test_act_adapter.cpp)
target_link_libraries(test_act_adapter PRIVATE det_rt_core pthread)
target_compile_options(test_act_adapter PRIVATE -Wall -Wextra -Werror)
add_test(NAME det_rt_act_adapter COMMAND test_act_adapter)

# 跨环境（CUA/RUA）技能执行运行时单测：header-only、零第三方依赖、确定性 fake backend，默认构建/CI 也跑。
add_executable(test_skill_runtime tests/test_skill_runtime.cpp)
target_link_libraries(test_skill_runtime PRIVATE det_rt_core)
target_compile_options(test_skill_runtime PRIVATE -Wall -Wextra -Werror)
add_test(NAME det_rt_skill_runtime COMMAND test_skill_runtime)

# SkillRuntime 的行协议可执行入口：供 Workbench 前端后端用真实 C++ 运行时执行 CUA/RUA 请求。
add_executable(det_rt_skill_runner src/det_rt_skill_runner.cpp)
target_link_libraries(det_rt_skill_runner PRIVATE det_rt_core)
target_compile_options(det_rt_skill_runner PRIVATE -Wall -Wextra -Werror)
add_test(NAME det_rt_skill_runner_help COMMAND det_rt_skill_runner --help)
