cmake_minimum_required(VERSION 3.20)
project(det_embodied_rt VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DET_RT_ENABLE_CUDA "编译 CUDA Green Contexts SM 切片路径（需要 CUDA 12.4+ 与 NVIDIA 设备）" OFF)
option(DET_RT_ENABLE_TENSORRT "编译 TensorRT IGpuAllocator 适配器（需要 TensorRT 10）" OFF)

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
  find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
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
