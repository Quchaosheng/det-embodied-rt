// SPDX-License-Identifier: MIT
// 注意：本文件不在默认构建里，需要在 Linux + CUDA + TensorRT 10 上单独编译（见同目录 README）。
// 作用：把 det-embodied-rt 的引擎层（IEngine）接到真的 TensorRT engine 上。
// 本机（macOS）没有 TensorRT 头文件，这份实现没有编译验证过。
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "det_rt/engine.hpp"

namespace det_rt {

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "[trt] %s\n", msg);
    }
};

std::size_t volume(const nvinfer1::Dims& dims) {
    std::size_t v = 1;
    for (int i = 0; i < dims.nbDims; ++i) v *= static_cast<std::size_t>(dims.d[i]);
    return v;
}

std::vector<char> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

// 单输入（视觉张量）→ 单输出（动作块）的固定形状引擎。
// 生命周期：构造期把 engine 反序列化、显存一次性切好、tensor 地址绑死；
// infer() 里只做 H2D → enqueueV3 → D2H，不再分配任何东西。
class TensorRtEngine final : public IEngine {
public:
    TensorRtEngine(const std::string& engine_path, std::size_t arena_bytes)
        : arena_bytes_(arena_bytes) {
        const std::vector<char> blob = read_file(engine_path);
        if (blob.empty()) throw std::runtime_error("TensorRtEngine: engine 文件读不到");

        runtime_ = nvinfer1::createInferRuntime(logger_);
        if (runtime_ == nullptr) throw std::runtime_error("createInferRuntime failed");
        engine_ = runtime_->deserializeCudaEngine(blob.data(), blob.size());
        if (engine_ == nullptr) {
            throw std::runtime_error("deserializeCudaEngine failed（多半是 TensorRT 版本与生成端不一致）");
        }
        context_ = engine_->createExecutionContext();
        if (context_ == nullptr) throw std::runtime_error("createExecutionContext failed");

        // 一次性显存：所有输入/输出张量都从这里切，锁死后不再 cudaMalloc。
        if (cudaMalloc(&arena_, arena_bytes_) != cudaSuccess) throw std::runtime_error("cudaMalloc arena failed");

        for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name = engine_->getIOTensorName(i);
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            const std::size_t bytes = volume(dims) * sizeof(float);
            void* dev = bump(bytes, 256);
            if (dev == nullptr) throw std::runtime_error("arena 不够放下所有张量");
            context_->setTensorAddress(name, dev);  // 绑死，infer() 不再改
            if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
                input_name_ = name;
                input_elems_ = volume(dims);
            } else {
                output_name_ = name;
                output_elems_ = volume(dims);
            }
        }
        if (input_name_.empty() || output_name_.empty()) throw std::runtime_error("engine 必须有 1 个输入 1 个输出");

        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_in_), input_elems_ * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            throw std::runtime_error("cudaHostAlloc input failed");
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_out_), output_elems_ * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            throw std::runtime_error("cudaHostAlloc output failed");
        }
    }

    ~TensorRtEngine() override {
        if (host_in_ != nullptr) cudaFreeHost(host_in_);
        if (host_out_ != nullptr) cudaFreeHost(host_out_);
        if (stream_ != nullptr) cudaStreamDestroy(stream_);
        if (arena_ != nullptr) cudaFree(arena_);
        if (context_ != nullptr) context_->destroy();
        if (engine_ != nullptr) engine_->destroy();
        if (runtime_ != nullptr) runtime_->destroy();
    }

    TensorRtEngine(const TensorRtEngine&) = delete;
    TensorRtEngine& operator=(const TensorRtEngine&) = delete;

    bool infer(const ObsFrame& obs, ActionChunkOut& out) noexcept override {
        const std::uint64_t start = now_ns();

        // 真实实现里这里是 dma-buf 直映或 pinned 环形缓冲；示例先把观测摊平成输入张量。
        for (std::size_t i = 0; i < input_elems_; ++i) {
            host_in_[i] = obs.camera_means[i % obs.camera_means.size()];
        }

        void* dev_in = context_->getTensorAddress(input_name_.c_str());
        void* dev_out = context_->getTensorAddress(output_name_.c_str());
        if (dev_in == nullptr || dev_out == nullptr) return false;

        if (cudaMemcpyAsync(dev_in, host_in_, input_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess) {
            return false;
        }
        if (!context_->enqueueV3(stream_)) return false;
        if (cudaMemcpyAsync(host_out_, dev_out, output_elems_ * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

        out.generation = obs.frame_id + 1;
        out.infer_start_ns = start;
        out.ready_ns = now_ns();
        const std::size_t n = output_elems_ < kActionDof * kActionHorizon ? output_elems_ : kActionDof * kActionHorizon;
        for (std::size_t i = 0; i < n; ++i) {
            out.q[i / kActionDof][i % kActionDof] = host_out_[i];
        }
        return true;
    }

    std::size_t arena_used() const noexcept { return arena_cursor_; }

private:
    static std::uint64_t now_ns() noexcept {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count());
    }

    void* bump(std::size_t bytes, std::size_t alignment) noexcept {
        const std::size_t start = (arena_cursor_ + alignment - 1) & ~(alignment - 1);
        if (start + bytes > arena_bytes_) return nullptr;
        arena_cursor_ = start + bytes;
        return static_cast<char*>(arena_) + start;
    }

    TrtLogger logger_{};
    nvinfer1::IRuntime* runtime_{nullptr};
    nvinfer1::ICudaEngine* engine_{nullptr};
    nvinfer1::IExecutionContext* context_{nullptr};
    cudaStream_t stream_{nullptr};
    void* arena_{nullptr};
    std::size_t arena_bytes_{0};
    std::size_t arena_cursor_{0};
    std::string input_name_{};
    std::string output_name_{};
    std::size_t input_elems_{0};
    std::size_t output_elems_{0};
    float* host_in_{nullptr};
    float* host_out_{nullptr};
};

}  // namespace det_rt
