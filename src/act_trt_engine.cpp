// SPDX-License-Identifier: MIT
// ACT 的 TensorRT 10 后端：加载板端 trtexec 生成的 .engine，按名绑定 image/state/actions，
// 一次性分配设备缓冲 + pinned host + stream，enqueueV3 异步拷贝后同步。
//
// 边界说明：
//   - .engine 与 TensorRT 版本、GPU 架构绑定，必须在目标板（如 Orin）上用 trtexec 生成；
//     在 x86 上编译/运行本后端需要 NVIDIA GPU + 匹配的 TensorRT，本地无卡时不可运行（预期）。
//   - 无 CUDA Graph：观测采集时刻与推理节奏由上层决定，单次 enqueueV3 的 CPU 提交开销
//     相对 ACT 的 20ms/步与 2s/块很小；CUDA Graph 需固定输入地址与捕获/重放生命周期，
//     留作后续优化，不在本轮引入。
//   - 输入/输出形状固定为 image [1,3,480,640]、state [1,14]、actions [1,100,14]，
//     数据类型 float32；形状/张量名不匹配时在加载期报错，不做隐式重排或动态 shape。
//   - host 缓冲为 pinned memory，设备缓冲一次性 cudaMalloc，析构释放；无每帧分配。
#include "det_rt/act_engine.hpp"

#if defined(DET_RT_HAS_TENSORRT)

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace det_rt {
namespace {

constexpr std::size_t kImageBytes = kActImageElems * sizeof(float);
constexpr std::size_t kStateBytes = kActDof * sizeof(float);
constexpr std::size_t kActionsBytes = kActDof * kActHorizon * sizeof(float);

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool cuda_ok(cudaError_t code, const char* what, std::string& err) {
    if (code == cudaSuccess) return true;
    err = std::string("CUDA ") + what + " failed: " + cudaGetErrorString(code);
    return false;
}

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // 只把 ERROR 及以上打到 stderr；WARNING 在板端 trtexec 阶段已可见，避免刷屏。
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "act_trt_engine: %s\n", msg != nullptr ? msg : "");
        }
    }
};

class TrtActEngine final : public ActEngineBase {
public:
    TrtActEngine(const std::string& engine_path, int device_id, std::string& err) {
        std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
        if (!file) {
            err = "cannot open TensorRT engine: " + engine_path;
            return;
        }
        const std::streamoff end = file.tellg();
        if (end <= 0) {
            err = "empty TensorRT engine: " + engine_path;
            return;
        }
        const auto size = static_cast<std::size_t>(end);
        std::vector<char> blob(size);
        file.seekg(0, std::ios::beg);
        if (!file.read(blob.data(), static_cast<std::streamsize>(size))) {
            err = "failed to read TensorRT engine: " + engine_path;
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (!cuda_ok(cudaSetDevice(device_id), "cudaSetDevice", err)) return;

        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (runtime_ == nullptr) {
            err = "nvinfer1::createInferRuntime returned null (TensorRT runtime unavailable)";
            return;
        }
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (engine_ == nullptr) {
            err = "deserializeCudaEngine failed: engine was built for a different TensorRT version or GPU architecture";
            return;
        }
        context_.reset(engine_->createExecutionContext());
        if (context_ == nullptr) {
            err = "ICudaEngine::createExecutionContext returned null";
            return;
        }
        if (!cuda_ok(cudaStreamCreate(&stream_), "cudaStreamCreate", err)) return;
        if (!cuda_ok(cudaMalloc(&image_dev_, kImageBytes), "cudaMalloc(image)", err)) return;
        if (!cuda_ok(cudaMalloc(&state_dev_, kStateBytes), "cudaMalloc(state)", err)) return;
        if (!cuda_ok(cudaMalloc(&actions_dev_, kActionsBytes), "cudaMalloc(actions)", err)) return;
        if (!alloc_pinned(image_host_, kImageBytes, "cudaMallocHost(image)", err)) return;
        if (!alloc_pinned(state_host_, kStateBytes, "cudaMallocHost(state)", err)) return;
        if (!alloc_pinned(actions_host_, kActionsBytes, "cudaMallocHost(actions)", err)) return;

        if (!bind_tensors(err)) return;

        set_load_ms(ms_since(t0));
        mark_ready();
    }

    ~TrtActEngine() override {
        // 先销毁执行上下文/引擎，再释放缓冲与 stream（引擎析构可能仍持有设备内存）。
        context_.reset();
        engine_.reset();
        runtime_.reset();
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        if (image_dev_ != nullptr) {
            cudaFree(image_dev_);
            image_dev_ = nullptr;
        }
        if (state_dev_ != nullptr) {
            cudaFree(state_dev_);
            state_dev_ = nullptr;
        }
        if (actions_dev_ != nullptr) {
            cudaFree(actions_dev_);
            actions_dev_ = nullptr;
        }
        if (image_host_ != nullptr) {
            cudaFreeHost(image_host_);
            image_host_ = nullptr;
        }
        if (state_host_ != nullptr) {
            cudaFreeHost(state_host_);
            state_host_ = nullptr;
        }
        if (actions_host_ != nullptr) {
            cudaFreeHost(actions_host_);
            actions_host_ = nullptr;
        }
    }

    const char* backend() const noexcept override { return "trt"; }

protected:
    bool forward_normalized(const float* image_nchw, const float* state_norm, float* actions_norm,
                            std::string& err) override {
        if (context_ == nullptr || stream_ == nullptr || image_dev_ == nullptr || state_dev_ == nullptr ||
            actions_dev_ == nullptr || image_host_ == nullptr || state_host_ == nullptr ||
            actions_host_ == nullptr) {
            err = "TensorRT buffers are not initialized";
            return false;
        }
        if (image_nchw == nullptr || state_norm == nullptr || actions_norm == nullptr) {
            err = "null buffer passed to TensorRT forward";
            return false;
        }
        std::memcpy(image_host_, image_nchw, kImageBytes);
        std::memcpy(state_host_, state_norm, kStateBytes);

        if (!cuda_ok(cudaMemcpyAsync(image_dev_, image_host_, kImageBytes, cudaMemcpyHostToDevice, stream_),
                     "cudaMemcpyAsync(image)", err)) {
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(state_dev_, state_host_, kStateBytes, cudaMemcpyHostToDevice, stream_),
                     "cudaMemcpyAsync(state)", err)) {
            return false;
        }
        if (!context_->enqueueV3(stream_)) {
            err = "IExecutionContext::enqueueV3 returned false";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(actions_host_, actions_dev_, kActionsBytes, cudaMemcpyDeviceToHost, stream_),
                     "cudaMemcpyAsync(actions)", err)) {
            return false;
        }
        if (!cuda_ok(cudaStreamSynchronize(stream_), "cudaStreamSynchronize", err)) return false;
        std::memcpy(actions_norm, actions_host_, kActionsBytes);
        return true;
    }

private:
    static bool dims_match(const char* name, const nvinfer1::Dims& dims, const std::vector<int64_t>& want,
                           std::string& err) {
        if (static_cast<std::size_t>(dims.nbDims) != want.size()) {
            err = std::string("tensor ") + name + " rank mismatch: got " + std::to_string(dims.nbDims) +
                  ", want " + std::to_string(want.size());
            return false;
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (static_cast<int64_t>(dims.d[i]) != want[i]) {
                err = std::string("tensor ") + name + " shape mismatch at dim " + std::to_string(i) +
                      ": got " + std::to_string(static_cast<int64_t>(dims.d[i])) + ", want " +
                      std::to_string(want[i]) + " (fixed shapes required)";
                return false;
            }
        }
        return true;
    }

    static bool alloc_pinned(float*& target, std::size_t bytes, const char* what, std::string& err) {
        void* raw = nullptr;
        if (!cuda_ok(cudaMallocHost(&raw, bytes), what, err)) return false;
        target = static_cast<float*>(raw);
        return true;
    }

    bool check_io(const char* name, nvinfer1::TensorIOMode expected_mode,
                  const std::vector<int64_t>& want_shape, std::string& err) const {
        const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        if (mode != expected_mode) {
            err = std::string("tensor ") + name + (expected_mode == nvinfer1::TensorIOMode::kINPUT
                                                       ? " must be an input"
                                                       : " must be an output");
            return false;
        }
        const nvinfer1::DataType dtype = engine_->getTensorDataType(name);
        if (dtype != nvinfer1::DataType::kFLOAT) {
            err = std::string("tensor ") + name + " must be float32 (kFLOAT)";
            return false;
        }
        return dims_match(name, engine_->getTensorShape(name), want_shape, err);
    }

    bool bind_tensors(std::string& err) {
        const std::vector<int64_t> image_shape = {1, 3, 480, 640};
        const std::vector<int64_t> state_shape = {1, 14};
        const std::vector<int64_t> actions_shape = {1, 100, 14};
        bool have_image = false;
        bool have_state = false;
        bool have_actions = false;
        const int32_t count = engine_->getNbIOTensors();
        for (int32_t i = 0; i < count; ++i) {
            const char* name = engine_->getIOTensorName(i);
            if (name == nullptr) {
                err = "engine returned a null tensor name";
                return false;
            }
            const std::string tensor_name(name);
            if (tensor_name == "image") {
                if (!check_io("image", nvinfer1::TensorIOMode::kINPUT, image_shape, err)) return false;
                have_image = true;
            } else if (tensor_name == "state") {
                if (!check_io("state", nvinfer1::TensorIOMode::kINPUT, state_shape, err)) return false;
                have_state = true;
            } else if (tensor_name == "actions") {
                if (!check_io("actions", nvinfer1::TensorIOMode::kOUTPUT, actions_shape, err)) return false;
                have_actions = true;
            } else {
                err = "unexpected tensor in TensorRT engine: " + tensor_name +
                      " (expected only image, state, actions)";
                return false;
            }
        }
        if (!have_image || !have_state || !have_actions) {
            err = "TensorRT engine must contain tensors image, state (inputs) and actions (output)";
            return false;
        }
        if (!context_->setTensorAddress("image", image_dev_) ||
            !context_->setTensorAddress("state", state_dev_) ||
            !context_->setTensorAddress("actions", actions_dev_)) {
            err = "IExecutionContext::setTensorAddress failed for image/state/actions";
            return false;
        }
        return true;
    }

    TrtLogger logger_{};  // 必须先于 runtime_ 构造、后于 runtime_ 析构
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    cudaStream_t stream_{nullptr};
    void* image_dev_{nullptr};
    void* state_dev_{nullptr};
    void* actions_dev_{nullptr};
    float* image_host_{nullptr};
    float* state_host_{nullptr};
    float* actions_host_{nullptr};
};

}  // namespace

std::unique_ptr<IActEngine> create_trt_act_engine(const std::string& engine_path, int device_id,
                                                  std::string& err) {
    err.clear();
    try {
        auto engine = std::make_unique<TrtActEngine>(engine_path, device_id, err);
        if (!engine->healthy()) return nullptr;
        return engine;
    } catch (const std::exception& e) {
        err = std::string("TensorRT engine init exception: ") + e.what();
        return nullptr;
    }
}

}  // namespace det_rt

#endif  // DET_RT_HAS_TENSORRT
