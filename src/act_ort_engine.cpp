// SPDX-License-Identifier: MIT
// ACT 的 ONNX Runtime C++ 后端（CPU provider）。
// 模型契约：输入 image float32 [1,3,480,640]（已归一化 NCHW）、state float32 [1,14]（已归一化）；
// 输出 actions float32 [1,100,14]（归一化）。预处理/反归一化在 ActEngineBase 中完成。
#include "det_rt/act_engine.hpp"

#if defined(DET_RT_HAS_ONNXRUNTIME)

#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace det_rt {
namespace {

using SteadyClock = std::chrono::steady_clock;

double ms_since(SteadyClock::time_point t0) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

bool expect_shape(const std::vector<int64_t>& got, const std::vector<int64_t>& want, const char* what,
                  std::string& err) {
    if (got != want) {
        err = std::string(what) + " shape mismatch: got " + shape_to_string(got) + ", want " +
              shape_to_string(want);
        return false;
    }
    return true;
}

// 校验一个张量：形状必须固定且与契约一致，元素类型必须是 float32。
bool check_tensor(const Ort::TypeInfo& type_info, const std::vector<int64_t>& want, const char* what,
                  std::string& err) {
    const auto info = type_info.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        err = std::string(what) + " must be float32 (ONNX element type " +
              std::to_string(static_cast<int>(info.GetElementType())) + ")";
        return false;
    }
    return expect_shape(info.GetShape(), want, what, err);
}

class OrtActEngine final : public ActEngineBase {
public:
    OrtActEngine(const std::string& model_path, int intra_op_threads, std::string& err)
        : env_(ORT_LOGGING_LEVEL_ERROR, "det_rt_act_ort"),
          memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        try {
            // 关闭 1DS 遥测（无网络/无持久化设备 ID 时它会在 stderr 打 W 级告警，干扰板端日志）。
            env_.DisableTelemetryEvents();
            Ort::SessionOptions options;
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            options.SetInterOpNumThreads(1);
            if (intra_op_threads > 0) options.SetIntraOpNumThreads(intra_op_threads);

            const auto t0 = SteadyClock::now();
            session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), options);

            if (session_->GetInputCount() != 2 || session_->GetOutputCount() != 1) {
                err = "ONNX model must have exactly 2 inputs (image, state) and 1 output (actions); got " +
                      std::to_string(session_->GetInputCount()) + " inputs and " +
                      std::to_string(session_->GetOutputCount()) + " outputs";
                return;
            }

            Ort::AllocatorWithDefaultOptions allocator;
            input_names_.clear();
            for (std::size_t i = 0; i < session_->GetInputCount(); ++i) {
                auto name = session_->GetInputNameAllocated(i, allocator);
                input_names_.emplace_back(name.get());
            }
            std::string output_name;
            {
                auto name = session_->GetOutputNameAllocated(0, allocator);
                output_name = name.get();
            }

            const bool any_order = input_names_.size() == 2 &&
                                   ((input_names_[0] == "image" && input_names_[1] == "state") ||
                                    (input_names_[0] == "state" && input_names_[1] == "image"));
            if (!any_order) {
                err = "ONNX inputs must be named image and state (either order); got [" +
                      (input_names_.size() > 0 ? input_names_[0] : std::string()) + ", " +
                      (input_names_.size() > 1 ? input_names_[1] : std::string()) + "]";
                return;
            }
            if (output_name != "actions") {
                err = "ONNX output must be named actions; got " + output_name;
                return;
            }

            const std::vector<int64_t> image_shape = {1, 3, 480, 640};
            const std::vector<int64_t> state_shape = {1, 14};
            const std::vector<int64_t> actions_shape = {1, 100, 14};
            const std::size_t image_idx = input_names_[0] == "image" ? 0 : 1;
            const std::size_t state_idx = 1 - image_idx;
            if (!check_tensor(session_->GetInputTypeInfo(image_idx), image_shape, "input image", err)) return;
            if (!check_tensor(session_->GetInputTypeInfo(state_idx), state_shape, "input state", err)) return;
            if (!check_tensor(session_->GetOutputTypeInfo(0), actions_shape, "output actions", err)) return;

            // Run() 的输入名按模型实际顺序传入（image/state 的先后不影响绑定）。
            run_input_names_[0] = input_names_[0].c_str();
            run_input_names_[1] = input_names_[1].c_str();
            run_output_names_[0] = "actions";

            set_load_ms(ms_since(t0));
            mark_ready();
        } catch (const Ort::Exception& e) {
            err = std::string("ONNX Runtime error: ") + e.what();
        } catch (const std::exception& e) {
            err = std::string("ONNX Runtime init exception: ") + e.what();
        }
    }

    const char* backend() const noexcept override { return "ort"; }

    ~OrtActEngine() override {
        // 先释放 Session，再销毁 Env（成员逆序析构：session_ 在 env_ 之后声明）。
        session_.reset();
    }

protected:
    bool forward_normalized(const float* image_nchw, const float* state_norm, float* actions_norm,
                            std::string& err) override {
        if (session_ == nullptr) {
            err = "ORT session is not initialized";
            return false;
        }
        if (image_nchw == nullptr || state_norm == nullptr || actions_norm == nullptr) {
            err = "null buffer passed to ORT forward";
            return false;
        }
        try {
            const std::array<int64_t, 4> image_shape = {1, 3, 480, 640};
            const std::array<int64_t, 2> state_shape = {1, 14};
            const char* const input_names[2] = {run_input_names_[0], run_input_names_[1]};
            const char* const output_names[1] = {run_output_names_[0]};

            const bool image_first = input_names_[0] == "image";
            std::vector<Ort::Value> inputs;
            inputs.reserve(2);
            if (image_first) {
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memory_info_, const_cast<float*>(image_nchw), kActImageElems, image_shape.data(),
                    image_shape.size()));
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memory_info_, const_cast<float*>(state_norm), kActDof, state_shape.data(),
                    state_shape.size()));
            } else {
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memory_info_, const_cast<float*>(state_norm), kActDof, state_shape.data(),
                    state_shape.size()));
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memory_info_, const_cast<float*>(image_nchw), kActImageElems, image_shape.data(),
                    image_shape.size()));
            }

            auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                         output_names, 1);
            if (outputs.size() != 1 || !outputs[0].IsTensor()) {
                err = "ORT run returned unexpected output";
                return false;
            }
            const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
            const auto out_shape = out_info.GetShape();
            if (out_shape.size() != 3 || out_shape[0] != 1 || out_shape[1] != 100 || out_shape[2] != 14) {
                err = "ORT output shape mismatch: got " + shape_to_string(out_shape) + ", want [1,100,14]";
                return false;
            }
            std::memcpy(actions_norm, outputs[0].GetTensorData<float>(),
                        kActDof * kActHorizon * sizeof(float));
            return true;
        } catch (const Ort::Exception& e) {
            err = std::string("ORT run error: ") + e.what();
            return false;
        } catch (const std::exception& e) {
            err = std::string("ORT run exception: ") + e.what();
            return false;
        }
    }

private:
    Ort::Env env_;  // 必须先于 session_ 构造、后于 session_ 析构
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_;  // 模型实际输入顺序
    const char* run_input_names_[2] = {nullptr, nullptr};
    const char* run_output_names_[1] = {nullptr};
};

}  // namespace

std::unique_ptr<IActEngine> create_ort_act_engine(const std::string& model_path,
                                                  int intra_op_threads, std::string& err) {
    err.clear();
    try {
        auto engine = std::make_unique<OrtActEngine>(model_path, intra_op_threads, err);
        if (!engine->healthy()) return nullptr;
        return engine;
    } catch (const std::exception& e) {
        err = std::string("ORT engine init exception: ") + e.what();
        return nullptr;
    }
}

}  // namespace det_rt

#endif  // DET_RT_HAS_ONNXRUNTIME
