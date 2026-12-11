// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "runtime.h"

#include <string>

namespace ort_extensions::english_g2p {
namespace {

std::vector<int64_t> Dimensions(const Runtime& runtime, const OrtTensorTypeAndShapeInfo* info) {
  size_t count = 0;
  runtime.Check(runtime.Api().GetDimensionsCount(info, &count));
  std::vector<int64_t> shape(count);
  runtime.Check(runtime.Api().GetDimensions(info, shape.data(), count));
  return shape;
}

}  // namespace

Runtime::Runtime(const OrtApi& api)
    : api_(api), environment_(nullptr, api.ReleaseEnv), memory_(nullptr, api.ReleaseMemoryInfo) {
  OrtEnv* environment = nullptr;
  Check(api.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "EnglishG2P", &environment));
  environment_.reset(environment);
  OrtMemoryInfo* memory = nullptr;
  Check(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
  memory_.reset(memory);
  Check(api.GetAllocatorWithDefaultOptions(&allocator_));
}

void Runtime::Check(OrtStatus* status) const {
  if (!status) return;
  OrtHandle<OrtStatus> owner(status, api_.ReleaseStatus);
  throw InferenceError(api_.GetErrorCode(status), api_.GetErrorMessage(status));
}

Tensor::Tensor(const Runtime& runtime, void* data, size_t bytes, const std::vector<int64_t>& shape,
               ONNXTensorElementDataType type)
    : runtime_(runtime), value_(nullptr, runtime.Api().ReleaseValue) {
  OrtValue* value = nullptr;
  runtime.Check(runtime.Api().CreateTensorWithDataAsOrtValue(runtime.Memory(), data, bytes, shape.data(), shape.size(),
                                                             type, &value));
  value_.reset(value);
}

std::vector<int64_t> Tensor::Shape() const {
  OrtTensorTypeAndShapeInfo* info = nullptr;
  runtime_.Check(runtime_.Api().GetTensorTypeAndShape(value_.get(), &info));
  OrtHandle<OrtTensorTypeAndShapeInfo> owner(info, runtime_.Api().ReleaseTensorTypeAndShapeInfo);
  return Dimensions(runtime_, info);
}

Session::Session(const Runtime& runtime, const std::filesystem::path& path)
    : runtime_(runtime), session_(nullptr, runtime.Api().ReleaseSession) {
  const auto& api = runtime.Api();
  OrtSessionOptions* raw_options = nullptr;
  runtime.Check(api.CreateSessionOptions(&raw_options));
  OrtHandle<OrtSessionOptions> options(raw_options, api.ReleaseSessionOptions);
  runtime.Check(api.SetIntraOpNumThreads(options.get(), 1));
  runtime.Check(api.SetInterOpNumThreads(options.get(), 1));
  OrtSession* session = nullptr;
  runtime.Check(api.CreateSession(runtime.Environment(), path.c_str(), options.get(), &session));
  session_.reset(session);
}

void Session::CheckTensor(bool input, size_t index, const char* name, ONNXTensorElementDataType type,
                          const std::vector<int64_t>& expected) const {
  const auto& api = runtime_.Api();
  char* raw_name = nullptr;
  runtime_.Check(input ? api.SessionGetInputName(session_.get(), index, runtime_.Allocator(), &raw_name)
                       : api.SessionGetOutputName(session_.get(), index, runtime_.Allocator(), &raw_name));
  auto free_name = [&](char* value) { runtime_.Allocator()->Free(runtime_.Allocator(), value); };
  std::unique_ptr<char, decltype(free_name)> actual_name(raw_name, free_name);
  OrtTypeInfo* raw_info = nullptr;
  runtime_.Check(input ? api.SessionGetInputTypeInfo(session_.get(), index, &raw_info)
                       : api.SessionGetOutputTypeInfo(session_.get(), index, &raw_info));
  OrtHandle<OrtTypeInfo> info(raw_info, api.ReleaseTypeInfo);
  const OrtTensorTypeAndShapeInfo* tensor = nullptr;
  runtime_.Check(api.CastTypeInfoToTensorInfo(info.get(), &tensor));
  if (!tensor) throw std::invalid_argument("English G2P: model input/output is not a tensor");
  ONNXTensorElementDataType actual_type;
  runtime_.Check(api.GetTensorElementType(tensor, &actual_type));
  const auto shape = Dimensions(runtime_, tensor);
  bool compatible = shape.size() == expected.size();
  for (size_t i = 0; compatible && i < shape.size(); ++i) {
    compatible = expected[i] < 0 || shape[i] < 0 || shape[i] == expected[i];
  }
  if (std::string(actual_name.get()) != name || actual_type != type || !compatible) {
    throw std::invalid_argument(std::string("English G2P: incompatible model tensor ") + name);
  }
}

void Session::CheckSignature(const std::vector<const char*>& inputs,
                             const std::vector<ONNXTensorElementDataType>& types,
                             const std::vector<std::vector<int64_t>>& shapes, const char* output,
                             const std::vector<int64_t>& output_shape) const {
  size_t input_count = 0, output_count = 0;
  runtime_.Check(runtime_.Api().SessionGetInputCount(session_.get(), &input_count));
  runtime_.Check(runtime_.Api().SessionGetOutputCount(session_.get(), &output_count));
  if (input_count != inputs.size() || output_count != 1) {
    throw std::invalid_argument("English G2P: incompatible model signature");
  }
  for (size_t i = 0; i < inputs.size(); ++i) CheckTensor(true, i, inputs[i], types.at(i), shapes.at(i));
  CheckTensor(false, 0, output, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output_shape);
}

Tensor Session::Run(const std::vector<const char*>& names, const std::vector<const OrtValue*>& inputs,
                    const char* output) const {
  if (names.size() != inputs.size()) throw std::logic_error("English G2P: mismatched model inputs");
  OrtValue* value = nullptr;
  auto* status =
      runtime_.Api().Run(session_.get(), nullptr, names.data(), inputs.data(), inputs.size(), &output, 1, &value);
  Tensor result(runtime_, value);
  runtime_.Check(status);
  if (!value) throw std::runtime_error("English G2P: inference returned no tensor");
  return result;
}

}  // namespace ort_extensions::english_g2p
