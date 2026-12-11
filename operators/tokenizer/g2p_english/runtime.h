// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

#include <onnxruntime_c_api.h>

namespace ort_extensions::english_g2p {

class InferenceError : public std::runtime_error {
 public:
  InferenceError(OrtErrorCode code, const char* message) : std::runtime_error(message), code_(code) {}
  OrtErrorCode Code() const { return code_; }

 private:
  OrtErrorCode code_;
};

template <typename T>
using OrtHandle = std::unique_ptr<T, void(ORT_API_CALL*)(T*)>;

class Runtime {
 public:
  explicit Runtime(const OrtApi& api);
  void Check(OrtStatus* status) const;
  const OrtApi& Api() const { return api_; }
  const OrtEnv* Environment() const { return environment_.get(); }
  const OrtMemoryInfo* Memory() const { return memory_.get(); }
  OrtAllocator* Allocator() const { return allocator_; }

 private:
  const OrtApi& api_;
  OrtHandle<OrtEnv> environment_;
  OrtHandle<OrtMemoryInfo> memory_;
  OrtAllocator* allocator_ = nullptr;
};

class Tensor {
 public:
  Tensor(const Runtime& runtime, OrtValue* value) : runtime_(runtime), value_(value, runtime.Api().ReleaseValue) {}
  Tensor(const Runtime& runtime, void* data, size_t bytes, const std::vector<int64_t>& shape,
         ONNXTensorElementDataType type);
  const OrtValue* Get() const { return value_.get(); }
  std::vector<int64_t> Shape() const;
  template <typename T>
  T* Data() const {
    void* data = nullptr;
    runtime_.Check(runtime_.Api().GetTensorMutableData(value_.get(), &data));
    return static_cast<T*>(data);
  }

 private:
  const Runtime& runtime_;
  OrtHandle<OrtValue> value_;
};

class Session {
 public:
  Session(const Runtime& runtime, const std::filesystem::path& path);
  void CheckSignature(const std::vector<const char*>& inputs, const std::vector<ONNXTensorElementDataType>& types,
                      const std::vector<std::vector<int64_t>>& shapes, const char* output,
                      const std::vector<int64_t>& output_shape) const;
  Tensor Run(const std::vector<const char*>& names, const std::vector<const OrtValue*>& inputs,
             const char* output) const;

 private:
  void CheckTensor(bool input, size_t index, const char* name, ONNXTensorElementDataType type,
                   const std::vector<int64_t>& shape) const;
  const Runtime& runtime_;
  OrtHandle<OrtSession> session_;
};

}  // namespace ort_extensions::english_g2p
