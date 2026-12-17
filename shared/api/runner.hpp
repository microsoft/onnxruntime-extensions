// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <list>
#include <tuple>
#include <string>
#include <vector>
#include <memory>
#include <variant>
#include <type_traits>
#include <unordered_map>

#include "nlohmann/json.hpp"
#include "op_def_struct.h"
#include "c_api_utils.hpp"

namespace ort_extensions {

using json = nlohmann::json;
using TensorPtr = std::unique_ptr<ortc::TensorBase>;
using TensorArgs = std::vector<ortc::TensorBase*>;

class KernelDef {
 public:
  KernelDef() = default;
  virtual ~KernelDef() = default;
  virtual OrtxStatus Init(std::string_view attr) { return {}; }  // no need to be initialized for a kernel function
  virtual int64_t GetOutputCount() const = 0;
  virtual TensorArgs AllocateOutput(ortc::IAllocator* allocator) const = 0;
  virtual OrtxStatus Invoke(TensorArgs& inputs, TensorArgs& output) const = 0;

  template <typename... Args>
  using tuple_function_args = std::tuple<typename std::remove_reference<Args>::type*...>;

  template <typename A>
  struct TensorElementType {
    static constexpr bool is_tensor = false;
  };

  template <typename X>
  struct TensorElementType<ortc::Tensor<X>> {
    using ValueType = X;
    static constexpr bool is_tensor = true;
    static ONNXTensorElementDataType OrtType() { return ortc::GetOrtDType<X>(); }
  };

  template <typename T>
  static constexpr bool IsInputArg() {
    return std::is_const_v<std::remove_reference_t<T>>;
  }

  template <typename... Args>
  static constexpr size_t ExpectedInputCount() {
    return (size_t{0} + ... + (IsInputArg<Args>() ? size_t{1} : size_t{0}));
  }

  template <typename... Args>
  static constexpr size_t ExpectedOutputCount() {
    return sizeof...(Args) - ExpectedInputCount<Args...>();
  }

  template <typename... Args>
  static constexpr bool AreInputsBeforeOutputs() {
    bool seen_output = false;
    bool valid = true;
    ((IsInputArg<Args>() ? (valid = valid && !seen_output) : (seen_output = true)), ...);
    return valid;
  }

  template <typename T>
  static bool IsTensorArgCompatible(const TensorArgs& tensors, size_t n) {
    using A = std::remove_cv_t<std::remove_reference_t<T>>;
    if (tensors[n] == nullptr) {
      return false;
    }
    if constexpr (TensorElementType<A>::is_tensor) {
      return ortc::IsTensorOfType<typename TensorElementType<A>::ValueType>(*tensors[n]);
    } else if constexpr (std::is_same_v<A, ortc::TensorBase>) {
      return true;
    } else {
      constexpr bool always_false = !std::is_same_v<A, A>;
      static_assert(always_false, "Unsupported kernel argument type.");
      return false;
    }
  }

  // Validates separate input/output counts and exact C++ tensor specializations before downcasting.
  template <typename... Args>
  static OrtxStatus ValidateTensorArgs(const TensorArgs& inputs, const TensorArgs& outputs, TensorArgs& all_args) {
    static_assert(AreInputsBeforeOutputs<Args...>(), "Kernel input (const) arguments must precede output arguments.");
    if (inputs.size() != ExpectedInputCount<Args...>() || outputs.size() != ExpectedOutputCount<Args...>()) {
      return {kOrtxErrorInvalidArgument, "Mismatched input or output tensor count for the kernel arguments."};
    }
    all_args.clear();
    all_args.reserve(inputs.size() + outputs.size());
    all_args.insert(all_args.end(), inputs.begin(), inputs.end());
    all_args.insert(all_args.end(), outputs.begin(), outputs.end());

    size_t n = 0;
    if (!(IsTensorArgCompatible<Args>(all_args, n++) && ...)) {
      return {kOrtxErrorInvalidArgument, "Tensor element type does not match the kernel argument type."};
    }
    return {};
  }

  template <typename T>
  static std::tuple<T> CastOutputImpl(TensorArgs::iterator tensor) {
    return std::make_tuple(static_cast<T>(*tensor));
  }

  template <typename... Args>
  static int64_t CountOutputArgs() {
    return static_cast<int64_t>(ExpectedOutputCount<Args...>());
  }

  template <typename T>
  static typename std::enable_if<std::is_const<T>::value, ortc::TensorBase*>::type AllocateTensor(
      ortc::IAllocator* allocator) {
    return nullptr;
  }

  template <typename T>
  static typename std::enable_if<!std::is_const<T>::value, ortc::TensorBase*>::type AllocateTensor(
      ortc::IAllocator* allocator) {
    if constexpr (std::is_constructible_v<T, ortc::IAllocator*>) {
      return std::make_unique<T>(allocator).release();
    } else {
      (void)allocator;
      return std::make_unique<T>().release();
    }
  }

  template <typename... Args>
  static auto AllocateTuple(ortc::IAllocator* allocator, std::tuple<Args...>*) {
    return std::make_tuple(AllocateTensor<Args>(allocator)...);
  }

  template <typename... Args>
  static std::vector<ortc::TensorBase*> AllocateOutput(ortc::IAllocator* allocator) {
    using tuple_no_ref = std::tuple<typename std::remove_reference<Args>::type...>;
    auto result = AllocateTuple(allocator, (tuple_no_ref*)0);
    return std::apply(
        [](auto&&... elems) { return std::vector<ortc::TensorBase*>{std::forward<decltype(elems)>(elems)...}; },
        std::move(result));
  }

  static auto CastOutputAllType(TensorArgs::iterator tensor) { return std::make_tuple(); }

  template <typename T, typename... Args>
  static auto CastOutputAllType(TensorArgs::iterator tensor, T& arg, Args&... args) {
    return std::tuple_cat(CastOutputImpl<T>(tensor), CastOutputAllType(tensor + 1, args...));
  }

  template <typename... Args>
  static auto CastTensors(TensorArgs& tensors) {
    tuple_function_args<Args...> args{};
    return std::apply([&tensors](auto&... args) { return CastOutputAllType(tensors.begin(), args...); }, args);
  }
};

template <typename... Args>
class KernelFunction : public KernelDef {
 public:
  KernelFunction(OrtxStatus (*body)(Args...)) : body_(body) {};
  virtual ~KernelFunction() = default;

  int64_t GetOutputCount() const override { return CountOutputArgs<Args...>(); }

  TensorArgs AllocateOutput(ortc::IAllocator* allocator) const override {
    auto tensors = KernelDef::AllocateOutput<Args...>(allocator);
    TensorArgs all_args;
    for (auto& tensor : tensors) {
      if (tensor != nullptr) {
        all_args.push_back(tensor);
      }
    }

    return all_args;
  }

  OrtxStatus Invoke(TensorArgs& inputs, TensorArgs& outputs) const override {
    TensorArgs all_args;
    auto status = ValidateTensorArgs<Args...>(inputs, outputs, all_args);
    if (!status.IsOk()) {
      return status;
    }
    auto args_tuple = std::tuple_cat(CastTensors<Args...>(all_args));
    return std::apply([this](auto&&... args) { return this->Compute(std::forward<decltype(*args)>(*args)...); },
                      std::move(args_tuple));
  }

 private:
  std::function<OrtxStatus(Args...)> body_;

  OrtxStatus Compute(Args... args) const { return body_(std::forward<Args>(args)...); }
};

template <typename T, typename... Args>
class KernelStruct : public KernelDef {
 public:
  KernelStruct(OrtxStatus (T::*body)(Args...)) : body_(body) {};
  virtual ~KernelStruct() = default;

  int64_t GetOutputCount() const override { return CountOutputArgs<Args...>(); }

  TensorArgs AllocateOutput(ortc::IAllocator* allocator) const override {
    auto tensors = KernelDef::AllocateOutput<Args...>(allocator);
    TensorArgs all_args;
    for (auto& tensor : tensors) {
      if (tensor != nullptr) {
        all_args.push_back(tensor);
      }
    }

    return all_args;
  }

  OrtxStatus Init(std::string_view attr_str) override {
    instance_ = std::make_unique<T>();

    AttrDict attr_dict;
    if (attr_str.empty()) {
      return instance_->Init(attr_dict);
    }

    auto attr = json::parse(attr_str, nullptr, false);
    if (attr.is_discarded()) {
      return {kOrtxErrorCorruptData, "Failed to parse JSON for kernel attributes."};
    }
    attr_dict.reserve(attr.size());
    for (auto& [key, value] : attr.items()) {
      if (value.is_string()) {
        attr_dict[key] = value.template get<std::string>();
      } else if (value.is_number_integer() || value.is_number_unsigned()) {
        attr_dict[key] = value.template get<int64_t>();
      } else if (value.is_number_float()) {
        attr_dict[key] = value.template get<double>();
      } else if (value.is_array() && value.size() > 0) {
        // The element type comes from every element, not just the first, so e.g. [0, -0.5, 255.9]
        // isn't truncated to integers and a non-number after a number doesn't throw.
        auto all_of = [&value](auto pred) { return std::all_of(value.begin(), value.end(), pred); };
        if (all_of([](const json& elem) { return elem.is_number_integer(); })) {
          attr_dict[key] = value.template get<std::vector<int64_t>>();
        } else if (all_of([](const json& elem) { return elem.is_number(); })) {
          attr_dict[key] = value.template get<std::vector<double>>();
        } else if (all_of([](const json& elem) { return elem.is_string(); })) {
          attr_dict[key] = value.template get<std::vector<std::string>>();
        } else {
          return {kOrtxErrorCorruptData, "Unsupported mix types in attribute value."};
        }

      } else {
        return {kOrtxErrorCorruptData, "Invalid attribute type."};
      }
    }

    return instance_->Init(attr_dict);
  }

  OrtxStatus Invoke(TensorArgs& inputs, TensorArgs& outputs) const override {
    if (instance_ == nullptr) {
      return {kOrtxErrorInternal, "Kernel instance is not initialized."};
    }
    TensorArgs all_args;
    auto status = ValidateTensorArgs<Args...>(inputs, outputs, all_args);
    if (!status.IsOk()) {
      return status;
    }
    auto args_tuple = std::tuple_cat(CastTensors<Args...>(all_args));
    return std::apply(
        [this](auto&&... args) { return (instance_.get()->*body_)(std::forward<decltype(*args)>(*args)...); },
        std::move(args_tuple));
  }

 private:
  OrtxStatus (T::*body_)(Args...){};
  std::unique_ptr<T> instance_;
};

template <typename... Args>
std::unique_ptr<KernelDef> CreateKernelInstance(OrtxStatus (*body)(Args...)) {
  return std::make_unique<KernelFunction<Args...>>(body);
}

template <typename T, typename... Args>
std::unique_ptr<KernelDef> CreateKernelInstance(OrtxStatus (T::*method)(Args...)) {
  return std::make_unique<KernelStruct<T, Args...>>(method);
}

template <typename T, typename... Args>
std::unique_ptr<KernelDef> CreateKernelInstance(OrtxStatus (T::*method)(Args...) const) {
  return std::make_unique<KernelStruct<T, Args...>>(reinterpret_cast<OrtxStatus (T::*)(Args...)>(method));
}

class TensorLookupTable {
 public:
  using TensorBase = ortc::TensorBase;
  TensorLookupTable() = default;
  ~TensorLookupTable() = default;

  void AddTensorRef(std::string_view name) { tensor_map_.insert({std::string(name), nullptr}); }

  void AddTensor(std::string_view name, std::unique_ptr<TensorBase>&& tensor) {
    auto it = tensor_map_.find(std::string(name));
    if (it == tensor_map_.end()) {
      tensor_map_.emplace(std::string(name), std::move(tensor));
    } else {
      it->second = std::move(tensor);
    }
  }

  ortc::TensorBase* GetTensor(const std::string& name) const {
    auto iter = tensor_map_.find(name);
    if (iter == tensor_map_.end()) {
      return nullptr;
    }

    return iter->second.get();
  }

  bool IsReferenced(const std::string& name) const { return tensor_map_.find(name) != tensor_map_.end(); }

  TensorPtr ReleaseTensor(const std::string& name) {
    if (auto it = tensor_map_.find(name); it != tensor_map_.end()) {
      auto ptr = std::move(it->second);
      tensor_map_.erase(it);
      return ptr;
    }

    return {};
  }

  void Reset() {
    for (auto& [name, tensor] : tensor_map_) {
      tensor.reset();
    }
  }

 private:
  std::unordered_map<std::string, std::unique_ptr<ortc::TensorBase>> tensor_map_;
};

class Operation {
 public:
  using KernelRegistry = std::unordered_map<std::string_view, std::function<std::unique_ptr<KernelDef>()>>;
  Operation(const KernelRegistry& registry) { kernel_registry_ = &registry; };

  OrtxStatus Init(std::string_view op_def) {
    // parse the op_def by json
    auto full_json = json::parse(op_def);
    if (!full_json.is_object()) {
      return {kOrtxErrorInvalidArgument, "[Operation]: failed to parse op_def."};
    }

    auto op_json = full_json.at("operation");

    auto op_name = op_json.at("name").get<std::string>();
    if (op_name.empty()) {
      return {kOrtxErrorInvalidArgument, "[Operation]: name field is missing."};
    }

    auto op_type = op_json.at("type").get<std::string>();
    if (op_type.empty()) {
      return {kOrtxErrorInvalidArgument, "[Operation]: type field is missing."};
    }

    auto kernel_iter = kernel_registry_->find(op_type);
    if (kernel_iter == kernel_registry_->end()) {
      return {kOrtxErrorInvalidArgument, "[Operation]: type is not supported."};
    }

    op_name_ = op_name;
    kernel_ = kernel_iter->second();

    auto inputs_iter = op_json.find("inputs");
    if (inputs_iter != op_json.end()) {
      inputs_spec_.clear();
      for (auto& input : *inputs_iter) {
        auto name = input.get<std::string>();
        inputs_spec_.push_back(std::move(name));
      }
    }

    std::string attr_str;
    if (op_json.contains("attrs")) {
      auto attrs = op_json.at("attrs");
      attr_str = attrs.dump();
    }

    return kernel_->Init(attr_str);
  }

  virtual ~Operation() {}

  OrtxStatus Apply(std::vector<ortc::TensorBase*>& inputs, std::vector<ortc::TensorBase*>& outputs) const {
    return kernel_->Invoke(inputs, outputs);
  }

  std::vector<TensorPtr> AllocateOutputs(ortc::IAllocator* allocator) const {
    auto tensors = kernel_->AllocateOutput(allocator);
    std::vector<TensorPtr> outputs;
    for (auto& tensor : tensors) {
      outputs.push_back(std::unique_ptr<ortc::TensorBase>(tensor));
    }

    // for (size_t i = 0; i < tensors.size(); ++i) {
    //   std::string name = op_name_ + ":" + std::to_string(i);
    //   if (tensor_lookup_table_->GetTensor(name) != nullptr) {
    //     tensor_lookup_table_->AddTensor(name, outputs[i]);
    //   }
    // }

    return outputs;
  }

  auto& GetOpName() const { return op_name_; }
  int64_t GetOutputCount() const { return kernel_->GetOutputCount(); }
  auto& GetInputSpec() const { return inputs_spec_; }

 private:
  const KernelRegistry* kernel_registry_;

  std::string op_name_;
  std::unique_ptr<KernelDef> kernel_;
  std::vector<std::string> inputs_spec_{":*"};
};

class ExecutionPlan {
 public:
  ExecutionPlan() = default;
  OrtxStatus Init(const json& plan, const Operation::KernelRegistry& kernel_registry) {
    for (auto mod_iter = plan.begin(); mod_iter != plan.end(); ++mod_iter) {
      auto op = std::make_unique<Operation>(kernel_registry);
      auto status = op->Init(mod_iter->dump());
      if (!status.IsOk()) {
        return status;
      }

      operations_.push_back(std::move(op));
    }

    return {};
  }

  OrtxStatus PrepareInput(const Operation& op, std::vector<TensorPtr>& ts_output, TensorArgs& ts_inputs,
                          TensorLookupTable& ts_lookup_table) const {
    ts_inputs.clear();

    auto& input_spec = op.GetInputSpec();
    for (auto& spec : input_spec) {
      if (spec == ":*") {
        for (auto& out : ts_output) {
          ts_inputs.push_back(out.get());
        }
        continue;
      } else if (spec[0] == ':' && spec.size() > 1) {
        size_t num = std::strtoul(spec.c_str() + 1, nullptr, 10);
        if (num >= ts_output.size()) {
          return {kOrtxErrorInvalidArgument, "Invalid input index."};
        }
        ts_inputs.push_back(ts_output[num].get());
      } else if (auto ts = ts_lookup_table.GetTensor(spec); ts != nullptr) {
        ts_inputs.push_back(ts);
      } else {
        return {kOrtxErrorInvalidArgument, "Input tensor is unknown: " + spec};
      }
    }

    return {};
  }

  OrtxStatus Execute(ortc::IAllocator* allocator, TensorArgs& input, TensorLookupTable& ts_lookup_table) const {
    if (operations_.empty()) {
      return {kOrtxErrorInvalidArgument, "Execution plan has no operations."};
    }
    for (auto& op : operations_) {
      // add tensor references
      auto spec = op->GetInputSpec();
      for (auto& name : spec) {
        if (!name.empty() && name[0] != ':') {
          ts_lookup_table.AddTensorRef(name);
        }
      }
    }

    TensorArgs ts_input{input.begin(), input.end()};
    // Add the outputs of the last operation to the tensor lookup table
    auto& last_op = operations_.back();
    for (int64_t i = 0; i < last_op->GetOutputCount(); ++i) {
      std::string name = last_op->GetOpName() + ":" + std::to_string(i);
      ts_lookup_table.AddTensorRef(name);
    }

    std::vector<TensorPtr> ts_disposables;
    // sequentially apply the operations
    for (size_t n = 0; n < operations_.size(); ++n) {
      auto& op = operations_[n];
      auto ts_output = op->AllocateOutputs(allocator);
      TensorArgs out_ptrs;
      out_ptrs.reserve(ts_output.size());
      std::transform(ts_output.begin(), ts_output.end(), std::back_inserter(out_ptrs),
                     [](auto& ts) { return ts.get(); });
      auto status = op->Apply(ts_input, out_ptrs);

      for (auto& ts : ts_disposables) {
        ts.reset();
      }
      ts_disposables.clear();

      if (status.IsOk()) {
        if (n < operations_.size() - 1) {
          status = PrepareInput(*operations_[n + 1], ts_output, ts_input, ts_lookup_table);
        }

        for (size_t i = 0; i < ts_output.size(); i++) {
          auto& out_tensor = ts_output[i];
          std::string tensor_name = op->GetOpName() + ":" + std::to_string(i);
          if (ts_lookup_table.IsReferenced(tensor_name)) {
            ts_lookup_table.AddTensor(tensor_name, std::move(out_tensor));
          } else {
            ts_disposables.push_back(std::move(out_tensor));
          }
        }
      }

      if (!status.IsOk()) {
        return status;
      }
    }

    for (auto& ts : ts_disposables) {
      ts.reset();
    }

    return {};
  }

  TensorArgs RetrieveOutput(TensorLookupTable& ts_lookup_table) const {
    std::vector<ortc::TensorBase*> outputs;
    auto& last_op = operations_.back();
    for (int64_t i = 0; i < last_op->GetOutputCount(); ++i) {
      std::string name = last_op->GetOpName() + ":" + std::to_string(i);
      auto ts = ts_lookup_table.ReleaseTensor(name);
      if (ts != nullptr) {
        outputs.push_back(ts.release());
      }
    }

    return outputs;
  }

  std::vector<TensorPtr> AllocateOutputs(ortc::IAllocator* allocator) const {
    auto& last_op = operations_.back();
    return last_op->AllocateOutputs(allocator);
  }

 private:
  std::vector<std::unique_ptr<Operation>> operations_;
};

class OrtxRunner {
 public:
  OrtxRunner(const ExecutionPlan& plan) : allocator_(&CppAllocator::Instance()), plan_(plan) {}

  OrtxStatus Run(std::vector<TensorArgs>& input_seq, std::vector<TensorArgs>& output_seq) {
    for (size_t i = 0; i < input_seq.size(); ++i) {
      auto& input = *(input_seq.begin() + i);
      auto status = plan_.Execute(allocator_, input, tensor_lookup_table_);
      if (!status.IsOk()) {
        return status;
      }

      output_seq.push_back(plan_.RetrieveOutput(tensor_lookup_table_));
    }

    return {};
  }

  void Release() { tensor_lookup_table_.Reset(); }

  ortc::IAllocator* GetAllocator() const { return allocator_; }

  static bool IsGreaterShape(const std::vector<int64_t>& lhs, const std::vector<int64_t>& rhs) {
    if (lhs.size() != rhs.size()) {
      return lhs.size() > rhs.size();
    }

    for (size_t i = 0; i < lhs.size(); ++i) {
      if (lhs[i] != rhs[i]) {
        return lhs[i] > rhs[i];
      }
    }

    return false;
  }

  static void CopyOrPadTensor(const std::vector<int64_t>::const_iterator dest_shape_begin,
                              const std::vector<int64_t>::const_iterator dest_shape_end,
                              const std::vector<int64_t>::const_iterator src_shape_begin,
                              const std::vector<int64_t>::const_iterator src_shape_end, std::byte* dest,
                              const std::byte* src, size_t element_size) {
    // no broadcasting here
    assert(dest_shape_begin != dest_shape_end && src_shape_begin != src_shape_end);
    assert(dest_shape_end - dest_shape_begin == src_shape_end - src_shape_begin);

    if ((dest_shape_begin + 1) == dest_shape_end) {
      const size_t copy_bytes = element_size * static_cast<size_t>(*src_shape_begin);
      if (copy_bytes > 0 && src != nullptr) {
        std::memcpy(dest, src, copy_bytes);
      }
      if (*dest_shape_begin > *src_shape_begin) {
        const size_t pad_bytes = static_cast<size_t>(*dest_shape_begin - *src_shape_begin) * element_size;
        if (pad_bytes > 0) {
          std::memset(dest + copy_bytes, 0, pad_bytes);
        }
      }
      return;
    }

    size_t dest_chunk_size = 1;
    size_t src_chunk_size = 1;
    for (auto iter = dest_shape_begin + 1; iter != dest_shape_end; ++iter) {
      dest_chunk_size *= static_cast<size_t>(*iter);
    }

    for (auto iter = src_shape_begin + 1; iter != src_shape_end; ++iter) {
      src_chunk_size *= static_cast<size_t>(*iter);
    }

    for (int64_t i = 0; i < *dest_shape_begin; ++i) {
      const size_t dest_offset = static_cast<size_t>(i) * dest_chunk_size * element_size;
      if (i < *src_shape_begin) {
        const size_t src_offset = static_cast<size_t>(i) * src_chunk_size * element_size;
        if (dest_chunk_size == src_chunk_size) {
          const size_t chunk_bytes = dest_chunk_size * element_size;
          if (chunk_bytes > 0 && src != nullptr) {
            std::memcpy(dest + dest_offset, src + src_offset, chunk_bytes);
          }
        } else {
          CopyOrPadTensor(dest_shape_begin + 1, dest_shape_end, src_shape_begin + 1, src_shape_end,
                          dest + dest_offset, src != nullptr ? src + src_offset : nullptr, element_size);
        }
      } else {
        const size_t pad_bytes = dest_chunk_size * element_size;
        if (pad_bytes > 0) {
          std::memset(dest + dest_offset, 0, pad_bytes);
        }
      }
    }
  }

  static OrtxStatus StackTensors(const std::vector<TensorArgs>& arg_lists, std::vector<TensorPtr>& outputs,
                                 ortc::IAllocator* allocator) {
    (void)allocator;
    if (arg_lists.empty()) {
      return {};
    }

    size_t batch_size = arg_lists.size();
    size_t num_outputs = arg_lists[0].size();
    if (outputs.size() != num_outputs) {
      return {kOrtxErrorInvalidArgument, "[StackTensors]: output tensor slot count does not match batch outputs."};
    }
    for (const auto& ts : arg_lists) {
      if (ts.size() != num_outputs) {
        return {kOrtxErrorInvalidArgument, "[StackTensors]: unequal output tensor count across batch."};
      }
    }
    for (size_t axis = 0; axis < num_outputs; ++axis) {
      if (arg_lists[0][axis] == nullptr || !arg_lists[0][axis]->IsInitialized() || outputs[axis] == nullptr) {
        return {kOrtxErrorInvalidArgument, "[StackTensors]: null or uninitialized tensor in stack arguments."};
      }
      const auto expected_dtype = outputs[axis]->Type();
      const size_t element_size = ortc::GetTensorElementByteSize(expected_dtype);
      if (element_size == 0) {
        return {kOrtxErrorInvalidArgument, "[StackTensors]: unsupported output tensor type."};
      }
      std::vector<ortc::TensorBase*> ts_ptrs;
      ts_ptrs.reserve(arg_lists.size());
      std::vector<int64_t> max_shape = arg_lists[0][axis]->Shape();

      bool is_same_shape = true;
      for (auto& ts : arg_lists) {
        if (ts[axis] == nullptr || !ts[axis]->IsInitialized() || ts[axis]->Type() != expected_dtype) {
          return {kOrtxErrorInvalidArgument, "[StackTensors]: mismatched or uninitialized tensor across batch."};
        }
        const auto& cur_shape = ts[axis]->Shape();
        int64_t cur_elems = 0;
        size_t cur_bytes = 0;
        if (!ortc::TryComputeTensorSize(cur_shape, element_size, cur_elems, cur_bytes)) {
          return {kOrtxErrorInvalidArgument, "[StackTensors]: invalid or overflowing tensor shape."};
        }
        if (cur_elems > 0 && ts[axis]->DataRaw() == nullptr) {
          return {kOrtxErrorInvalidArgument, "[StackTensors]: non-empty tensor has null data buffer."};
        }
        if (cur_shape != max_shape) {
          is_same_shape = false;
          auto dtype = ts[axis]->Type();
          if (cur_shape.size() != max_shape.size() ||
              (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 &&
               dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
               dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)) {
            return {kOrtxErrorInvalidArgument, "[StackTensors]: shapes of tensors to stack are not compatible."};
          }
          for (size_t d = 0; d < max_shape.size(); ++d) {
            max_shape[d] = (std::max)(max_shape[d], cur_shape[d]);
          }
        }
        ts_ptrs.push_back(ts[axis]);
      }

      // Also detect items earlier than a later expansion whose shape differs from the final max_shape.
      if (!is_same_shape && max_shape.empty()) {
        return {kOrtxErrorInvalidArgument, "[StackTensors]: scalar shapes cannot differ."};
      }

      std::vector<int64_t> output_shape = max_shape;
      output_shape.insert(output_shape.begin(), static_cast<int64_t>(batch_size));
      int64_t out_elems = 0;
      size_t out_bytes = 0;
      if (!ortc::TryComputeTensorSize(output_shape, element_size, out_elems, out_bytes)) {
        return {kOrtxErrorInvalidArgument, "[StackTensors]: stacked tensor size overflows."};
      }
      const bool was_initialized = outputs[axis]->IsInitialized();
      std::byte* tensor_buf = outputs[axis]->AllocateRaw(output_shape);
      if (!outputs[axis]->IsInitialized() ||
          outputs[axis]->Shape() != output_shape ||
          outputs[axis]->SizeInBytes() < out_bytes) {
        return {was_initialized ? kOrtxErrorInvalidArgument : kOrtxErrorOutOfMemory,
                "[StackTensors]: output tensor allocation does not match stacked shape."};
      }
      if (out_elems > 0 && tensor_buf == nullptr) {
        return {kOrtxErrorOutOfMemory, "[StackTensors]: failed to allocate stacked output tensor."};
      }
      if (out_elems == 0) {
        continue;
      }
      const size_t ts_size = out_bytes / batch_size;
      for (size_t i = 0; i < batch_size; ++i) {
        auto ts = ts_ptrs[i];
        const std::byte* ts_buff = reinterpret_cast<const std::byte*>(ts->DataRaw());
        if (is_same_shape || ts->Shape() == max_shape) {
          if (ts_size > 0 && ts_buff != nullptr) {
            std::memcpy(tensor_buf + i * ts_size, ts_buff, ts_size);
          }
        } else {
          CopyOrPadTensor(output_shape.begin() + 1, output_shape.end(), ts->Shape().begin(), ts->Shape().end(),
                          tensor_buf + i * ts_size, ts_buff, element_size);
        }
      }
    }

    return {};
  }

 private:
  ortc::IAllocator* allocator_;
  std::vector<Operation*> ops_;
  const ExecutionPlan& plan_;
  TensorLookupTable tensor_lookup_table_;
};

}  // namespace ort_extensions
