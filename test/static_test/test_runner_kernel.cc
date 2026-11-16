// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "c_api_utils.hpp"
#include "runner.hpp"

using namespace ort_extensions;

namespace {

OrtxStatus CopyFloats(const ortc::Tensor<float>& in, ortc::Tensor<float>& out) {
  auto* data = out.Allocate(in.Shape());
  std::copy(in.Data(), in.Data() + in.NumberOfElement(), data);
  return {};
}

OrtxStatus EmitBytes(const ortc::Tensor<uint8_t>& in, ortc::Tensor<uint8_t>& out) {
  auto* data = out.Allocate(in.Shape());
  std::copy(in.Data(), in.Data() + in.NumberOfElement(), data);
  return {};
}

OrtxStatus BytesToFloats(const ortc::Tensor<uint8_t>& in, ortc::Tensor<float>& out) {
  auto* data = out.Allocate(in.Shape());
  for (int64_t i = 0; i < in.NumberOfElement(); ++i) {
    data[i] = static_cast<float>(in.Data()[i]);
  }
  return {};
}

OrtxStatus EchoStrings(const ortc::Tensor<std::string>& in, ortc::Tensor<std::string>& out) {
  out.SetStringOutput(in.Data(), in.Shape());
  return {};
}

struct ScaleFloatsKernel {
  float scale{2.0f};

  template <typename DictT>
  OrtxStatus Init(const DictT& attrs) {
    for (const auto& [k, v] : attrs) {
      if (k == "scale") {
        scale = static_cast<float>(std::get<double>(v));
      }
    }
    return {};
  }

  OrtxStatus Compute(const ortc::Tensor<float>& in, ortc::Tensor<float>& out) const {
    auto* data = out.Allocate(in.Shape());
    for (int64_t i = 0; i < in.NumberOfElement(); ++i) {
      data[i] = in.Data()[i] * scale;
    }
    return {};
  }
};

struct OwnedTensorArgs {
  TensorArgs args;
  explicit OwnedTensorArgs(TensorArgs&& raw) : args(std::move(raw)) {}
  ~OwnedTensorArgs() {
    for (auto* t : args) {
      delete t;
    }
  }
};

}  // namespace

static_assert(!std::is_default_constructible_v<ortc::TensorBase>,
              "TensorBase construction must remain restricted to Tensor<T> specializations.");

TEST(KernelRunnerTest, ValidatesCountsTypesAndSpecializationsOnFunctionAndStructKernels) {
  auto fn_kernel = CreateKernelInstance(&CopyFloats);
  EXPECT_EQ(fn_kernel->GetOutputCount(), 1);

  auto struct_kernel = CreateKernelInstance(&ScaleFloatsKernel::Compute);
  EXPECT_EQ(struct_kernel->GetOutputCount(), 1);

  std::vector<float> floats{1.5f, 2.5f};
  std::vector<float> extra_floats{9.0f, 9.0f};
  std::vector<int64_t> ints{1, 2};
  ortc::Tensor<float> float_input({2}, floats.data());
  ortc::Tensor<float> second_float_input({2}, extra_floats.data());
  ortc::Tensor<int64_t> int_input({2}, ints.data());
  ortc::Tensor<int64_t> int_output(&CppAllocator::Instance());

  // Uninitialized KernelStruct rejects invocation before dereferencing instance_.
  {
    OwnedTensorArgs out(struct_kernel->AllocateOutput(&CppAllocator::Instance()));
    TensorArgs in{&float_input};
    EXPECT_EQ(struct_kernel->Invoke(in, out.args).Code(), kOrtxErrorInternal);
  }
  ASSERT_TRUE(struct_kernel->Init(R"({"scale": 3.0})").IsOk());

  for (KernelDef* kernel : {fn_kernel.get(), struct_kernel.get()}) {
    OwnedTensorArgs outputs(kernel->AllocateOutput(&CppAllocator::Instance()));
    OwnedTensorArgs extra_out(kernel->AllocateOutput(&CppAllocator::Instance()));

    // Mismatched input element type.
    TensorArgs bad_type_in{&int_input};
    EXPECT_EQ(kernel->Invoke(bad_type_in, outputs.args).Code(), kOrtxErrorInvalidArgument);

    // Missing input, extra input (with output), and extra input paired with missing output (same total count == 2).
    TensorArgs no_inputs;
    EXPECT_EQ(kernel->Invoke(no_inputs, outputs.args).Code(), kOrtxErrorInvalidArgument);

    TensorArgs surplus_inputs{&float_input, &second_float_input};
    EXPECT_EQ(kernel->Invoke(surplus_inputs, outputs.args).Code(), kOrtxErrorInvalidArgument);
    EXPECT_EQ(extra_floats[0], 9.0f);

    TensorArgs empty_outputs;
    EXPECT_EQ(kernel->Invoke(surplus_inputs, empty_outputs).Code(), kOrtxErrorInvalidArgument);

    // Missing output, surplus outputs, wrong output type, and null pointers.
    TensorArgs good_inputs{&float_input};
    EXPECT_EQ(kernel->Invoke(good_inputs, empty_outputs).Code(), kOrtxErrorInvalidArgument);

    TensorArgs two_outputs{outputs.args[0], extra_out.args[0]};
    EXPECT_EQ(kernel->Invoke(good_inputs, two_outputs).Code(), kOrtxErrorInvalidArgument);

    TensorArgs wrong_out_type{&int_output};
    EXPECT_EQ(kernel->Invoke(good_inputs, wrong_out_type).Code(), kOrtxErrorInvalidArgument);

    TensorArgs null_in{nullptr};
    EXPECT_EQ(kernel->Invoke(null_in, outputs.args).Code(), kOrtxErrorInvalidArgument);

    TensorArgs null_out{nullptr};
    EXPECT_EQ(kernel->Invoke(good_inputs, null_out).Code(), kOrtxErrorInvalidArgument);

    // Valid invocation succeeds and populates output.
    ASSERT_TRUE(kernel->Invoke(good_inputs, outputs.args).IsOk());
    const auto* out_tensor = static_cast<const ortc::Tensor<float>*>(outputs.args[0]);
    EXPECT_EQ(out_tensor->Shape(), (std::vector<int64_t>{2}));
  }
}

TEST(KernelRunnerTest, DistinguishesStringFromStringViewSpecializationsWithoutRtti) {
  auto str_kernel = CreateKernelInstance(&EchoStrings);
  std::vector<std::string> owned{"alpha", "beta"};
  std::vector<std::string_view> views{"alpha", "beta"};
  ortc::Tensor<std::string> str_in(owned);
  ortc::Tensor<std::string_view> sv_in(views);
  ASSERT_EQ(str_in.Type(), sv_in.Type());

  ortc::Tensor<std::string> str_out;
  ortc::Tensor<std::string_view> sv_out(views);

  // Rejects string_view input or output despite identical ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING.
  TensorArgs bad_in{&sv_in};
  TensorArgs good_out{&str_out};
  EXPECT_EQ(str_kernel->Invoke(bad_in, good_out).Code(), kOrtxErrorInvalidArgument);

  ortc::Tensor<std::string_view> sv_moved = std::move(sv_in);
  TensorArgs bad_moved_in{&sv_moved};
  EXPECT_EQ(str_kernel->Invoke(bad_moved_in, good_out).Code(), kOrtxErrorInvalidArgument);

  TensorArgs good_in{&str_in};
  TensorArgs bad_out{&sv_out};
  EXPECT_EQ(str_kernel->Invoke(good_in, bad_out).Code(), kOrtxErrorInvalidArgument);

  ASSERT_TRUE(str_kernel->Invoke(good_in, good_out).IsOk());
  EXPECT_EQ(str_out.Data(), owned);
}

TEST(KernelRunnerTest, ExecutionPlanRejectsInterOpTypeMismatchAndRunsValidPipeline) {
  Operation::KernelRegistry registry = {
      {"EmitBytes", []() { return CreateKernelInstance(&EmitBytes); }},
      {"BytesToFloats", []() { return CreateKernelInstance(&BytesToFloats); }},
      {"ScaleFloats", []() { return CreateKernelInstance(&ScaleFloatsKernel::Compute); }},
  };

  std::vector<uint8_t> raw_bytes{2, 4, 6};
  ortc::Tensor<uint8_t> byte_input({3}, raw_bytes.data());

  // Empty ExecutionPlan fails cleanly rather than indexing empty operations_.
  {
    ExecutionPlan empty_plan;
    TensorLookupTable table;
    TensorArgs in{&byte_input};
    EXPECT_EQ(empty_plan.Execute(&CppAllocator::Instance(), in, table).Code(), kOrtxErrorInvalidArgument);
  }

  // Mismatched pipeline: uint8_t producer chained directly into float consumer.
  {
    const auto bad_json = json::parse(R"([
      {"operation": {"name": "decode", "type": "EmitBytes"}},
      {"operation": {"name": "scale", "type": "ScaleFloats", "attrs": {"scale": 2.0}}}
    ])");
    ExecutionPlan bad_plan;
    ASSERT_TRUE(bad_plan.Init(bad_json, registry).IsOk());
    OrtxRunner runner(bad_plan);
    std::vector<TensorArgs> in_seq{{&byte_input}};
    std::vector<TensorArgs> out_seq;
    EXPECT_EQ(runner.Run(in_seq, out_seq).Code(), kOrtxErrorInvalidArgument);
    EXPECT_TRUE(out_seq.empty());
  }

  // Valid pipeline: uint8_t -> float -> float.
  {
    const auto good_json = json::parse(R"([
      {"operation": {"name": "decode", "type": "EmitBytes"}},
      {"operation": {"name": "cast", "type": "BytesToFloats"}},
      {"operation": {"name": "scale", "type": "ScaleFloats", "attrs": {"scale": 2.5}}}
    ])");
    ExecutionPlan good_plan;
    ASSERT_TRUE(good_plan.Init(good_json, registry).IsOk());
    OrtxRunner runner(good_plan);
    std::vector<TensorArgs> in_seq{{&byte_input}};
    std::vector<TensorArgs> out_seq;
    ASSERT_TRUE(runner.Run(in_seq, out_seq).IsOk());
    ASSERT_EQ(out_seq.size(), 1U);
    ASSERT_EQ(out_seq[0].size(), 1U);
    OwnedTensorArgs cleanup(std::move(out_seq[0]));
    const auto* res = static_cast<const ortc::Tensor<float>*>(cleanup.args[0]);
    ASSERT_EQ(res->NumberOfElement(), 3);
    EXPECT_FLOAT_EQ(res->Data()[0], 5.0f);
    EXPECT_FLOAT_EQ(res->Data()[1], 10.0f);
    EXPECT_FLOAT_EQ(res->Data()[2], 15.0f);
  }
}

TEST(KernelRunnerTest, StackTensorsHandlesLeadingEmptyTensorMixedAxesAndRejectsMismatches) {
  // 1. Leading empty tensor {0} followed by non-empty tensor {2} copies values and zero-pads item 0.
  {
    std::vector<float> second_vals{3.5f, 7.0f};
    ortc::Tensor<float> empty_first({0}, nullptr);
    ortc::Tensor<float> nonempty_second({2}, second_vals.data());

    std::vector<TensorArgs> batch{{&empty_first}, {&nonempty_second}};
    std::vector<TensorPtr> outputs;
    outputs.push_back(std::make_unique<ortc::Tensor<float>>(&CppAllocator::Instance()));

    ASSERT_TRUE(OrtxRunner::StackTensors(batch, outputs, &CppAllocator::Instance()).IsOk());
    const auto* stacked = static_cast<const ortc::Tensor<float>*>(outputs[0].get());
    ASSERT_EQ(stacked->Shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_FLOAT_EQ(stacked->Data()[0], 0.0f);
    EXPECT_FLOAT_EQ(stacked->Data()[1], 0.0f);
    EXPECT_FLOAT_EQ(stacked->Data()[2], 3.5f);
    EXPECT_FLOAT_EQ(stacked->Data()[3], 7.0f);
  }

  // 2. Empty inputs {0, 3} and {2, 0} whose per-axis max {2, 3} is non-empty zero-pad all destination bytes
  // even when backed by a non-zero-initializing allocator.
  {
    struct DirtyAllocator : ortc::IAllocator {
      void* Alloc(size_t size) override {
        void* p = std::malloc(size > 0 ? size : 1);
        if (p != nullptr && size > 0) {
          std::memset(p, 0xAB, size);
        }
        return p;
      }
      void Free(void* p) override { std::free(p); }
    } dirty_alloc;

    ortc::Tensor<float> empty_rows({0, 3}, nullptr);
    ortc::Tensor<float> empty_cols({2, 0}, nullptr);

    std::vector<TensorArgs> batch{{&empty_rows}, {&empty_cols}};
    std::vector<TensorPtr> outputs;
    outputs.push_back(std::make_unique<ortc::Tensor<float>>(&dirty_alloc));

    ASSERT_TRUE(OrtxRunner::StackTensors(batch, outputs, &dirty_alloc).IsOk());
    const auto* stacked = static_cast<const ortc::Tensor<float>*>(outputs[0].get());
    ASSERT_EQ(stacked->Shape(), (std::vector<int64_t>{2, 2, 3}));
    for (int64_t i = 0; i < stacked->NumberOfElement(); ++i) {
      EXPECT_FLOAT_EQ(stacked->Data()[i], 0.0f) << "index=" << i;
    }
  }

  // 3. Mixed aspect-ratio shapes {1, 3} and {2, 1} pad to per-dimension max {2, 2, 3} without overflow.
  {
    std::vector<float> wide{1.0f, 2.0f, 3.0f};
    std::vector<float> tall{4.0f, 5.0f};
    ortc::Tensor<float> t_wide({1, 3}, wide.data());
    ortc::Tensor<float> t_tall({2, 1}, tall.data());

    std::vector<TensorArgs> batch{{&t_wide}, {&t_tall}};
    std::vector<TensorPtr> outputs;
    outputs.push_back(std::make_unique<ortc::Tensor<float>>(&CppAllocator::Instance()));

    ASSERT_TRUE(OrtxRunner::StackTensors(batch, outputs, &CppAllocator::Instance()).IsOk());
    const auto* stacked = static_cast<const ortc::Tensor<float>*>(outputs[0].get());
    ASSERT_EQ(stacked->Shape(), (std::vector<int64_t>{2, 2, 3}));
    const std::vector<float> expected{
        1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f,
        4.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f,
    };
    EXPECT_EQ(std::vector<float>(stacked->Data(), stacked->Data() + expected.size()), expected);
  }

  // 3. Rejects rank mismatch and C++ type mismatch across batch items.
  {
    std::vector<float> vals{1.0f, 2.0f};
    std::vector<int64_t> ivals{1, 2};
    ortc::Tensor<float> rank1({2}, vals.data());
    ortc::Tensor<float> rank2({1, 2}, vals.data());
    ortc::Tensor<int64_t> int_tensor({2}, ivals.data());

    std::vector<TensorPtr> outputs;
    outputs.push_back(std::make_unique<ortc::Tensor<float>>(&CppAllocator::Instance()));

    std::vector<TensorArgs> rank_mismatch{{&rank1}, {&rank2}};
    EXPECT_EQ(OrtxRunner::StackTensors(rank_mismatch, outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    std::vector<TensorArgs> type_mismatch{{&rank1}, {&int_tensor}};
    EXPECT_EQ(OrtxRunner::StackTensors(type_mismatch, outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    // Non-empty tensor with null data buffer is rejected across both equal-shape and padded paths.
    ortc::Tensor<float> null_nonempty({2}, nullptr);
    std::vector<TensorArgs> null_same_shape{{&null_nonempty}, {&rank1}};
    EXPECT_EQ(OrtxRunner::StackTensors(null_same_shape, outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    std::vector<float> vals3{1.0f, 2.0f, 3.0f};
    ortc::Tensor<float> len3({3}, vals3.data());
    std::vector<TensorArgs> null_padded{{&null_nonempty}, {&len3}};
    EXPECT_EQ(OrtxRunner::StackTensors(null_padded, outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    // Surplus or unequal per-item output counts across the batch are rejected rather than silently dropped.
    std::vector<TensorArgs> surplus_second{{&rank1}, {&rank1, &int_tensor}};
    EXPECT_EQ(OrtxRunner::StackTensors(surplus_second, outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    std::vector<TensorArgs> empty_first_surplus_second{{}, {&rank1}};
    std::vector<TensorPtr> empty_output_slots;
    EXPECT_EQ(OrtxRunner::StackTensors(empty_first_surplus_second, empty_output_slots, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);

    // Non-fixed-size string and string_view tensors are rejected cleanly by StackTensors.
    ortc::Tensor<std::string> str_a(std::vector<std::string>{"hello"});
    ortc::Tensor<std::string> str_b(std::vector<std::string>{"world"});
    std::vector<TensorArgs> str_batch{{&str_a}, {&str_b}};
    std::vector<TensorPtr> str_outputs;
    str_outputs.push_back(std::make_unique<ortc::Tensor<std::string>>());
    EXPECT_EQ(OrtxRunner::StackTensors(str_batch, str_outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);
  }

  // 4. Reusing a preallocated output tensor with a smaller initial shape recreates allocator-backed storage safely,
  // while incompatible unowned preallocated destinations are rejected without overflowing the smaller buffer.
  {
    struct TrackingAllocator : ortc::IAllocator {
      size_t alloc_calls{0};
      size_t free_calls{0};
      size_t last_alloc_bytes{0};
      void* Alloc(size_t size) override {
        ++alloc_calls;
        last_alloc_bytes = size;
        return size > 0 ? std::malloc(size) : nullptr;
      }
      void Free(void* p) override {
        if (p != nullptr) {
          ++free_calls;
          std::free(p);
        }
      }
    } tracking_alloc;

    auto reusable_out = std::make_unique<ortc::Tensor<float>>(&tracking_alloc);
    float* initial_buf = reusable_out->Allocate({1});
    ASSERT_NE(initial_buf, nullptr);
    initial_buf[0] = 99.0f;
    EXPECT_EQ(reusable_out->AsSpan().size(), 1U);
    ASSERT_EQ(tracking_alloc.alloc_calls, 1U);
    ASSERT_EQ(tracking_alloc.last_alloc_bytes, sizeof(float));

    std::vector<TensorPtr> outputs;
    outputs.push_back(std::move(reusable_out));

    std::vector<float> two_vals{4.0f, 8.0f};
    ortc::Tensor<float> src_two({2}, two_vals.data());
    std::vector<TensorArgs> one_by_two_batch{{&src_two}};
    ASSERT_TRUE(OrtxRunner::StackTensors(one_by_two_batch, outputs, &tracking_alloc).IsOk());
    EXPECT_EQ(tracking_alloc.alloc_calls, 2U);
    EXPECT_EQ(tracking_alloc.free_calls, 1U);
    EXPECT_EQ(tracking_alloc.last_alloc_bytes, 2 * sizeof(float));

    const auto* resized = static_cast<const ortc::Tensor<float>*>(outputs[0].get());
    ASSERT_EQ(resized->Shape(), (std::vector<int64_t>{1, 2}));
    ASSERT_EQ(resized->SizeInBytes(), 2 * sizeof(float));
    EXPECT_FLOAT_EQ(resized->Data()[0], 4.0f);
    EXPECT_FLOAT_EQ(resized->Data()[1], 8.0f);

    // Unowned preallocated destination with shape {1} cannot be resized to {1, 2} and must not write past 1 float.
    float guarded_buf[2]{11.0f, -777.0f};
    std::vector<TensorPtr> fixed_outputs;
    fixed_outputs.push_back(std::make_unique<ortc::Tensor<float>>(std::vector<int64_t>{1}, &guarded_buf[0]));
    EXPECT_EQ(OrtxRunner::StackTensors(one_by_two_batch, fixed_outputs, &CppAllocator::Instance()).Code(),
              kOrtxErrorInvalidArgument);
    EXPECT_FLOAT_EQ(guarded_buf[0], 11.0f);
    EXPECT_FLOAT_EQ(guarded_buf[1], -777.0f);
  }

  // 5. Per-axis padding overflow (both int64_t element-count overflow and size_t byte-size overflow) is rejected
  // before allocation, while large zero-element trailing shapes succeed immediately without hanging or allocating.
  {
    struct CountingAllocator : ortc::IAllocator {
      size_t alloc_calls{0};
      void* Alloc(size_t size) override {
        ++alloc_calls;
        return size > 0 ? std::malloc(size) : nullptr;
      }
      void Free(void* p) override { std::free(p); }
    } counting_alloc;

    // Two valid 0-byte empty inputs whose per-axis max {1<<32, 1<<32} overflows int64_t element count.
    ortc::Tensor<float> empty_wide({0, 1LL << 32}, nullptr);
    ortc::Tensor<float> empty_tall({1LL << 32, 0}, nullptr);
    std::vector<TensorArgs> int64_overflow_batch{{&empty_wide}, {&empty_tall}};
    std::vector<TensorPtr> outputs;
    outputs.push_back(std::make_unique<ortc::Tensor<float>>(&counting_alloc));
    EXPECT_EQ(OrtxRunner::StackTensors(int64_overflow_batch, outputs, &counting_alloc).Code(),
              kOrtxErrorInvalidArgument);
    EXPECT_EQ(counting_alloc.alloc_calls, 0U);

    // Two valid 0-byte empty float inputs whose stacked element count (2 * 2^31 * 2^30 = 2^62) fits in int64_t,
    // while byte size (2^62 * sizeof(float) = 2^64) overflows size_t.
    ortc::Tensor<float> empty_bytes_a({0, 1LL << 30}, nullptr);
    ortc::Tensor<float> empty_bytes_b({1LL << 31, 0}, nullptr);
    std::vector<TensorArgs> byte_overflow_batch{{&empty_bytes_a}, {&empty_bytes_b}};
    EXPECT_EQ(OrtxRunner::StackTensors(byte_overflow_batch, outputs, &counting_alloc).Code(),
              kOrtxErrorInvalidArgument);
    EXPECT_EQ(counting_alloc.alloc_calls, 0U);

    // Direct Tensor::Allocate also rejects byte-size overflow without invoking the underlying allocator.
    ortc::Tensor<float> direct_overflow(&counting_alloc);
    EXPECT_EQ(direct_overflow.Allocate({2, 1LL << 31, 1LL << 30}), nullptr);
    EXPECT_EQ(counting_alloc.alloc_calls, 0U);

    // Non-zero stride overflow hidden behind a zero axis {0, 1<<40, 1<<40} is rejected.
    ortc::Tensor<float> stride_overflow({0, 1LL << 40, 1LL << 40}, nullptr);
    std::vector<TensorArgs> stride_overflow_batch{{&stride_overflow}, {&stride_overflow}};
    EXPECT_EQ(OrtxRunner::StackTensors(stride_overflow_batch, outputs, &counting_alloc).Code(),
              kOrtxErrorInvalidArgument);
    EXPECT_EQ(counting_alloc.alloc_calls, 0U);

    // Large trailing-zero shapes {1<<30, 0} and {1<<31, 0} remain valid 0-element outputs and skip CopyOrPadTensor.
    ortc::Tensor<float> trailing_zero_a({1LL << 30, 0}, nullptr);
    ortc::Tensor<float> trailing_zero_b({1LL << 31, 0}, nullptr);
    std::vector<TensorArgs> trailing_zero_batch{{&trailing_zero_a}, {&trailing_zero_b}};
    ASSERT_TRUE(OrtxRunner::StackTensors(trailing_zero_batch, outputs, &counting_alloc).IsOk());
    EXPECT_EQ(outputs[0]->Shape(), (std::vector<int64_t>{2, 1LL << 31, 0}));
    EXPECT_EQ(outputs[0]->NumberOfElement(), 0);
    EXPECT_EQ(outputs[0]->SizeInBytes(), 0U);
  }
}
