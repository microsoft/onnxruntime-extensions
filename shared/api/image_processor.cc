// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <string_view>

#include "nlohmann/json.hpp"
#include "file_sys.h"

#include "vision/decode_image.hpp"
#include "image_processor.h"
#include "c_api_utils.hpp"

#include "image_transforms.hpp"
#include "image_transforms_phi_3.hpp"
#include "image_transforms_mllama.hpp"
#include "image_transforms_phi_4.hpp"
#include "image_transforms_qwen2_5.hpp"
#include "image_transforms_gemma4.hpp"
#include "image_transforms_pixtral.hpp"

namespace ort_extensions {
std::tuple<std::unique_ptr<ImageRawData[]>, size_t> LoadRawImages(
    const std::initializer_list<const char*>& image_paths) {
  return ort_extensions::LoadRawData<const char* const*, ImageRawData>(image_paths.begin(), image_paths.end());
}

std::tuple<std::unique_ptr<ImageRawData[]>, size_t> LoadRawImages(const char* image_paths[], size_t num_images) {
  return ort_extensions::LoadRawData<const char* const*, ImageRawData>(image_paths, image_paths + num_images);
}
}  // namespace ort_extensions

using namespace ort_extensions;
using json = nlohmann::json;

Operation::KernelRegistry ImageProcessor::kernel_registry_ = {
    {"DecodeImage", []() { return CreateKernelInstance(&ort_extensions::DecodeImage::Compute); }},
    {"Resize", []() { return CreateKernelInstance(&Resize::Compute); }},
    {"Rescale", []() { return CreateKernelInstance(&Rescale::Compute); }},
    {"Normalize", []() { return CreateKernelInstance(&Normalize::Compute); }},
    {"CenterCrop", []() { return CreateKernelInstance(&CenterCrop::Compute); }},
    {"PadToSquare", []() { return CreateKernelInstance(&PadToSquare::Compute); }},
    {"ConvertRGB", []() { return CreateKernelInstance(convert_to_rgb); }},
    {"Permute3D", []() { return CreateKernelInstance(&Permute3D::Compute); }},
    {"Phi3ImageTransform", []() { return CreateKernelInstance(phi3_hd_transform); }},
    {"Llama3ImageTransform", []() { return CreateKernelInstance(&Llama3ImageTransform::Compute); }},
    {"Phi4VisionDynamicPreprocess", []() { return CreateKernelInstance(&Phi4VisionDynamicPreprocess::Compute); }},
    {"Phi4VisionProcessor", []() { return CreateKernelInstance(&Phi4VisionProcessor::Compute); }},
    {"PatchImage", []() { return CreateKernelInstance(&PatchImage::Compute); }},
    {"Gemma4ImageTransform", []() { return CreateKernelInstance(&Gemma4ImageTransform::Compute); }},
    {"PixtralImageSizes", []() { return CreateKernelInstance(&PixtralImageSizes::Compute); }}};  // NOLINT

OrtxStatus ImageProcessor::Init(std::string_view processor_def) {
  std::string processor_def_str;
  if (processor_def.size() >= 5 && processor_def.substr(processor_def.size() - 5) == ".json") {
    std::ifstream ifs = path({processor_def.data(), processor_def.size()}).open();
    if (!ifs.is_open()) {
      return {kOrtxErrorInvalidArgument, std::string("[ImageProcessor]: failed to open ") + std::string(processor_def)};
    }

    processor_def_str = std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    processor_def = processor_def_str.c_str();
  }
  // pase the processor_def by json
  auto proc_json = json::parse(processor_def, nullptr, false);
  if (proc_json.is_discarded()) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: failed to parse processor json configuration."};
  }

  auto processor_root = proc_json.at("processor");
  if (!processor_root.is_object()) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: processor field is missing."};
  }

  if (auto iter = processor_root.find("name"); iter != processor_root.end()) {
    name_ = iter->get<std::string>();
  }

  if (auto iter = processor_root.find("output_aligner"); iter != processor_root.end()) {
    output_aligner_ = iter->get<std::string>();
  }

  auto transforms = processor_root.at("transforms");
  if (!transforms.is_array() || transforms.empty()) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: transforms field is missing."};
  }

  return op_plan_.Init(transforms, kernel_registry_);
}

ImageProcessor::ImageProcessor() : OrtxObjectImpl(kOrtxKindProcessor) {}

template <typename T>
static OrtxStatus StackTensor(const std::vector<TensorArgs>& arg_lists,
                              size_t axis,
                              ortc::IAllocator* allocator,
                              std::unique_ptr<ortc::Tensor<T>>& out_tensor) {
  using TT = ortc::Tensor<T>;
  out_tensor.reset();
  if (arg_lists.empty()) {
    return {};
  }
  if (axis >= arg_lists[0].size() || arg_lists[0][axis] == nullptr || !arg_lists[0][axis]->IsInitialized()) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: missing output tensor for requested slot."};
  }

  const size_t batch_size = arg_lists.size();
  std::vector<TT*> ts_ptrs;
  ts_ptrs.reserve(batch_size);
  const std::vector<int64_t> shape = arg_lists[0][axis]->Shape();
  int64_t item_elems = 0;
  size_t item_bytes = 0;
  if (!ortc::TryComputeTensorSize(shape, sizeof(T), item_elems, item_bytes)) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: invalid or overflowing output tensor shape."};
  }
  for (const auto& ts : arg_lists) {
    if (axis >= ts.size() || ts[axis] == nullptr || !ts[axis]->IsInitialized() ||
        !ortc::IsTensorOfType<T>(*ts[axis]) || shape != ts[axis]->Shape()) {
      return {kOrtxErrorInvalidArgument, "[ImageProcessor]: mismatched output tensor type or shape."};
    }
    if (item_elems > 0 && ts[axis]->DataRaw() == nullptr) {
      return {kOrtxErrorInvalidArgument, "[ImageProcessor]: non-empty output tensor has null data buffer."};
    }
    ts_ptrs.push_back(static_cast<TT*>(ts[axis]));
  }

  auto output = std::make_unique<TT>(allocator);
  std::vector<int64_t> output_shape = shape;
  output_shape.insert(output_shape.begin(), static_cast<int64_t>(batch_size));
  int64_t out_elems = 0;
  size_t out_bytes = 0;
  if (!ortc::TryComputeTensorSize(output_shape, sizeof(T), out_elems, out_bytes)) {
    return {kOrtxErrorInvalidArgument, "[ImageProcessor]: stacked output tensor size overflows."};
  }

  char* buff = reinterpret_cast<char*>(output->Allocate(output_shape));
  if ((out_elems > 0 && buff == nullptr) ||
      !output->IsInitialized() ||
      output->Shape() != output_shape ||
      output->SizeInBytes() < out_bytes) {
    return {kOrtxErrorOutOfMemory, "[ImageProcessor]: failed to allocate stacked output tensor."};
  }
  if (item_bytes > 0) {
    for (size_t i = 0; i < batch_size; ++i) {
      auto* ts = ts_ptrs[i];
      const char* ts_buff = reinterpret_cast<const char*>(ts->DataRaw());
      std::memcpy(buff + i * item_bytes, ts_buff, item_bytes);
    }
  }

  out_tensor = std::move(output);
  return {};
}

std::tuple<OrtxStatus, ProcessorResult> ImageProcessor::PreProcess(ort_extensions::span<ImageRawData> image_data,
                                                                   ortc::Tensor<float>** pixel_values,
                                                                   ortc::Tensor<int64_t>** image_sizes,
                                                                   ortc::Tensor<int64_t>** num_img_takens) const {
  ProcessorResult r;
  if (pixel_values == nullptr || image_sizes == nullptr || num_img_takens == nullptr) {
    return {{kOrtxErrorInvalidArgument, "[ImageProcessor]: null output pointer."}, std::move(r)};
  }
  *pixel_values = nullptr;
  *image_sizes = nullptr;
  *num_img_takens = nullptr;

  std::vector<TensorArgs> inputs(image_data.size());
  std::vector<TensorPtr> input_tensor_objects(image_data.size());
  for (size_t i = 0; i < image_data.size(); ++i) {
    auto& ts_input = inputs[i];
    ImageRawData& image = image_data[i];
    std::vector<int64_t> shape = {static_cast<int64_t>(image.size())};
    input_tensor_objects[i] = std::make_unique<ortc::Tensor<uint8_t>>(shape, image.data());
    ts_input.push_back(input_tensor_objects[i].get());
  }

  std::vector<TensorArgs> outputs;
  struct OutputsGuard {
    std::vector<TensorArgs>& ref;
    ~OutputsGuard() {
      for (auto& tensor_arg : ref) {
        for (auto* t : tensor_arg) {
          std::unique_ptr<ortc::TensorBase>(t).reset();
        }
      }
    }
  } outputs_guard{outputs};

  OrtxRunner runner(op_plan_);
  auto status = runner.Run(inputs, outputs);
  if (!status.IsOk()) {
    return {status, std::move(r)};
  }

  input_tensor_objects.clear();
  if (outputs.empty()) {
    return {status, std::move(r)};
  }

  const size_t num_outputs = outputs[0].size();
  if (num_outputs == 0 || num_outputs > 3) {
    return {{kOrtxErrorInvalidArgument, "[ImageProcessor]: unsupported output count for typed PreProcess."},
            std::move(r)};
  }
  for (const auto& item_outputs : outputs) {
    if (item_outputs.size() != num_outputs) {
      return {{kOrtxErrorInvalidArgument, "[ImageProcessor]: unequal output count across batch."}, std::move(r)};
    }
  }

  std::unique_ptr<ortc::Tensor<float>> pv_owner;
  std::unique_ptr<ortc::Tensor<int64_t>> sizes_owner;
  std::unique_ptr<ortc::Tensor<int64_t>> tokens_owner;

  status = StackTensor<float>(outputs, 0, runner.GetAllocator(), pv_owner);
  if (!status.IsOk()) {
    return {status, std::move(r)};
  }
  if (num_outputs >= 2) {
    status = StackTensor<int64_t>(outputs, 1, runner.GetAllocator(), sizes_owner);
    if (!status.IsOk()) {
      return {status, std::move(r)};
    }
  }
  if (num_outputs >= 3) {
    status = StackTensor<int64_t>(outputs, 2, runner.GetAllocator(), tokens_owner);
    if (!status.IsOk()) {
      return {status, std::move(r)};
    }
  }

  *pixel_values = r.pixel_values = pv_owner.release();
  *image_sizes = r.image_sizes = sizes_owner.release();
  *num_img_takens = r.num_img_tokens = tokens_owner.release();

  return {status, std::move(r)};
}

OrtxStatus ImageProcessor::PreProcess(ort_extensions::span<ImageRawData> image_data, TensorResult& r) const {
  std::vector<TensorArgs> inputs(image_data.size());
  std::vector<TensorPtr> input_tensor_objects(image_data.size());
  for (size_t i = 0; i < image_data.size(); ++i) {
    auto& ts_input = inputs[i];
    ImageRawData& image = image_data[i];
    std::vector<int64_t> shape = {static_cast<int64_t>(image.size())};
    input_tensor_objects[i] = std::make_unique<ortc::Tensor<uint8_t>>(shape, image.data());
    ts_input.push_back(input_tensor_objects[i].get());
  }

  std::vector<TensorArgs> outputs;
  struct OutputsGuard {
    std::vector<TensorArgs>& ref;
    ~OutputsGuard() {
      for (auto& tensor_arg : ref) {
        for (auto* t : tensor_arg) {
          std::unique_ptr<ortc::TensorBase>(t).reset();
        }
      }
    }
  } outputs_guard{outputs};

  OrtxRunner runner(op_plan_);
  auto status = runner.Run(inputs, outputs);
  if (!status.IsOk()) {
    return status;
  }

  // clear the input tensors
  input_tensor_objects.clear();

  std::vector<TensorPtr> img_result = op_plan_.AllocateOutputs(runner.GetAllocator());
  ORTX_RETURN_IF_ERROR(OrtxRunner::StackTensors(outputs, img_result, runner.GetAllocator()));

  if (output_aligner_ == "phi4-vision-aligner") {
    status = Phi4VisionProcessor::AlignOutputs(img_result);
  }

  if (status.IsOk()) {
    r.SetTensors(std::move(img_result));
  }

  return status;
}

void ImageProcessor::ClearOutputs(ProcessorResult* r) {
  if (r->pixel_values) {
    std::unique_ptr<ortc::TensorBase>(r->pixel_values).reset();
    r->pixel_values = nullptr;
  }

  if (r->image_sizes) {
    std::unique_ptr<ortc::TensorBase>(r->image_sizes).reset();
    r->image_sizes = nullptr;
  }

  if (r->num_img_tokens) {
    std::unique_ptr<ortc::TensorBase>(r->num_img_tokens).reset();
    r->num_img_tokens = nullptr;
  }
}
