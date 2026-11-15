// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <vector>
#include <tuple>
#include <algorithm>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <limits>
#include <map>
#include <numeric>
#include <variant>

#include "gtest/gtest.h"
#include "ortx_cpp_helper.h"
#include "shared/api/image_processor.h"
#include "shared/api/image_transforms_gemma4.hpp"
#include "shared/api/image_transforms.hpp"
#include "shared/api/image_transforms_qwen2_5.hpp"

using namespace ort_extensions;

const char* test_image_paths[] = {"data/processor/standard_s.jpg", "data/processor/australia.jpg",
                                  "data/processor/exceltable.png"};
const size_t test_image_count = sizeof(test_image_paths) / sizeof(test_image_paths[0]);

TEST(ProcessorTest, RawFramesOwnPackedPixelsAndPresentationTimes) {
  std::vector<uint8_t> pixels{1, 2, 3, 4, 5, 6, 255, 255, 7, 8, 9, 10, 11, 12};
  OrtxFrame descriptors[] = {{pixels.data(), pixels.size(), 2, 2, 8, 10.25},
                             {pixels.data(), pixels.size(), 2, 2, 8, 10.25}};
  OrtxObjectPtr<OrtxRawFrames> frames;
  ASSERT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), descriptors, 2, nullptr), kOrtxOK);
  std::fill(pixels.begin(), pixels.end(), 0);
  size_t count{};
  ASSERT_EQ(OrtxGetRawFrameCount(frames.get(), &count), kOrtxOK);
  ASSERT_EQ(count, 2);
  for (size_t i = 0; i < count; ++i) {
    OrtxFrame view{};
    ASSERT_EQ(OrtxGetRawFrame(frames.get(), i, &view), kOrtxOK);
    EXPECT_EQ(view.row_stride, 6);
    EXPECT_EQ(view.data_size, 12);
    EXPECT_EQ(view.timestamp_seconds, 10.25);
    const auto* data = static_cast<const uint8_t*>(view.data);
    EXPECT_EQ(std::vector<uint8_t>(data, data + view.data_size),
              (std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
  }
  OrtxFrame view{};
  EXPECT_EQ(OrtxGetRawFrame(frames.get(), count, &view), kOrtxErrorOutOfRange);
}

TEST(ProcessorTest, RawFramesValidateAllDescriptorsBeforeReadingPixels) {
  OrtxFrame descriptors[] = {{reinterpret_cast<const void*>(uintptr_t{1}), 12, 2, 2, 6, 0.0},
                             {reinterpret_cast<const void*>(uintptr_t{1}), 12, 2, 2, 0, 1.0}};
  OrtxRawFrames* frames = reinterpret_cast<OrtxRawFrames*>(uintptr_t{1});
  EXPECT_EQ(OrtxCreateRawFrames(&frames, descriptors, 2, nullptr), kOrtxErrorInvalidArgument);
  EXPECT_EQ(frames, nullptr);
  descriptors[1].row_stride = 6;
  const OrtxFrameLimits limits{sizeof(OrtxFrameLimits), 2, 23, 2};
  EXPECT_EQ(OrtxCreateRawFrames(&frames, descriptors, 2, &limits), kOrtxErrorInvalidArgument);
  EXPECT_EQ(frames, nullptr);
}

TEST(ProcessorTest, RawFramesRejectInvalidGeometryExtentsAndTimes) {
  std::vector<uint8_t> pixels(14, 7);
  const OrtxFrame valid{pixels.data(), pixels.size(), 2, 2, 8, 1.0};
  std::vector<OrtxFrame> invalid(10, valid);
  invalid[0].data = nullptr;
  invalid[1].data_size = 13;
  invalid[2].row_stride = 5;
  invalid[3].row_stride = 0;
  invalid[4].width = 0;
  invalid[5].height = -1;
  invalid[6].width = 16385;
  invalid[7].timestamp_seconds = -1;
  invalid[8].timestamp_seconds = std::numeric_limits<double>::infinity();
  invalid[9].timestamp_seconds = std::numeric_limits<double>::quiet_NaN();
  for (const auto& descriptor : invalid) {
    OrtxObjectPtr<OrtxRawFrames> frames;
    EXPECT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), &descriptor, 1, nullptr), kOrtxErrorInvalidArgument);
    EXPECT_EQ(frames.get(), nullptr);
  }
  OrtxFrame ordered[] = {valid, valid};
  ordered[1].timestamp_seconds = 0;
  OrtxObjectPtr<OrtxRawFrames> frames;
  EXPECT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), ordered, 2, nullptr), kOrtxErrorInvalidArgument);
  ordered[0].width = std::numeric_limits<int64_t>::max();
  const OrtxFrameLimits limits{sizeof(OrtxFrameLimits), 2, std::numeric_limits<size_t>::max(),
                               std::numeric_limits<int64_t>::max()};
  EXPECT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), ordered, 2, &limits), kOrtxErrorInvalidArgument);
  ordered[0] = valid;
  ordered[0].height = 3;
  ordered[0].row_stride = std::numeric_limits<size_t>::max();
  EXPECT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), ordered, 2, &limits), kOrtxErrorInvalidArgument);
}

TEST(ProcessorTest, RawFramesEnforceExactQuotasAndHandleKinds) {
  uint8_t pixels[12]{};
  OrtxFrame descriptors[] = {{pixels, sizeof(pixels), 2, 2, 6, 0.0}, {pixels, sizeof(pixels), 2, 2, 6, 1.0}};
  OrtxFrameLimits limits{sizeof(OrtxFrameLimits), 2, 24, 2};
  OrtxObjectPtr<OrtxRawFrames> frames;
  ASSERT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), descriptors, 2, &limits), kOrtxOK);
  OrtxRawFrames* rejected{};
  limits.max_frames = 1;
  EXPECT_EQ(OrtxCreateRawFrames(&rejected, descriptors, 2, &limits), kOrtxErrorInvalidArgument);
  limits.max_frames = 2;
  limits.struct_size--;
  EXPECT_EQ(OrtxCreateRawFrames(&rejected, descriptors, 2, &limits), kOrtxErrorInvalidArgument);
  EXPECT_EQ(OrtxCreateRawFrames(&rejected, descriptors, 0, nullptr), kOrtxErrorInvalidArgument);
  EXPECT_EQ(OrtxCreateRawFrames(nullptr, descriptors, 2, nullptr), kOrtxErrorInvalidArgument);
  OrtxObjectPtr<OrtxRawImages> images;
  const void* data[] = {pixels};
  const int64_t sizes[] = {sizeof(pixels)};
  ASSERT_EQ(OrtxCreateRawImages(images.ToBeAssigned(), data, sizes, 1), kOrtxOK);
  size_t count{};
  EXPECT_EQ(OrtxGetRawFrameCount(images.get(), &count), kOrtxErrorInvalidArgument);
  OrtxFrame view{};
  EXPECT_EQ(OrtxGetRawFrame(images.get(), 0, &view), kOrtxErrorInvalidArgument);
}

TEST(ProcessorTest, PatchImagePacksDistinctFramesInSourceOrder) {
  for (const auto& shape : std::vector<std::vector<int64_t>>{{3, 4, 8, 3}, {4, 4, 6, 3}, {1, 4, 8, 3}}) {
    const int64_t patch = shape[2] == 8 ? 2 : 1;
    const int64_t merge = 2;
    const int64_t temporal = 2;
    const int64_t grid_h = shape[1] / patch;
    const int64_t grid_w = shape[2] / patch;
    const int64_t rows_per_group = grid_h * grid_w;
    std::vector<float> data(static_cast<size_t>(shape[0] * shape[1] * shape[2] * shape[3]));
    std::iota(data.begin(), data.end(), 0.f);
    ortc::Tensor<float> input(shape, data.data());
    ortc::Tensor<float> output(&CppAllocator::Instance());
    ortc::Tensor<int64_t> grid(&CppAllocator::Instance());
    PatchImage operation;
    ASSERT_TRUE(operation
                    .Init(std::map<std::string, std::variant<int64_t>>{
                        {"patch_size", patch}, {"temporal_patch_size", temporal}, {"merge_size", merge}})
                    .IsOk());
    ASSERT_TRUE(operation.Compute(input, output, grid).IsOk());
    ASSERT_EQ(output.Shape(),
              (std::vector<int64_t>{((shape[0] + 1) / 2) * rows_per_group, shape[3] * temporal * patch * patch}));
    for (int64_t row = 0; row < output.Shape()[0]; ++row) {
      const int64_t spatial_row = row % rows_per_group;
      const int64_t block = spatial_row / (merge * merge);
      const int64_t within_block = spatial_row % (merge * merge);
      const int64_t patch_y = block / (grid_w / merge) * merge + within_block / merge;
      const int64_t patch_x = block % (grid_w / merge) * merge + within_block % merge;
      for (int64_t column = 0; column < output.Shape()[1]; ++column) {
        const int64_t frame =
            std::min(row / rows_per_group * temporal + column / (patch * patch) % temporal, shape[0] - 1);
        const int64_t channel = column / (temporal * patch * patch);
        const int64_t y = patch_y * patch + column / patch % patch;
        const int64_t x = patch_x * patch + column % patch;
        EXPECT_EQ(output.Data()[row * output.Shape()[1] + column],
                  data[static_cast<size_t>(((frame * shape[1] + y) * shape[2] + x) * shape[3] + channel)]);
      }
    }
    if (shape[0] == 1) {
      ortc::Tensor<float> image({shape[1], shape[2], shape[3]}, data.data());
      ortc::Tensor<float> image_output(&CppAllocator::Instance());
      ASSERT_TRUE(operation.Compute(image, image_output, grid).IsOk());
      EXPECT_EQ(std::vector<float>(image_output.Data(), image_output.Data() + data.size() * temporal),
                std::vector<float>(output.Data(), output.Data() + data.size() * temporal));
    }
  }
}

TEST(ProcessorTest, PatchImageRejectsInvalidVideoGeometryBeforeAllocation) {
  float data{};
  ortc::Tensor<float> input({3, 4, 6, 3}, &data);
  ortc::Tensor<float> output(&CppAllocator::Instance());
  ortc::Tensor<int64_t> grid(&CppAllocator::Instance());
  for (int64_t patch : {0, -1, 2}) {
    PatchImage operation;
    ASSERT_TRUE(
        operation.Init(std::map<std::string, std::variant<int64_t>>{{"patch_size", patch}, {"merge_size", int64_t{2}}})
            .IsOk());
    EXPECT_FALSE(operation.Compute(input, output, grid).IsOk());
    EXPECT_FALSE(static_cast<bool>(output));
    EXPECT_FALSE(static_cast<bool>(grid));
  }
}

TEST(ProcessorTest, RawFramesUseSharedTransformsBeforeTemporalPacking) {
  const char* definition = R"({"processor":{"transforms":[
    {"operation":{"name":"rescale","type":"Rescale"}},
    {"operation":{"name":"normalize","type":"Normalize","attrs":{"mean":[0.5,0.5,0.5],"std":[0.5,0.5,0.5]}}},
    {"operation":{"name":"patch","type":"PatchImage","attrs":{"patch_size":1,"temporal_patch_size":2,"merge_size":2}}}
  ]}})";
  OrtxObjectPtr<OrtxProcessor> processor;
  ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), definition), kOrtxOK);
  std::vector<uint8_t> first(48), second(48), third(48);
  for (size_t i = 0; i < first.size(); i += 3) {
    first[i] = 255;
    first[i + 1] = 128;
    second[i + 1] = 255;
    second[i + 2] = 128;
    third[i] = 64;
    third[i + 1] = 192;
    third[i + 2] = 255;
  }
  const OrtxFrame descriptors[] = {{first.data(), first.size(), 4, 4, 12, 0},
                                   {second.data(), second.size(), 4, 4, 12, 0.5},
                                   {third.data(), third.size(), 4, 4, 12, 0.8}};
  OrtxObjectPtr<OrtxRawFrames> frames;
  ASSERT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), descriptors, 3, nullptr), kOrtxOK);
  OrtxObjectPtr<OrtxTensorResult> result;
  ASSERT_EQ(OrtxFramesPreProcess(processor.get(), frames.get(), nullptr, result.ToBeAssigned()), kOrtxOK)
      << OrtxGetLastErrorMessage();
  OrtxObjectPtr<OrtxTensor> tensor;
  ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned()), kOrtxOK);
  const void* raw{};
  const int64_t* shape{};
  size_t rank{};
  ASSERT_EQ(OrtxGetTensorData(tensor.get(), &raw, &shape, &rank), kOrtxOK);
  ASSERT_EQ(rank, 2);
  ASSERT_EQ(shape[0], 32);
  ASSERT_EQ(shape[1], 6);
  const auto* data = static_cast<const float*>(raw);
  const float middle = (128.f / 255.f - 0.5f) / 0.5f;
  const float expected[] = {1.f, -1.f, middle, 1.f, -1.f, middle};
  for (size_t row = 0; row < 16; ++row)
    for (size_t column = 0; column < 6; ++column) EXPECT_FLOAT_EQ(data[row * 6 + column], expected[column]);
  for (size_t row = 16; row < 32; ++row)
    for (size_t column = 0; column < 6; ++column)
      EXPECT_FLOAT_EQ(data[row * 6 + column], (static_cast<float>(third[column / 2]) / 255.f - 0.5f) / 0.5f);
  ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned()), kOrtxOK);
  ASSERT_EQ(OrtxGetTensorData(tensor.get(), &raw, &shape, &rank), kOrtxOK);
  const auto* grid = static_cast<const int64_t*>(raw);
  EXPECT_EQ(std::vector<int64_t>(grid, grid + 3), (std::vector<int64_t>{2, 4, 4}));
  OrtxObjectPtr<OrtxProcessor> image_processor;
  ASSERT_EQ(OrtxCreateProcessor(image_processor.ToBeAssigned(), "data/processor/clip_image.json"), kOrtxOK);
  OrtxTensorResult* rejected{};
  EXPECT_EQ(OrtxFramesPreProcess(image_processor.get(), frames.get(), nullptr, &rejected), kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
}

TEST(ProcessorTest, RawFramesValidateStorageWithoutReadingPixels) {
  const auto* unreadable = reinterpret_cast<const void*>(uintptr_t{1});
  OrtxFrame descriptors[] = {{unreadable, 14, 2, 2, 8, 0}, {unreadable, 14, 2, 2, 8, 1}};
  size_t bytes = 99;
  EXPECT_EQ(OrtxValidateRawFrames(descriptors, 2, nullptr, &bytes), kOrtxOK);
  EXPECT_EQ(bytes, 24);
  descriptors[1].row_stride = 5;
  EXPECT_EQ(OrtxValidateRawFrames(descriptors, 2, nullptr, &bytes), kOrtxErrorInvalidArgument);
  EXPECT_EQ(bytes, 0);
}

TEST(ProcessorTest, RawFramesResolvedGeometryDoesNotMutateTheProcessor) {
  const char* definition = R"({"processor":{"transforms":[
    {"operation":{"name":"resize","type":"Resize","attrs":{"height":2,"width":2,"smart_resize":1,
      "min_pixels":4,"max_pixels":4,"patch_size":1,"merge_size":2}}},
    {"operation":{"name":"rescale","type":"Rescale"}},
    {"operation":{"name":"patch","type":"PatchImage","attrs":{"patch_size":1,"temporal_patch_size":2,"merge_size":2}}}
  ]}})";
  OrtxObjectPtr<OrtxProcessor> processor;
  ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), definition), kOrtxOK);
  const std::array<uint8_t, 12> pixels{};
  const OrtxFrame descriptors[] = {{pixels.data(), pixels.size(), 2, 2, 6, 0},
                                   {pixels.data(), pixels.size(), 2, 2, 6, 1}};
  OrtxObjectPtr<OrtxRawFrames> frames;
  ASSERT_EQ(OrtxCreateRawFrames(frames.ToBeAssigned(), descriptors, 2, nullptr), kOrtxOK);
  const OrtxFramePreProcessOptions resolved{sizeof(OrtxFramePreProcessOptions), 4, 6};
  for (const auto* options : std::array<const OrtxFramePreProcessOptions*, 3>{nullptr, &resolved, nullptr}) {
    OrtxObjectPtr<OrtxTensorResult> result;
    ASSERT_EQ(OrtxFramesPreProcess(processor.get(), frames.get(), options, result.ToBeAssigned()), kOrtxOK)
        << OrtxGetLastErrorMessage();
    OrtxObjectPtr<OrtxTensor> tensor;
    ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned()), kOrtxOK);
    const void* data{};
    const int64_t* shape{};
    size_t rank{};
    ASSERT_EQ(OrtxGetTensorData(tensor.get(), &data, &shape, &rank), kOrtxOK);
    const auto* grid = static_cast<const int64_t*>(data);
    EXPECT_EQ(std::vector<int64_t>(grid, grid + 3),
              (options ? std::vector<int64_t>{1, 4, 6} : std::vector<int64_t>{1, 2, 2}));
  }
  OrtxTensorResult* rejected{};
  const size_t short_options_size = sizeof(size_t);
  EXPECT_EQ(OrtxFramesPreProcess(processor.get(), frames.get(),
                                 reinterpret_cast<const OrtxFramePreProcessOptions*>(&short_options_size), &rejected),
            kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
  const OrtxFramePreProcessOptions invalid{sizeof(OrtxFramePreProcessOptions), 0, 6};
  EXPECT_EQ(OrtxFramesPreProcess(processor.get(), frames.get(), &invalid, &rejected), kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
}

TEST(ProcessorTest, ResizeUsesTensorCoefficientsWithoutChangingImageDefaults) {
  std::vector<uint8_t> pixels(11 * 19 * 3);
  for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i * 37 + 19);
  ortc::Tensor<uint8_t> input({11, 19, 3}, pixels.data());
  ortc::Tensor<uint8_t> output(&CppAllocator::Instance());
  Resize operation;
  std::map<std::string, std::variant<int64_t, std::string>> attrs{
      {"height", int64_t{7}}, {"width", int64_t{13}}, {"interpolation", std::string{"CUBIC"}}};
  ASSERT_TRUE(operation.Init(attrs).IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  EXPECT_EQ(output.Data()[(4 * 13 + 6) * 3], 135);
  attrs["coefficient_type"] = std::string{"int16"};
  ASSERT_TRUE(operation.Init(attrs).IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  // Independent pinned tensor-resize reference; the legacy PIL byte is 135.
  EXPECT_EQ(output.Data()[(4 * 13 + 6) * 3], 136);
  attrs["coefficient_type"] = std::string{"int32"};
  ASSERT_TRUE(operation.Init(attrs).IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  EXPECT_EQ(output.Data()[(4 * 13 + 6) * 3], 135);
  attrs["coefficient_type"] = std::string{"float"};
  EXPECT_FALSE(operation.Init(attrs).IsOk());
}

TEST(ProcessorTest, ResizeOpenCVCubicPreservesBordersAndRoundsOnce) {
  std::array<uint8_t, 6> pixels{0, 0, 0, 255, 255, 255};
  ortc::Tensor<uint8_t> input({1, 2, 3}, pixels.data());
  ortc::Tensor<uint8_t> output(&CppAllocator::Instance());
  Resize operation;
  using Attributes = std::map<std::string, std::variant<int64_t, std::string>>;
  Attributes attrs{{"height", int64_t{1}}, {"width", int64_t{4}}, {"interpolation", std::string{"CUBIC_OPENCV"}}};
  ASSERT_TRUE(operation.Init(attrs).IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  EXPECT_EQ(std::vector<uint8_t>(output.Data(), output.Data() + 12),
            (std::vector<uint8_t>{0, 0, 0, 58, 58, 58, 197, 197, 197, 255, 255, 255}));
  pixels = {0, 1, 254, 1, 2, 255};
  attrs["width"] = int64_t{1};
  ASSERT_TRUE(operation.Init(attrs).IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  EXPECT_EQ(std::vector<uint8_t>(output.Data(), output.Data() + 3), (std::vector<uint8_t>{0, 2, 254}));
}

TEST(ProcessorTest, ResizeOpenCVCubicMatchesPinnedSourceDownsample) {
  std::vector<uint8_t> pixels(3 * 5 * 3);
  for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i * 47 + 13);
  ortc::Tensor<uint8_t> input({3, 5, 3}, pixels.data());
  ortc::Tensor<uint8_t> output(&CppAllocator::Instance());
  Resize operation;
  ASSERT_TRUE(operation
                  .Init(std::map<std::string, std::variant<int64_t, std::string>>{
                      {"height", int64_t{2}}, {"width", int64_t{3}}, {"interpolation", std::string{"CUBIC_OPENCV"}}})
                  .IsOk());
  ASSERT_TRUE(operation.Compute(input, output).IsOk());
  // OpenCV 4.12.0 INTER_CUBIC with floating-coefficient acceleration.
  EXPECT_EQ(std::vector<uint8_t>(output.Data(), output.Data() + 18),
            (std::vector<uint8_t>{88, 139, 140, 85, 65, 121, 88, 138, 118, 117, 167, 180, 190, 170, 19, 116, 167, 92}));
}

TEST(ProcessorTest, ResizeRejectsUnrepresentableFrameGeometryBeforePixelAccess) {
  std::array<uint8_t, 3> pixel{};
  Resize operation;
  for (const auto& shape :
       std::vector<std::vector<int64_t>>{{0, 1, 3},
                                         {1, 0, 3},
                                         {static_cast<int64_t>((std::numeric_limits<int>::max)()) + 1, 1, 3},
                                         {1, static_cast<int64_t>(UINT32_MAX) + 2, 3},
                                         {static_cast<int64_t>(UINT32_MAX) + 2, 1, 3},
                                         {1, 1, static_cast<int64_t>(UINT32_MAX) + 4}}) {
    ortc::Tensor<uint8_t> output(&CppAllocator::Instance());
    ortc::Tensor<uint8_t> input(shape, pixel.data());
    EXPECT_EQ(operation.Compute(input, output).Code(), kOrtxErrorInvalidArgument);
    EXPECT_FALSE(static_cast<bool>(output));
  }
}

TEST(ProcessorTest, TestPhi3VImageProcessing) {
  auto [input_data, n_data] = ort_extensions::LoadRawImages(test_image_paths, test_image_count);

  auto proc = OrtxObjectPtr<ImageProcessor>(OrtxCreateProcessor, "data/processor/phi_3_image.json");
  ortc::Tensor<float>* pixel_values;
  ortc::Tensor<int64_t>* image_sizes;
  ortc::Tensor<int64_t>* num_img_tokens;

  auto [status, r] = proc->PreProcess(ort_extensions::span(input_data.get(), (size_t)n_data), &pixel_values,
                                      &image_sizes, &num_img_tokens);

  ASSERT_TRUE(status.IsOk());
  int64_t expected_image_size[] = {1344, 1344, 1008, 1344, 1008, 1680};
  int64_t expected_num_token[] = {2509, 1921, 2353};

  ASSERT_EQ(pixel_values->Shape(), std::vector<int64_t>({3, 17, 3, 336, 336}));
  ASSERT_EQ(image_sizes->Shape(), std::vector<int64_t>({3, 2}));
  ASSERT_EQ(num_img_tokens->Shape(), std::vector<int64_t>({3, 1}));

  // compare the image sizes
  for (size_t i = 0; i < 3; i++) {
    ASSERT_EQ(image_sizes->Data()[i * 2], expected_image_size[i * 2]);
    ASSERT_EQ(image_sizes->Data()[i * 2 + 1], expected_image_size[i * 2 + 1]);
    ASSERT_EQ(num_img_tokens->Data()[i], expected_num_token[i]);
  }

  proc->ClearOutputs(&r);
}

TEST(ProcessorTest, TestCLIPImageProcessing) {
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), test_image_paths, test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/clip_image.json");
  if (err != kOrtxOK) {
    std::cout << "Error: " << OrtxGetLastErrorMessage() << std::endl;
  }
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  OrtxTensor* tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, &tensor);
  ASSERT_EQ(err, kOrtxOK);

  const float* data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor, reinterpret_cast<const void**>(&data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 4);
}

TEST(ProcessorTest, TestMLlamaImageProcessing) {
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), test_image_paths, test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/mllama/llama_3_image.json");
  if (err != kOrtxOK) {
    std::cout << "Error: " << OrtxGetLastErrorMessage() << std::endl;
  }
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 5);

  err = OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const int64_t* int_data{};
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&int_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 2);
  ASSERT_EQ(std::vector<int64_t>(int_data, int_data + 3), std::vector<int64_t>({6, 6, 1}));

  err = OrtxTensorResultGetAt(result.get(), 2, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&int_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 2);
  ASSERT_EQ(std::vector<int64_t>(shape, shape + num_dims), std::vector<int64_t>({3, 4}));

  err = OrtxTensorResultGetAt(result.get(), 3, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&int_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 2);
  ASSERT_EQ(std::vector<int64_t>(int_data, int_data + 3), std::vector<int64_t>({4, 4, 1}));
}

TEST(ProcessorTest, TestMLlamaNonSquareTileSizeRejected) {
  OrtxObjectPtr<OrtxProcessor> processor;
  extError_t err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/mllama/llama_3_image_nonsquare.json");
  ASSERT_NE(err, kOrtxOK) << "Non-square tile size must be rejected by Llama3ImageTransform::Init";
}

TEST(ProcessorTest, TestMLlamaMissingMaxImageTilesRejected) {
  OrtxObjectPtr<OrtxProcessor> processor;
  extError_t err =
      OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/mllama/llama_3_image_missing_max_tiles.json");
  ASSERT_NE(err, kOrtxOK) << "Missing 'max_image_tiles' must be rejected by Llama3ImageTransform::Init";
}

TEST(ProcessorTest, TestMLlamaMissingSizeRejected) {
  OrtxObjectPtr<OrtxProcessor> processor;
  extError_t err =
      OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/mllama/llama_3_image_missing_size.json");
  ASSERT_NE(err, kOrtxOK) << "Missing 'size' must be rejected by Llama3ImageTransform::Init";
}

TEST(ProcessorTest, TestPhi4VisionProcessor) {
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), test_image_paths, test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/models/phi-4/vision_processor.json");
  if (err != kOrtxOK) {
    std::cout << "Error: " << OrtxGetLastErrorMessage() << std::endl;
  }

  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensor> tensor;
  // embedding data (float32)
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const float* data{};
  const int64_t* int_data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(std::vector<int64_t>(shape, shape + num_dims), std::vector<int64_t>({3, 10, 3, 448, 448}));
  EXPECT_TRUE((data[0] > -0.30f) && (data[0] < -0.29f));

  // image sizes (int64_t)
  err = OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&int_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(std::vector<int64_t>(shape, shape + num_dims), std::vector<int64_t>({3, 2}));
  EXPECT_EQ(std::vector<int64_t>(int_data, int_data + 6), std::vector<int64_t>({1344, 1344, 896, 1344, 448, 896}));

  // mask data (float32)
  err = OrtxTensorResultGetAt(result.get(), 2, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(std::vector<int64_t>(shape, shape + num_dims), std::vector<int64_t>({3, 10, 32, 32}));
  EXPECT_FLOAT_EQ(data[0], 1.0f);

  // num tokens (int64_t)
  err = OrtxTensorResultGetAt(result.get(), 3, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&int_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(std::vector<int64_t>(shape, shape + num_dims), std::vector<int64_t>({3, 1}));
  EXPECT_EQ(std::vector<int64_t>(int_data, int_data + 3), std::vector<int64_t>({2625, 1841, 735}));
}

TEST(ProcessorTest, TestSmartResizeMatchesHuggingFace) {
  // LFM2-VL settings; expected sizes are from transformers' Lfm2VlImageProcessor.smart_resize
  Resize resize;
  AttrDict attrs = {{"smart_resize", int64_t{1}},
                    {"min_pixels", int64_t{65536}},
                    {"max_pixels", int64_t{262144}},
                    {"patch_size", int64_t{16}},
                    {"merge_size", int64_t{2}}};
  ASSERT_TRUE(resize.Init(attrs).IsOk());
  EXPECT_EQ(resize.smart_resize(400, 500), std::make_tuple(int64_t{384}, int64_t{512}));  // 400 / 32 = 12.5 -> 12
  EXPECT_EQ(resize.smart_resize(17, 30), std::make_tuple(int64_t{224}, int64_t{352}));    // no truncation before ceil

  // A zero factor would divide by zero in smart_resize
  EXPECT_FALSE(Resize().Init(AttrDict{{"patch_size", int64_t{0}}}).IsOk());
  EXPECT_FALSE(Resize().Init(AttrDict{{"merge_size", int64_t{0}}}).IsOk());
}

TEST(ProcessorTest, TestQwen2_5VLImageProcessing) {
  const char* qwen_test_image_path[] = {"data/processor/australia.jpg"};
  const size_t qwen_test_image_count = 1;

  // Load Image
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), qwen_test_image_path, qwen_test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  // Create Processor
  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/qwen2.5vl/vision_processor.json");
  ASSERT_EQ(err, kOrtxOK);

  // Run Processor
  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // Extract tensor
  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* cpp_data{};
  const int64_t* shape{};
  size_t num_dims{};
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&cpp_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);

  // Expect 3 Dimensions
  ASSERT_EQ(num_dims, 3ULL);

  // Read the expected output from file
  std::filesystem::path expected_pixel_values_output_path = "data/qwen2.5vl/pixel_values_reference.txt";
  std::ifstream ref(expected_pixel_values_output_path);
  ASSERT_TRUE(ref.is_open()) << "Could not open reference output file.";

  std::vector<float> reference;
  reference.reserve(1000);

  std::string line;
  while (std::getline(ref, line)) {
    reference.push_back(std::stof(line));
  }

  ref.close();
  ASSERT_EQ(reference.size(), 1000) << "Reference float count does not match C++ output count.";

  // Compute MSE
  double mse = 0.0;
  for (size_t i = 0; i < 1000; i++) {
    double diff = static_cast<double>(cpp_data[i]) - static_cast<double>(reference[i]);
    mse += diff * diff;
  }
  mse /= 1000;

  ASSERT_LE(mse, 1e-3);
}

TEST(ProcessorTest, TestQwen3VLImageProcessing) {
  const char* qwen_test_image_path[] = {"data/processor/australia.jpg"};
  const size_t qwen_test_image_count = 1;

  // Load Image
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), qwen_test_image_path, qwen_test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  // Create Processor with Qwen3-VL config (patch_size=16 vs 14 for Qwen2.5-VL)
  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/qwen3vl/vision_processor.json");
  ASSERT_EQ(err, kOrtxOK);

  // Run Processor
  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // Extract pixel_values tensor
  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* cpp_data{};
  const int64_t* shape{};
  size_t num_dims{};
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&cpp_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);

  // Expect 3 Dimensions: [num_patches, patch_dim]
  ASSERT_EQ(num_dims, 3ULL);

  // Qwen3-VL uses patch_size=16, so patch_dim = 3 * 2 * 16 * 16 = 1536
  // (vs Qwen2.5-VL's 3 * 2 * 14 * 14 = 1176)
  int64_t patch_dim = shape[2];
  ASSERT_EQ(patch_dim, 1536);
}

TEST(ProcessorTest, ResolvedImagesUsePerImageGeometryAndCheckSources) {
  const char* paths[] = {"data/processor/australia.jpg", "data/processor/australia.jpg"};
  OrtxObjectPtr<OrtxRawImages> images;
  ASSERT_EQ(OrtxLoadImages(images.ToBeAssigned(), paths, 2, nullptr), kOrtxOK);
  OrtxObjectPtr<OrtxProcessor> processor;
  ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), "data/qwen3vl/vision_processor.json"), kOrtxOK);
  std::array<OrtxImagePreProcessOptions, 2> options{{
      {sizeof(OrtxImagePreProcessOptions), 876, 1300, 64, 96},
      {sizeof(OrtxImagePreProcessOptions), 876, 1300, 96, 64},
  }};
  OrtxObjectPtr<OrtxTensorResult> result;
  ASSERT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), options.size(),
                                           result.ToBeAssigned()),
            kOrtxOK)
      << OrtxGetLastErrorMessage();
  OrtxObjectPtr<OrtxTensor> grid;
  ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 1, grid.ToBeAssigned()), kOrtxOK);
  const int64_t* data{};
  const int64_t* shape{};
  size_t rank{};
  ASSERT_EQ(OrtxGetTensorData(grid.get(), reinterpret_cast<const void**>(&data), &shape, &rank), kOrtxOK);
  ASSERT_EQ(rank, 3u);
  ASSERT_EQ(shape[0], 2);
  ASSERT_EQ(shape[1], 1);
  ASSERT_EQ(shape[2], 3);
  const std::array<int64_t, 6> expected{1, 4, 6, 1, 6, 4};
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), data));
  OrtxTensorResult* rejected{};
  EXPECT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), 1, &rejected),
            kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
  options[1].source_width = 1299;
  EXPECT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), options.size(), &rejected),
            kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
  options[1].source_width = 1300;
  options[1].height = 0;
  EXPECT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), options.size(), &rejected),
            kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
  EXPECT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), nullptr, options.size(), &rejected),
            kOrtxErrorInvalidArgument);
  EXPECT_EQ(rejected, nullptr);
  options[1].height = 96;
  for (size_t size : {sizeof(OrtxImagePreProcessOptions) - 1, sizeof(OrtxImagePreProcessOptions) + 8}) {
    options[1].struct_size = size;
    EXPECT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), options.size(), &rejected),
              kOrtxErrorInvalidArgument);
    EXPECT_EQ(rejected, nullptr);
  }
}

TEST(ProcessorTest, ResolvedImagesPreservePortraitAndLandscapePixelsWhenStacked) {
  const char* definition = R"({"processor":{"transforms":[
    {"operation":{"name":"decode","type":"DecodeImage"}},
    {"operation":{"name":"rgb","type":"ConvertRGB"}},
    {"operation":{"name":"resize","type":"Resize","attrs":{"height":2,"width":2}}},
    {"operation":{"name":"rescale","type":"Rescale"}}
  ]}})";
  const char* paths[] = {"data/processor/australia.jpg", "data/processor/australia.jpg"};
  OrtxObjectPtr<OrtxRawImages> images, single;
  OrtxObjectPtr<OrtxProcessor> processor;
  ASSERT_EQ(OrtxLoadImages(images.ToBeAssigned(), paths, 2, nullptr), kOrtxOK);
  ASSERT_EQ(OrtxLoadImages(single.ToBeAssigned(), paths, 1, nullptr), kOrtxOK);
  ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), definition), kOrtxOK);
  std::array<OrtxImagePreProcessOptions, 2> options{{
      {sizeof(OrtxImagePreProcessOptions), 876, 1300, 2, 4},
      {sizeof(OrtxImagePreProcessOptions), 876, 1300, 4, 2},
  }};
  for (int order = 0; order < 2; ++order) {
    OrtxObjectPtr<OrtxTensorResult> result;
    ASSERT_EQ(OrtxImagePreProcessWithOptions(processor.get(), images.get(), options.data(), options.size(),
                                             result.ToBeAssigned()),
              kOrtxOK)
        << OrtxGetLastErrorMessage();
    OrtxObjectPtr<OrtxTensor> tensor;
    ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned()), kOrtxOK);
    const void* batch_data{};
    const int64_t* shape{};
    size_t rank{};
    ASSERT_EQ(OrtxGetTensorData(tensor.get(), &batch_data, &shape, &rank), kOrtxOK);
    ASSERT_EQ(rank, 4u);
    ASSERT_EQ(std::vector<int64_t>(shape, shape + rank), (std::vector<int64_t>{2, 4, 4, 3}));
    for (size_t image = 0; image < options.size(); ++image) {
      OrtxObjectPtr<OrtxTensorResult> expected;
      ASSERT_EQ(
          OrtxImagePreProcessWithOptions(processor.get(), single.get(), &options[image], 1, expected.ToBeAssigned()),
          kOrtxOK);
      OrtxObjectPtr<OrtxTensor> expected_tensor;
      ASSERT_EQ(OrtxTensorResultGetAt(expected.get(), 0, expected_tensor.ToBeAssigned()), kOrtxOK);
      const void* expected_data{};
      ASSERT_EQ(OrtxGetTensorData(expected_tensor.get(), &expected_data, &shape, &rank), kOrtxOK);
      ASSERT_EQ(rank, 4u);
      ASSERT_EQ(shape[0], 1);
      ASSERT_EQ(shape[1], options[image].height);
      ASSERT_EQ(shape[2], options[image].width);
      ASSERT_EQ(shape[3], 3);
      for (int64_t y = 0; y < 4; ++y) {
        for (int64_t x = 0; x < 4; ++x) {
          for (int64_t channel = 0; channel < 3; ++channel) {
            const float value = y < shape[1] && x < shape[2]
                                    ? static_cast<const float*>(expected_data)[(y * shape[2] + x) * 3 + channel]
                                    : 0;
            EXPECT_EQ(static_cast<const float*>(batch_data)[image * 48 + (y * 4 + x) * 3 + channel], value);
          }
        }
      }
    }
    std::swap(options[0], options[1]);
  }
}

TEST(ProcessorTest, TestGemma4ImageProcessing) {
  // Use a single test image to verify the Gemma 4 vision preprocessing pipeline:
  // DecodeImage -> Gemma4ImageTransform (aspect-ratio resize + patchify + position IDs)
  const char* image_path[] = {"data/processor/australia.jpg"};

  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), image_path, 1, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/models/gemma-4/image_processor.json");
  if (err != kOrtxOK) {
    std::cout << "Error: " << OrtxGetLastErrorMessage() << std::endl;
  }
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // Output 0: pixel_values — float (batch, max_patches, patch_dim)
  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* pv_data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&pv_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 3ULL);  // (batch, max_patches, patch_dim)
  ASSERT_EQ(shape[0], 1);     // single image
  // Default max_patches = 280 * 9 = 2520
  constexpr int64_t kMaxPatches = 280 * 9;
  constexpr int64_t kPatchDim = 16 * 16 * 3;  // 768
  ASSERT_EQ(shape[1], kMaxPatches);
  ASSERT_EQ(shape[2], kPatchDim);

  // Float-domain bicubic can produce values slightly outside [0, 1] due to
  // overshoot (matching torchvision/HF behavior).  Verify the range is reasonable.
  bool all_in_range = true;
  for (int64_t i = 0; i < std::min<int64_t>(shape[1] * shape[2], 10000); ++i) {
    if (pv_data[i] < -0.5f || pv_data[i] > 1.5f) {
      all_in_range = false;
      break;
    }
  }
  EXPECT_TRUE(all_in_range) << "Pixel values should be in [-0.5, 1.5] (bicubic overshoot allowed)";

  // Verify pixel values match HuggingFace Gemma4ImageProcessor output.
  // Reference: HF transformers Gemma4ImageProcessor on australia.jpg (1300x876).
  // Patch 0 is in a uniform region, so uint8 and float-domain values match closely.
  // NOTE: Reference values are exact 1/255 multiples captured from HF's uint8 path.
  // The float-domain resize can differ by up to ~2e-3 in uniform regions because
  // coefficient precomputation differs slightly from Pillow's integer rounding.
  // Patch 0, first 10 values (HWC order within each patch):
  const float kPatch0Expected[] = {0.18823531f, 0.05490196f, 0.01960784f, 0.18823531f, 0.05490196f,
                                   0.01960784f, 0.18823531f, 0.05490196f, 0.01960784f, 0.18823531f};
  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(pv_data[i], kPatch0Expected[i], 2e-3f) << "Patch 0, value " << i << " mismatch vs HF reference";
  }
  // Patch 1, first 10 values:
  const float kPatch1Expected[] = {0.18039216f, 0.04705883f, 0.01176471f, 0.18039216f, 0.04705883f,
                                   0.01176471f, 0.17647059f, 0.04313726f, 0.00784314f, 0.17647059f};
  const float* patch1 = pv_data + kPatchDim;  // start of patch 1
  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(patch1[i], kPatch1Expected[i], 2e-3f) << "Patch 1, value " << i << " mismatch vs HF reference";
  }

  // Output 1: position_ids — int64 (batch, max_patches, 2)
  err = OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const int64_t* pos_data{};
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&pos_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 3ULL);  // (batch, max_patches, 2)
  ASSERT_EQ(shape[1], kMaxPatches);
  ASSERT_EQ(shape[2], 2);

  // Verify position IDs match HF reference.
  // Patch 0: (x=0, y=0), Patch 1: (x=1, y=0)  — HF uses meshgrid(arange(pw), arange(ph), indexing="xy")
  EXPECT_EQ(pos_data[0], 0);  // patch 0 x
  EXPECT_EQ(pos_data[1], 0);  // patch 0 y
  EXPECT_EQ(pos_data[2], 1);  // patch 1 x
  EXPECT_EQ(pos_data[3], 0);  // patch 1 y

  // Derive the expected number of real patches from num_soft_tokens.
  // Each soft token maps to pooling_kernel_size^2 = 9 patches.
  // Read num_soft_tokens early (output 2) to compute expected real patch count.
  OrtxObjectPtr<OrtxTensor> nst_tensor;
  err = OrtxTensorResultGetAt(result.get(), 2, nst_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const int64_t* nst_peek{};
  const int64_t* nst_shape_peek{};
  size_t nst_dims_peek{};
  err = OrtxGetTensorData(nst_tensor.get(), reinterpret_cast<const void**>(&nst_peek), &nst_shape_peek, &nst_dims_peek);
  ASSERT_EQ(err, kOrtxOK);
  int64_t expected_real_patches = nst_peek[0] * 9;  // pooling_kernel_size^2
  ASSERT_GT(expected_real_patches, 0);
  ASSERT_LE(expected_real_patches, kMaxPatches);

  // Verify that positions beyond the real patches are (-1, -1) padding.
  for (int64_t i = expected_real_patches; i < kMaxPatches; ++i) {
    EXPECT_EQ(pos_data[i * 2], -1) << "Padding position " << i << " x should be -1";
    EXPECT_EQ(pos_data[i * 2 + 1], -1) << "Padding position " << i << " y should be -1";
  }

  // Verify last real patch position matches HF: (59, 38)
  EXPECT_EQ(pos_data[(expected_real_patches - 1) * 2], 59);
  EXPECT_EQ(pos_data[(expected_real_patches - 1) * 2 + 1], 38);

  // Output 2: num_soft_tokens — verify exact value from HF reference (260).
  ASSERT_EQ(nst_dims_peek, 2ULL);
  ASSERT_EQ(nst_shape_peek[0], 1);
  EXPECT_EQ(nst_peek[0], 260) << "num_soft_tokens should be 260 for australia.jpg (HF reference)";
}

TEST(ProcessorTest, TestGemma4UnifiedImageProcessing) {
  // gemma-4-12B "unified" (encoder-free) vision preprocessing.
  //
  // The unified model consumes 48px MERGED patches (patch_dim = 48*48*3 = 6912)
  // directly, with no SigLIP encoder to pool 3x3 teacher patches. HuggingFace
  // produces these via (16px patchify -> 3x3 patches_merge). The independent
  // teacher-merge oracle below validates the ordering; this smoke test uses
  // Gemma4ImageTransform with patch_size=48, pooling_kernel_size=1.
  //
  // This test verifies the 6912-dim contract and native-config consistency
  // for the top-left sub-block. It is not an independent HF parity comparison.
  const char* image_path[] = {"data/processor/australia.jpg"};

  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), image_path, 1, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  // --- unified config: 48px merged patches ---
  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/models/gemma-4-unified/image_processor.json");
  if (err != kOrtxOK) {
    std::cout << "Error: " << OrtxGetLastErrorMessage() << std::endl;
  }
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* pv_data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&pv_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 3ULL);
  ASSERT_EQ(shape[0], 1);
  constexpr int64_t kMaxSoftTokens = 280;
  constexpr int64_t kMergedPatchDim = 48 * 48 * 3;  // 6912
  ASSERT_EQ(shape[1], kMaxSoftTokens);
  ASSERT_EQ(shape[2], kMergedPatchDim);

  // position_ids — merged 48-grid coordinates.
  err = OrtxTensorResultGetAt(result.get(), 1, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const int64_t* pos_data{};
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&pos_data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  // Guard the raw pos_data indexing below against an unexpected layout.
  ASSERT_EQ(num_dims, 3ULL);  // (batch, max_soft_tokens, 2)
  ASSERT_EQ(shape[0], 1);
  ASSERT_EQ(shape[1], kMaxSoftTokens);
  ASSERT_EQ(shape[2], 2);
  EXPECT_EQ(pos_data[0], 0);  // patch 0 x
  EXPECT_EQ(pos_data[1], 0);  // patch 0 y

  // num_soft_tokens: merged count = teacher-grid / 9. For australia.jpg the
  // teacher grid is 60x39 -> merged 20x13 = 260 (same value as the standard
  // config, which reports it before pooling).
  OrtxObjectPtr<OrtxTensor> nst_tensor;
  err = OrtxTensorResultGetAt(result.get(), 2, nst_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const int64_t* nst{};
  const int64_t* nst_shape{};
  size_t nst_dims{};
  err = OrtxGetTensorData(nst_tensor.get(), reinterpret_cast<const void**>(&nst), &nst_shape, &nst_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(nst_dims, 2ULL);  // (batch, 1)
  ASSERT_EQ(nst_shape[0], 1);
  EXPECT_EQ(nst[0], 260) << "merged soft-token count for australia.jpg (HF reference)";
  const int64_t num_merged = nst[0];
  // Value must be within the padded grid before it indexes pos_data below.
  ASSERT_GT(num_merged, 0);
  ASSERT_LE(num_merged, kMaxSoftTokens);
  // Last real merged patch position: (20-1, 13-1) = (19, 12).
  EXPECT_EQ(pos_data[(num_merged - 1) * 2], 19);
  EXPECT_EQ(pos_data[(num_merged - 1) * 2 + 1], 12);
  // Padding beyond real patches is (-1, -1).
  for (int64_t i = num_merged; i < kMaxSoftTokens; ++i) {
    EXPECT_EQ(pos_data[i * 2], -1);
    EXPECT_EQ(pos_data[i * 2 + 1], -1);
  }

  // Copy merged patch 0 out now: the tensor's backing buffer is owned by the
  // first result, and reusing `tensor`/running the teacher config below would
  // rebind pv_data, so snapshot it into an independent buffer first.
  std::vector<float> merged_patch0(pv_data, pv_data + kMergedPatchDim);

  // --- standard config: 16px teacher patches ---
  OrtxObjectPtr<OrtxProcessor> teacher_proc;
  err = OrtxCreateProcessor(teacher_proc.ToBeAssigned(), "data/models/gemma-4/image_processor.json");
  ASSERT_EQ(err, kOrtxOK);
  OrtxObjectPtr<OrtxTensorResult> teacher_result;
  err = OrtxImagePreProcess(teacher_proc.get(), raw_images.get(), teacher_result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  OrtxObjectPtr<OrtxTensor> teacher_tensor;
  err = OrtxTensorResultGetAt(teacher_result.get(), 0, teacher_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);
  const float* teacher_pv{};
  const int64_t* teacher_shape{};
  size_t teacher_dims{};
  err = OrtxGetTensorData(teacher_tensor.get(), reinterpret_cast<const void**>(&teacher_pv), &teacher_shape,
                          &teacher_dims);
  ASSERT_EQ(err, kOrtxOK);

  // Merged patch 0 is the top-left 48x48 image block, HWC. Its top-left 16x16
  // sub-block must equal teacher patch 0 (also the top-left 16x16 block, HWC).
  //   merged flat index: ((r*48 + col)*3 + c)   for r,col in [0,16)
  //   teacher flat index: ((r*16 + col)*3 + c)
  constexpr int64_t kTeacherPatchDim = 16 * 16 * 3;  // 768
  // Guard the raw indexing below against an unexpected teacher tensor layout.
  ASSERT_EQ(teacher_dims, 3ULL);   // (batch, num_patches, patch_dim)
  ASSERT_GE(teacher_shape[1], 1);  // at least patch 0
  ASSERT_EQ(teacher_shape[2], kTeacherPatchDim);
  for (int64_t r = 0; r < 16; ++r) {
    for (int64_t col = 0; col < 16; ++col) {
      for (int64_t c = 0; c < 3; ++c) {
        float m = merged_patch0[(r * 48 + col) * 3 + c];
        float t = teacher_pv[(r * 16 + col) * 3 + c];
        ASSERT_NEAR(m, t, 1e-6f) << "merged vs teacher mismatch at r=" << r << " col=" << col << " c=" << c;
      }
    }
  }
}

TEST(ProcessorTest, TestGemma4UnifiedImageTeacherMergeOracle) {
  // Independent index oracle from transformers SHA
  // c3cd9d06f9140b1e6742174bd90fb712027458ba,
  // image_processing_gemma4_unified.py:108-119,139-210.
  // CHW -> teacher HWC; sorted kernels reshape (l,ky,kx,y,x,c)
  // then permute (l,ky,y,kx,x,c). No native teacher transform is used.
  Gemma4ImageTransform op;
  ASSERT_TRUE(
      op.Init(
            AttrDict{{"patch_size", int64_t{48}}, {"pooling_kernel_size", int64_t{1}}, {"max_soft_tokens", int64_t{5}}})
          .IsOk());
  const auto size = Gemma4ImageTransform::GetAspectRatioPreservingSize(96, 96, 48, 5, 1);
  ASSERT_EQ(size.first, 96);
  ASSERT_EQ(size.second, 96);  // sqrt(5/4)*96 rounds down to 96: no resize.
  std::vector<uint8_t> source(96 * 96 * 3);
  for (int64_t y = 0; y < 96; ++y) {
    for (int64_t x = 0; x < 96; ++x) {
      source[(y * 96 + x) * 3] = static_cast<uint8_t>(y);
      source[(y * 96 + x) * 3 + 1] = static_cast<uint8_t>(x);
      source[(y * 96 + x) * 3 + 2] = static_cast<uint8_t>((y * 7 + x * 11) % 256);
    }
  }
  ortc::Tensor<uint8_t> input({96, 96, 3}, source.data());
  ortc::Tensor<float> pixels(&CppAllocator::Instance());
  ortc::Tensor<int64_t> positions(&CppAllocator::Instance()), count(&CppAllocator::Instance());
  ASSERT_TRUE(op.Compute(input, pixels, positions, count).IsOk());
  ASSERT_EQ(pixels.Shape(), std::vector<int64_t>({5, 6912}));
  ASSERT_EQ(positions.Shape(), std::vector<int64_t>({5, 2}));
  ASSERT_EQ(count.Shape(), std::vector<int64_t>({1}));
  ASSERT_EQ(count.Data()[0], 4);
  for (int64_t l = 0; l < 4; ++l) {
    ASSERT_EQ(positions.Data()[l * 2], l % 2);
    ASSERT_EQ(positions.Data()[l * 2 + 1], l / 2);
    for (int64_t ky = 0; ky < 3; ++ky) {
      for (int64_t y = 0; y < 16; ++y) {
        for (int64_t kx = 0; kx < 3; ++kx) {
          for (int64_t x = 0; x < 16; ++x) {
            for (int64_t c = 0; c < 3; ++c) {
              const int64_t teacher_y = (l / 2 * 3 + ky) * 16 + y;
              const int64_t teacher_x = (l % 2 * 3 + kx) * 16 + x;
              const int64_t merged_index = ((((ky * 16 + y) * 3 + kx) * 16 + x) * 3 + c);
              const float expected = source[(teacher_y * 96 + teacher_x) * 3 + c] / 255.0f;
              ASSERT_NEAR(pixels.Data()[l * 6912 + merged_index], expected, 1e-6f)
                  << "patch " << l << " index " << merged_index;
            }
          }
        }
      }
    }
  }
  ASSERT_EQ(positions.Data()[8], -1);
  ASSERT_EQ(positions.Data()[9], -1);
  for (int64_t i = 4 * 6912; i < 5 * 6912; ++i) ASSERT_EQ(pixels.Data()[i], 0.0f);
}

TEST(ProcessorTest, TestGemma4ImageProcessingMultiImage) {
  // Verify batched processing works with multiple images of different sizes.
  const char* image_paths[] = {"data/processor/standard_s.jpg", "data/processor/australia.jpg"};

  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), image_paths, 2, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/models/gemma-4/image_processor.json");
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // pixel_values batch dim should be 2
  OrtxObjectPtr<OrtxTensor> tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* data{};
  const int64_t* shape{};
  size_t num_dims;
  err = OrtxGetTensorData(tensor.get(), reinterpret_cast<const void**>(&data), &shape, &num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(num_dims, 3ULL);
  ASSERT_EQ(shape[0], 2);  // batch of 2 images
}

TEST(ProcessorTest, TestGemma4ImageResizeBenchmark) {
  // Benchmark the float-domain bicubic resize in isolation (no JPEG decode).
  // Tests multiple image sizes representative of real Gemma4 usage.
  struct TestCase {
    int w, h;
    const char* label;
  };
  TestCase cases[] = {
      {224, 224, "small square"}, {640, 480, "standard"},      {1300, 876, "australia.jpg"},
      {1920, 1080, "Full HD"},    {3024, 4032, "phone photo"},
  };

  constexpr int kWarmup = 1;
  constexpr int kIters = 3;  // Informational only; keep small for CI
  constexpr int patch_size = 16;
  constexpr int pooling_kernel_size = 3;
  constexpr int max_soft_tokens = 280;
  constexpr int max_patches = max_soft_tokens * pooling_kernel_size * pooling_kernel_size;

  std::cout << "[Benchmark] Gemma4 BicubicResizeU8ToFloatRGB (resize only, no decode)\n";
  for (const auto& tc : cases) {
    // Compute Gemma4 target size
    auto [tgt_h, tgt_w] = ort_extensions::Gemma4ImageTransform::GetAspectRatioPreservingSize(
        tc.h, tc.w, patch_size, max_patches, pooling_kernel_size);
    if (tgt_h == 0 || tgt_w == 0) continue;

    // Create random uint8 source (fixed seed for reproducibility)
    srand(42);
    std::vector<uint8_t> src(static_cast<size_t>(tc.h) * tc.w * 3);
    for (auto& v : src) v = static_cast<uint8_t>(rand() % 256);
    std::vector<float> dst(static_cast<size_t>(tgt_h) * tgt_w * 3);

    // Warmup
    for (int i = 0; i < kWarmup; ++i) {
      ort_extensions::BicubicResizeU8ToFloatRGB(dst.data(), src.data(), tc.h, tc.w, static_cast<int>(tgt_h),
                                                static_cast<int>(tgt_w));
    }
    // Timed
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kIters; ++i) {
      ort_extensions::BicubicResizeU8ToFloatRGB(dst.data(), src.data(), tc.h, tc.w, static_cast<int>(tgt_h),
                                                static_cast<int>(tgt_w));
    }
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count() / kIters;
    std::cout << "  " << tc.w << "x" << tc.h << " (" << tc.label << ") -> " << tgt_w << "x" << tgt_h << ": " << ms
              << " ms\n";
  }
}

//
// A CMYK JPEG has 4 output channels. Phi4VisionDynamicPreprocess allocates a
// 3-channel output buffer but previously copied using the dynamic channel count,
// writing past the buffer end and enabling heap corruption / RCE.
// Both the JPEG decoder and the transform ops now validate channel count.
TEST(ProcessorTest, TestCMYKJpegRejected) {
  // Minimal 4x4 CMYK JPEG generated by PIL (Image.new("CMYK", (4,4), (128,64,32,255)))
  // Contains an APP14 Adobe marker indicating CMYK color space.
  static const uint8_t cmyk_jpeg[] = {
      0xff, 0xd8, 0xff, 0xee, 0x00, 0x0e, 0x41, 0x64, 0x6f, 0x62, 0x65, 0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
      0xdb, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0a, 0x0c,
      0x14, 0x0d, 0x0c, 0x0b, 0x0b, 0x0c, 0x19, 0x12, 0x13, 0x0f, 0x14, 0x1d, 0x1a, 0x1f, 0x1e, 0x1d, 0x1a, 0x1c, 0x1c,
      0x20, 0x24, 0x2e, 0x27, 0x20, 0x22, 0x2c, 0x23, 0x1c, 0x1c, 0x28, 0x37, 0x29, 0x2c, 0x30, 0x31, 0x34, 0x34, 0x34,
      0x1f, 0x27, 0x39, 0x3d, 0x38, 0x32, 0x3c, 0x2e, 0x33, 0x34, 0x32, 0xff, 0xc0, 0x00, 0x14, 0x08, 0x00, 0x04, 0x00,
      0x04, 0x04, 0x43, 0x11, 0x00, 0x4d, 0x11, 0x00, 0x59, 0x11, 0x00, 0x4b, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1f, 0x00,
      0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02,
      0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03,
      0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
      0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1,
      0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26,
      0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a,
      0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
      0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
      0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8,
      0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9,
      0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
      0xf9, 0xfa, 0xff, 0xda, 0x00, 0x0e, 0x04, 0x43, 0x00, 0x4d, 0x00, 0x59, 0x00, 0x4b, 0x00, 0x00, 0x3f, 0x00, 0x4a,
      0xef, 0xeb, 0xd7, 0xeb, 0xe7, 0xfa, 0xff, 0xd9};

  // Write CMYK JPEG to a temp file
  std::filesystem::path temp_path = std::filesystem::temp_directory_path() / "cmyk_test_security.jpg";
  {
    std::ofstream f(temp_path, std::ios::binary);
    ASSERT_TRUE(f.is_open()) << "Failed to create temp CMYK JPEG file";
    f.write(reinterpret_cast<const char*>(cmyk_jpeg), sizeof(cmyk_jpeg));
  }

  const std::string cmyk_path_string = temp_path.string();
  const char* cmyk_path_str = cmyk_path_string.c_str();

  // Attempt to load the CMYK JPEG - should be rejected by the decoder
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), &cmyk_path_str, 1, nullptr);

  if (err == kOrtxOK) {
    // If the image loaded (shouldn't with our decoder fix), verify the processor rejects it
    OrtxObjectPtr<OrtxProcessor> processor;
    err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/models/phi-4/vision_processor.json");
    if (err == kOrtxOK) {
      OrtxObjectPtr<OrtxTensorResult> result;
      err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
    }
  }

  // Clean up temp file
  std::filesystem::remove(temp_path);

  // The CMYK JPEG must be rejected somewhere in the pipeline (CWE-122 mitigation)
  ASSERT_NE(err, kOrtxOK) << "CMYK JPEG must be rejected to prevent heap buffer overflow (CWE-122)";
}

TEST(ProcessorTest, TestPixtralImageProcessingSingleImage) {
  const char* test_image_path[] = {"data/processor/australia.jpg"};
  const size_t test_image_count = 1;

  // Load image
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), test_image_path, test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  // Create processor with Pixtral config
  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/pixtral/vision_processor.json");
  ASSERT_EQ(err, kOrtxOK);

  // Run processor
  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // Output[0]: pixel_values — should be [N, C, H, W] where N=1
  OrtxObjectPtr<OrtxTensor> pixel_values_tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, pixel_values_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* pixel_data{};
  const int64_t* pv_shape{};
  size_t pv_num_dims{};
  err = OrtxGetTensorData(pixel_values_tensor.get(), reinterpret_cast<const void**>(&pixel_data), &pv_shape,
                          &pv_num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(pv_num_dims, 4ULL);  // [N, C, H, W]
  ASSERT_EQ(pv_shape[0], 1);     // single image
  ASSERT_EQ(pv_shape[1], 3);     // RGB channels

  // Output[1]: image_sizes — should be [N, 2] = [1, 2]
  OrtxObjectPtr<OrtxTensor> image_sizes_tensor;
  err = OrtxTensorResultGetAt(result.get(), 1, image_sizes_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const int64_t* sizes_data{};
  const int64_t* is_shape{};
  size_t is_num_dims{};
  err =
      OrtxGetTensorData(image_sizes_tensor.get(), reinterpret_cast<const void**>(&sizes_data), &is_shape, &is_num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(is_num_dims, 2ULL);  // [N, 2]
  ASSERT_EQ(is_shape[0], 1);     // single image
  ASSERT_EQ(is_shape[1], 2);     // [H, W]

  // image_sizes should match actual pixel_values dimensions
  ASSERT_EQ(sizes_data[0], pv_shape[2]);  // H
  ASSERT_EQ(sizes_data[1], pv_shape[3]);  // W

  // H and W should be multiples of 28 (patch_size * merge_size) from smart resize
  ASSERT_EQ(sizes_data[0] % 28, 0);
  ASSERT_EQ(sizes_data[1] % 28, 0);
}

// Helper: run Pixtral processor on a single image and return pixel_values shape + data copy.
static void RunPixtralSingleImage(const char* image_path, std::vector<float>& out_pixels, int64_t out_shape[4],
                                  int64_t out_hw[2]) {
  OrtxObjectPtr<OrtxRawImages> raw{};
  ASSERT_EQ(OrtxLoadImages(raw.ToBeAssigned(), &image_path, 1, nullptr), kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> proc;
  ASSERT_EQ(OrtxCreateProcessor(proc.ToBeAssigned(), "data/pixtral/vision_processor.json"), kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> res;
  ASSERT_EQ(OrtxImagePreProcess(proc.get(), raw.get(), res.ToBeAssigned()), kOrtxOK);

  // pixel_values [1, C, H, W]
  OrtxObjectPtr<OrtxTensor> pv;
  ASSERT_EQ(OrtxTensorResultGetAt(res.get(), 0, pv.ToBeAssigned()), kOrtxOK);
  const float* data{};
  const int64_t* shape{};
  size_t ndims{};
  ASSERT_EQ(OrtxGetTensorData(pv.get(), reinterpret_cast<const void**>(&data), &shape, &ndims), kOrtxOK);
  ASSERT_EQ(ndims, 4ULL);
  size_t n = static_cast<size_t>(shape[0] * shape[1] * shape[2] * shape[3]);
  out_pixels.assign(data, data + n);
  for (int i = 0; i < 4; ++i) out_shape[i] = shape[i];

  // image_sizes [1, 2]
  OrtxObjectPtr<OrtxTensor> is;
  ASSERT_EQ(OrtxTensorResultGetAt(res.get(), 1, is.ToBeAssigned()), kOrtxOK);
  const int64_t* sdata{};
  const int64_t* sshape{};
  size_t sndims{};
  ASSERT_EQ(OrtxGetTensorData(is.get(), reinterpret_cast<const void**>(&sdata), &sshape, &sndims), kOrtxOK);
  out_hw[0] = sdata[0];
  out_hw[1] = sdata[1];
}

TEST(ProcessorTest, TestPixtralImageProcessingMultiImage) {
  // Use two different-sized images to exercise padded-batch behavior
  const char* test_image_paths[] = {"data/processor/australia.jpg", "data/processor/standard_s.jpg"};
  const size_t test_image_count = 2;

  // --- Run each image individually for reference ---
  std::vector<float> single_pixels_0, single_pixels_1;
  int64_t single_shape_0[4], single_shape_1[4];
  int64_t single_hw_0[2], single_hw_1[2];
  RunPixtralSingleImage(test_image_paths[0], single_pixels_0, single_shape_0, single_hw_0);
  RunPixtralSingleImage(test_image_paths[1], single_pixels_1, single_shape_1, single_hw_1);

  // Images must have different dimensions for this test to be meaningful
  ASSERT_TRUE(single_hw_0[0] != single_hw_1[0] || single_hw_0[1] != single_hw_1[1])
      << "Test images should have different resized dimensions";

  // --- Run batch of two images ---
  OrtxObjectPtr<OrtxRawImages> raw_images{};
  extError_t err = OrtxLoadImages(raw_images.ToBeAssigned(), test_image_paths, test_image_count, nullptr);
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxProcessor> processor;
  err = OrtxCreateProcessor(processor.ToBeAssigned(), "data/pixtral/vision_processor.json");
  ASSERT_EQ(err, kOrtxOK);

  OrtxObjectPtr<OrtxTensorResult> result;
  err = OrtxImagePreProcess(processor.get(), raw_images.get(), result.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  // Output[0]: pixel_values [N, C, max_H, max_W]
  OrtxObjectPtr<OrtxTensor> pixel_values_tensor;
  err = OrtxTensorResultGetAt(result.get(), 0, pixel_values_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const float* pixel_data{};
  const int64_t* pv_shape{};
  size_t pv_num_dims{};
  err = OrtxGetTensorData(pixel_values_tensor.get(), reinterpret_cast<const void**>(&pixel_data), &pv_shape,
                          &pv_num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(pv_num_dims, 4ULL);
  ASSERT_EQ(pv_shape[0], 2);  // two images
  ASSERT_EQ(pv_shape[1], 3);  // RGB

  int64_t max_H = std::max(single_hw_0[0], single_hw_1[0]);
  int64_t max_W = std::max(single_hw_0[1], single_hw_1[1]);
  ASSERT_EQ(pv_shape[2], max_H);
  ASSERT_EQ(pv_shape[3], max_W);

  // Output[1]: image_sizes [N, 2]
  OrtxObjectPtr<OrtxTensor> image_sizes_tensor;
  err = OrtxTensorResultGetAt(result.get(), 1, image_sizes_tensor.ToBeAssigned());
  ASSERT_EQ(err, kOrtxOK);

  const int64_t* sizes_data{};
  const int64_t* is_shape{};
  size_t is_num_dims{};
  err =
      OrtxGetTensorData(image_sizes_tensor.get(), reinterpret_cast<const void**>(&sizes_data), &is_shape, &is_num_dims);
  ASSERT_EQ(err, kOrtxOK);
  ASSERT_EQ(is_num_dims, 2ULL);
  ASSERT_EQ(is_shape[0], 2);
  ASSERT_EQ(is_shape[1], 2);

  // image_sizes rows must match per-image dimensions
  ASSERT_EQ(sizes_data[0], single_hw_0[0]);  // H of image 0
  ASSERT_EQ(sizes_data[1], single_hw_0[1]);  // W of image 0
  ASSERT_EQ(sizes_data[2], single_hw_1[0]);  // H of image 1
  ASSERT_EQ(sizes_data[3], single_hw_1[1]);  // W of image 1

  // Validate pixel values: batch slice [i, :, :Hi, :Wi] must equal single-image output
  int64_t C = pv_shape[1];
  auto batch_idx = [&](int64_t n, int64_t c, int64_t h, int64_t w) {
    return n * C * max_H * max_W + c * max_H * max_W + h * max_W + w;
  };
  auto single_idx = [](int64_t c, int64_t h, int64_t w, int64_t sH, int64_t sW) { return c * sH * sW + h * sW + w; };

  // Check image 0: unpadded region matches single-image output
  for (int64_t c = 0; c < C; ++c) {
    for (int64_t h = 0; h < single_hw_0[0]; ++h) {
      for (int64_t w = 0; w < single_hw_0[1]; ++w) {
        ASSERT_FLOAT_EQ(pixel_data[batch_idx(0, c, h, w)],
                        single_pixels_0[static_cast<size_t>(single_idx(c, h, w, single_hw_0[0], single_hw_0[1]))])
            << "Mismatch at image 0, c=" << c << " h=" << h << " w=" << w;
      }
    }
  }

  // Check image 1: unpadded region matches single-image output
  for (int64_t c = 0; c < C; ++c) {
    for (int64_t h = 0; h < single_hw_1[0]; ++h) {
      for (int64_t w = 0; w < single_hw_1[1]; ++w) {
        ASSERT_FLOAT_EQ(pixel_data[batch_idx(1, c, h, w)],
                        single_pixels_1[static_cast<size_t>(single_idx(c, h, w, single_hw_1[0], single_hw_1[1]))])
            << "Mismatch at image 1, c=" << c << " h=" << h << " w=" << w;
      }
    }
  }

  // Check padding is zero for the smaller image (image 0 if it has smaller H or W)
  // Bottom padding: rows [H0, max_H) for image 0
  if (single_hw_0[0] < max_H) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t h = single_hw_0[0]; h < max_H; ++h) {
        for (int64_t w = 0; w < max_W; ++w) {
          ASSERT_FLOAT_EQ(pixel_data[batch_idx(0, c, h, w)], 0.0f)
              << "Expected zero padding at image 0, c=" << c << " h=" << h << " w=" << w;
        }
      }
    }
  }
  // Right padding: cols [W0, max_W) for image 0
  if (single_hw_0[1] < max_W) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t h = 0; h < single_hw_0[0]; ++h) {
        for (int64_t w = single_hw_0[1]; w < max_W; ++w) {
          ASSERT_FLOAT_EQ(pixel_data[batch_idx(0, c, h, w)], 0.0f)
              << "Expected zero padding at image 0, c=" << c << " h=" << h << " w=" << w;
        }
      }
    }
  }
}

TEST(ProcessorTest, TestPadToSquare) {
  // Runs a processor config on one image and holds its first output, [1, H, W, C] float.
  auto run = [](const char* config, OrtxRawImages* raw_images, OrtxObjectPtr<OrtxTensorResult>& result,
                OrtxObjectPtr<OrtxTensor>& tensor) {
    OrtxObjectPtr<OrtxProcessor> processor;
    ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), config), kOrtxOK) << OrtxGetLastErrorMessage();
    ASSERT_EQ(OrtxImagePreProcess(processor.get(), raw_images, result.ToBeAssigned()), kOrtxOK)
        << OrtxGetLastErrorMessage();
    ASSERT_EQ(OrtxTensorResultGetAt(result.get(), 0, tensor.ToBeAssigned()), kOrtxOK);
  };

  struct Case {
    const char* image_path;
    const char* config;
    std::vector<float> fill;
    int64_t top, bottom, left, right;  // expected border widths
  };
  // exceltable.png is 487x206 (wide), passport.png is 600x805 (tall), standard_s.jpg is 1344x1344 (square).
  // Both odd differences put the extra border row or column at the bottom or on the right.
  const Case cases[] = {
      {"data/processor/exceltable.png", "data/processor/pad_to_square.json", {255, 0, 128}, 140, 141, 0, 0},
      {"data/processor/passport.png", "data/processor/pad_to_square.json", {255, 0, 128}, 0, 0, 102, 103},
      {"data/processor/standard_s.jpg", "data/processor/pad_to_square.json", {255, 0, 128}, 0, 0, 0, 0},
      {"data/processor/passport.png", "data/processor/pad_to_square_scalar_fill.json", {64, 64, 64}, 0, 0, 102, 103},
  };
  for (const auto& test_case : cases) {
    const char* paths[] = {test_case.image_path};
    OrtxObjectPtr<OrtxRawImages> raw_images{};
    ASSERT_EQ(OrtxLoadImages(raw_images.ToBeAssigned(), paths, 1, nullptr), kOrtxOK);

    OrtxObjectPtr<OrtxTensorResult> decoded_result, padded_result;
    OrtxObjectPtr<OrtxTensor> decoded_tensor, padded_tensor;
    run("data/processor/decode_only.json", raw_images.get(), decoded_result, decoded_tensor);
    run(test_case.config, raw_images.get(), padded_result, padded_tensor);

    const float *decoded{}, *padded{};
    const int64_t *decoded_shape{}, *padded_shape{};
    size_t decoded_dims{}, padded_dims{};
    ASSERT_EQ(OrtxGetTensorData(decoded_tensor.get(), reinterpret_cast<const void**>(&decoded), &decoded_shape,
                                &decoded_dims),
              kOrtxOK);
    ASSERT_EQ(
        OrtxGetTensorData(padded_tensor.get(), reinterpret_cast<const void**>(&padded), &padded_shape, &padded_dims),
        kOrtxOK);
    ASSERT_EQ(decoded_dims, 4);  // [1, H, W, C]
    ASSERT_EQ(padded_dims, 4);

    const int64_t h = decoded_shape[1], w = decoded_shape[2], c = decoded_shape[3];
    const int64_t side = std::max(h, w);
    ASSERT_EQ(c, static_cast<int64_t>(test_case.fill.size()));
    ASSERT_EQ(padded_shape[1], side);
    ASSERT_EQ(padded_shape[2], side);
    ASSERT_EQ(padded_shape[3], c);

    const int64_t top = (side - h) / 2, left = (side - w) / 2;
    ASSERT_EQ(top, test_case.top);
    ASSERT_EQ(side - h - top, test_case.bottom);
    ASSERT_EQ(left, test_case.left);
    ASSERT_EQ(side - w - left, test_case.right);

    auto pixel = [&](const float* data, int64_t width, int64_t y, int64_t x, int64_t k) {
      return data[(y * width + x) * c + k];
    };
    if (left > 0) {
      // The last left border column, both image edges, the first right border column and the extra one.
      for (int64_t y = 0; y < side; ++y) {
        for (int64_t k = 0; k < c; ++k) {
          ASSERT_EQ(pixel(padded, side, y, 0, k), test_case.fill[k]) << "y=" << y;
          ASSERT_EQ(pixel(padded, side, y, left - 1, k), test_case.fill[k]) << "y=" << y;
          ASSERT_EQ(pixel(padded, side, y, left, k), pixel(decoded, w, y, 0, k)) << "y=" << y;
          ASSERT_EQ(pixel(padded, side, y, left + w - 1, k), pixel(decoded, w, y, w - 1, k)) << "y=" << y;
          ASSERT_EQ(pixel(padded, side, y, left + w, k), test_case.fill[k]) << "y=" << y;
          ASSERT_EQ(pixel(padded, side, y, side - 1, k), test_case.fill[k]) << "y=" << y;
        }
      }
    }

    for (int64_t y = 0; y < side; ++y) {
      for (int64_t x = 0; x < side; ++x) {
        const bool inside = y >= top && y < top + h && x >= left && x < left + w;
        for (int64_t k = 0; k < c; ++k) {
          const float expected = inside ? decoded[((y - top) * w + (x - left)) * c + k] : test_case.fill[k];
          ASSERT_EQ(padded[(y * side + x) * c + k], expected)
              << test_case.image_path << " " << test_case.config << " y=" << y << " x=" << x << " c=" << k;
        }
      }
    }
  }

  OrtxObjectPtr<OrtxProcessor> processor;
  ASSERT_NE(OrtxCreateProcessor(processor.ToBeAssigned(), "data/processor/pad_to_square_invalid_fill.json"), kOrtxOK);
  EXPECT_NE(std::string(OrtxGetLastErrorMessage()).find("fill values must be in [0, 255]"), std::string::npos)
      << OrtxGetLastErrorMessage();
}
