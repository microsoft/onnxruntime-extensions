// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "ortx_cpp_helper.h"
#include "ortx_processor.h"

using namespace ort_extensions;

TEST(RunnerCApiTest, ImageProcessorRejectsMismatchedTransformChainWithoutOverread) {
  // DecodeImage outputs Tensor<uint8_t>, whereas Normalize requires const Tensor<float>&
  // (normally preceded by Rescale). Chaining DecodeImage directly into Normalize must fail
  // cleanly with kOrtxErrorInvalidArgument instead of downcasting uint8_t bytes as floats.
  constexpr const char* kMismatchedProcessorJson = R"({
    "processor": {
      "name": "mismatched_decode_to_normalize",
      "transforms": [
        {
          "operation": {
            "name": "decode_image",
            "type": "DecodeImage",
            "attrs": {"color_space": "RGB"}
          }
        },
        {
          "operation": {
            "name": "normalize",
            "type": "Normalize",
            "attrs": {
              "mean": [0.5, 0.5, 0.5],
              "std": [0.5, 0.5, 0.5]
            }
          }
        }
      ]
    }
  })";

  constexpr const char* kSurplusInputsProcessorJson = R"({
    "processor": {
      "name": "surplus_inputs",
      "transforms": [
        {
          "operation": {
            "name": "decode_image",
            "type": "DecodeImage",
            "attrs": {"color_space": "RGB"}
          }
        },
        {
          "operation": {
            "name": "rescale",
            "type": "Rescale",
            "inputs": [":*", ":0"]
          }
        }
      ]
    }
  })";

  const char* image_path = "data/processor/exceltable.png";
  OrtxObjectPtr<OrtxRawImages> raw_images;
  ASSERT_EQ(OrtxLoadImages(raw_images.ToBeAssigned(), &image_path, 1, nullptr), kOrtxOK);

  for (const char* bad_json : {kMismatchedProcessorJson, kSurplusInputsProcessorJson}) {
    OrtxObjectPtr<OrtxProcessor> processor;
    ASSERT_EQ(OrtxCreateProcessor(processor.ToBeAssigned(), bad_json), kOrtxOK)
        << OrtxGetLastErrorMessage();

    OrtxTensorResult* raw_result = nullptr;
    EXPECT_EQ(OrtxImagePreProcess(processor.get(), raw_images.get(), &raw_result), kOrtxErrorInvalidArgument);
    EXPECT_EQ(raw_result, nullptr);
  }
}
