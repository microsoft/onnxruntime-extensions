// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "ortx_cpp_helper.h"
#include "ortx_processor.h"
#include "shared/api/image_processor.h"

using namespace ort_extensions;

#if OCOS_ENABLE_IMAGE_CODECS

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

  // Typed PreProcess overload returns kOrtxErrorInvalidArgument (leaving outputs null) when slot 0 is non-float,
  // while preserving null optional slots on a valid single-output float pipeline.
  constexpr const char* kDecodeOnlyJson = R"({
    "processor": {
      "name": "decode_only_u8",
      "transforms": [
        {
          "operation": {
            "name": "decode_image",
            "type": "DecodeImage",
            "attrs": {"color_space": "RGB"}
          }
        }
      ]
    }
  })";

  constexpr const char* kSingleFloatOutputJson = R"({
    "processor": {
      "name": "decode_and_rescale_f32",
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
            "type": "Rescale"
          }
        }
      ]
    }
  })";

  auto [input_data, n_data] = ort_extensions::LoadRawImages(&image_path, 1);
  ASSERT_EQ(n_data, 1U);

  {
    auto bad_proc = OrtxObjectPtr<ImageProcessor>(OrtxCreateProcessor, kDecodeOnlyJson);
    ASSERT_EQ(bad_proc.Code(), kOrtxOK);
    ortc::Tensor<float>* pv = nullptr;
    ortc::Tensor<int64_t>* sizes = nullptr;
    ortc::Tensor<int64_t>* tokens = nullptr;
    auto [st, res] = bad_proc->PreProcess(ort_extensions::span(input_data.get(), n_data), &pv, &sizes, &tokens);
    EXPECT_EQ(st.Code(), kOrtxErrorInvalidArgument);
    EXPECT_EQ(pv, nullptr);
    EXPECT_EQ(sizes, nullptr);
    EXPECT_EQ(tokens, nullptr);
  }

  {
    auto ok_proc = OrtxObjectPtr<ImageProcessor>(OrtxCreateProcessor, kSingleFloatOutputJson);
    ASSERT_EQ(ok_proc.Code(), kOrtxOK);
    ortc::Tensor<float>* pv = nullptr;
    ortc::Tensor<int64_t>* sizes = nullptr;
    ortc::Tensor<int64_t>* tokens = nullptr;
    auto [st, res] = ok_proc->PreProcess(ort_extensions::span(input_data.get(), n_data), &pv, &sizes, &tokens);
    ASSERT_TRUE(st.IsOk()) << st.ToString();
    EXPECT_NE(pv, nullptr);
    EXPECT_EQ(sizes, nullptr);
    EXPECT_EQ(tokens, nullptr);
    ImageProcessor::ClearOutputs(&res);
  }
}

#endif  // OCOS_ENABLE_IMAGE_CODECS
