// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ortx_g2p_english.h"
#include "gtest/gtest.h"

TEST(EnglishG2PHelper, UninitializedComputeReportsErrorAndClearsOutput) {
  ort_extensions::EnglishG2P tokenizer;
  ort_extensions::EnglishG2PResult result;
  result.phonemes = "previous output";
  result.tokens.emplace_back();
  const auto status = tokenizer.Compute("The apple.", result);
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
  EXPECT_STRNE(status.Message(), "");
  EXPECT_TRUE(result.phonemes.empty());
  EXPECT_TRUE(result.tokens.empty());
}
