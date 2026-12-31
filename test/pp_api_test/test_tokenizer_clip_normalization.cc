// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "ortx_cpp_helper.h"
#include "ortx_tokenizer.h"

namespace {

using ort_extensions::OrtxObjectPtr;
namespace fs = std::filesystem;

constexpr const char* kClipDirectory = "data/tokenizer/clip";
const char* kOption[] = {"clip_text_normalization"};
const char* kEnabled[] = {"true"};

void ExpectTokens(const OrtxTokenizer* tokenizer, std::vector<const char*> prompts,
                  const std::vector<std::vector<extTokenId_t>>& expected) {
  OrtxObjectPtr<OrtxTokenId2DArray> result;
  ASSERT_EQ(OrtxTokenize(tokenizer, prompts.data(), prompts.size(), result.ToBeAssigned()), kOrtxOK)
      << OrtxGetLastErrorMessage();
  for (size_t i = 0; i < prompts.size(); ++i) {
    SCOPED_TRACE(prompts[i]);
    const extTokenId_t* ids = nullptr;
    size_t count = 0;
    ASSERT_EQ(OrtxTokenId2DArrayGetItem(result.get(), i, &ids, &count), kOrtxOK);
    EXPECT_EQ(std::vector<extTokenId_t>(ids, ids + count), expected[i]);
  }
}

TEST(ClipTextNormalization, MatchesReferenceTokenIds) {
  OrtxObjectPtr<OrtxTokenizer> tokenizer(OrtxCreateTokenizerWithOptions, kClipDirectory, kOption, kEnabled, 1);
  ASSERT_EQ(tokenizer.Code(), kOrtxOK) << OrtxGetLastErrorMessage();

  // Exact CLIP IDs from the pinned Stable Diffusion 1.5 reference, without model-level padding.
  ExpectTokens(tokenizer.get(),
               {"cafe\u0301\tbird\u202f\n", "\uff33\uff55\uff4e\uff53\uff45\uff54 over Kyoto",
                "\uff76\uff9e\uff97\uff7d\u3000\u306e\u3000\u6a4b", "here\u2019s \u201ca test\u201d &#33;",
                "rock &#xff06;amp; roll", "rock &amp;amp; roll", "<b>rock \uff06amp; roll</b>",
                "blue&NBSP;sky", "price &#x80;12", ""},
               {{49406, 15304, 3329, 49407},
                {49406, 3424, 962, 23223, 49407},
                {49406, 3909, 105, 23007, 39220, 4813, 362, 162, 102, 489, 49407},
                {49406, 763, 568, 257, 320, 1628, 257, 256, 49407},
                {49406, 2172, 261, 3341, 49407},
                {49406, 2172, 261, 3341, 49407},
                {49406, 283, 321, 285, 2172, 261, 6259, 282, 3341, 34308, 321, 285, 49407},
                {49406, 1746, 2390, 49407},
                {49406, 2827, 6309, 272, 273, 49407},
                {49406, 49407}});

  const char* malformed[] = {"\xff"};
  OrtxObjectPtr<OrtxTokenId2DArray> output;
  EXPECT_EQ(OrtxTokenize(tokenizer.get(), malformed, 1, output.ToBeAssigned()), kOrtxErrorInvalidArgument);
}

TEST(ClipTextNormalization, IsOptInAndCreationOnly) {
  OrtxObjectPtr<OrtxTokenizer> tokenizer(OrtxCreateTokenizer, kClipDirectory);
  ASSERT_EQ(tokenizer.Code(), kOrtxOK) << OrtxGetLastErrorMessage();
  ExpectTokens(tokenizer.get(), {"rock &amp; roll"}, {{49406, 2172, 261, 6259, 282, 3341, 49407}});
  EXPECT_EQ(OrtxUpdateTokenizerOptions(tokenizer.get(), kOption, kEnabled, 1), kOrtxErrorInvalidArgument);

  const char* bad_value[] = {"yes"};
  OrtxObjectPtr<OrtxTokenizer> invalid(OrtxCreateTokenizerWithOptions, kClipDirectory, kOption, bad_value, 1);
  EXPECT_EQ(invalid.Code(), kOrtxErrorInvalidArgument);
  OrtxObjectPtr<OrtxTokenizer> non_clip(OrtxCreateTokenizerWithOptions, "data/phi-4-base", kOption, kEnabled, 1);
  EXPECT_EQ(non_clip.Code(), kOrtxErrorInvalidArgument);
}

TEST(ClipTextNormalization, DecodesLongestNamedHtmlEntity) {
  OrtxObjectPtr<OrtxTokenizer> tokenizer(OrtxCreateTokenizerWithOptions, kClipDirectory, kOption, kEnabled, 1);
  ASSERT_EQ(tokenizer.Code(), kOrtxOK) << OrtxGetLastErrorMessage();
  ExpectTokens(tokenizer.get(), {"area &CounterClockwiseContourIntegral;"}, {{49406, 2445, 17788, 367, 49407}});
}

TEST(ClipTextNormalization, MissingEntityTablePreservesLiteralEntities) {
  const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto directory = fs::temp_directory_path() / ("ortx-clip-test-" + std::to_string(suffix));
  ASSERT_TRUE(fs::create_directory(directory));
  struct Cleanup {
    fs::path directory;
    ~Cleanup() {
      std::error_code ec;
      fs::remove(directory / "tokenizer.json", ec);
      fs::remove(directory / "tokenizer_config.json", ec);
      fs::remove(directory / "html_entities.json", ec);
      fs::remove(directory, ec);
    }
  } cleanup{directory};
  for (const char* file : {"tokenizer.json", "tokenizer_config.json"}) {
    ASSERT_TRUE(fs::copy_file(fs::path(kClipDirectory) / file, directory / file));
  }

  const auto path = directory.u8string();
  const auto* path_utf8 = reinterpret_cast<const char*>(path.c_str());
  OrtxObjectPtr<OrtxTokenizer> tokenizer(OrtxCreateTokenizerWithOptions, path_utf8, kOption, kEnabled, 1);
  ASSERT_EQ(tokenizer.Code(), kOrtxOK) << OrtxGetLastErrorMessage();
  ExpectTokens(tokenizer.get(), {"rock &amp; roll", "cafe\u0301\tbird"}, {
      {49406, 2172, 261, 6259, 282, 3341, 49407}, {49406, 15304, 3329, 49407}});

  std::ofstream(directory / "html_entities.json") << R"({"amp":null})";
  OrtxObjectPtr<OrtxTokenizer> invalid(OrtxCreateTokenizerWithOptions, path_utf8, kOption, kEnabled, 1);
  EXPECT_EQ(invalid.Code(), kOrtxErrorInvalidFile);
}

}  // namespace
