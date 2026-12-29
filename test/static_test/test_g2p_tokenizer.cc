// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"
#include "g2p_vocab_lookup.h"
#include "c_api_utils.hpp"
#include "tokenizer/g2p_tokenizer/g2p_transformer.h"
#include "tokenizer/g2p_tokenizer/g2p_utils.h"
#include "gtest/gtest.h"

#include <chrono>
#include <fstream>

namespace {

using namespace ort_extensions;

class G2PVocabLookupTest : public testing::Test {
 protected:
  void TearDown() override {
    for (const auto& path : written_) {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  }

  // Each write uses a new file so a scanner holding the previous one cannot fail the test.
  void Write(std::string_view json) {
    config_ = std::filesystem::temp_directory_path() /
              ("ortx_g2p_vocab_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
               std::to_string(written_.size()) + ".json");
    written_.push_back(config_);
    std::ofstream file(config_, std::ios::binary);
    ASSERT_TRUE(file);
    file << json;
    ASSERT_TRUE(file);
  }

  std::filesystem::path config_;
  std::vector<std::filesystem::path> written_;
};

TEST(G2PRegex, SearchesOnlyValidatedUtf8AtCharacterBoundaries) {
  // Searches skip PCRE2's own UTF-8 check, so invalid text and mid-character cuts must be rejected first.
  for (const std::string invalid : {"\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "a\xe2\x82", "\x80"}) {
    EXPECT_THROW(g2p::Utf8Text{invalid}, std::invalid_argument);
  }
  // Every cut of 1- to 4-byte characters: a sub-view exists exactly when both ends are character starts, and then
  // PCRE2's validator accepts it on its own. Searches accept exactly the character-start offsets.
  const std::string text = "a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80!";
  const std::vector<bool> starts{true, true, false, true, false, false, true, false, false, false, true, true};
  const g2p::Utf8Text checked(text);
  const g2p::Regex any(".");
  for (size_t begin = 0; begin <= text.size(); ++begin) {
    EXPECT_EQ(checked.IsBoundary(begin), starts[begin]) << begin;
    if (starts[begin]) {
      EXPECT_NO_THROW((void)any.Find(checked, begin)) << begin;
    } else {
      EXPECT_THROW((void)any.Find(checked, begin), std::out_of_range) << begin;
    }
    for (size_t end = begin; end <= text.size(); ++end) {
      if (starts[begin] && starts[end]) {
        const auto part = checked.Substr(begin, end - begin);
        EXPECT_NO_THROW(g2p::Utf8Text{part.View()}) << begin << ".." << end;
      } else {
        EXPECT_THROW((void)checked.Substr(begin, end - begin), std::out_of_range) << begin << ".." << end;
      }
    }
  }
}

TEST(G2PRegex, PathologicalSearchesFailInsteadOfRunningUnbounded) {
  // ^(a|aa)*$ on 25 a's and a b takes about 200,000 backtracking steps: within PCRE2's default 10,000,000-step
  // limit, but far past the budget for a 26-byte search. A long subject that matches linearly stays within its budget.
  const g2p::Regex pathological("^(a|aa)*$");
  const std::string as = std::string(25, 'a') + "b";
  EXPECT_THROW((void)pathological.Find(g2p::Utf8Text(as)), std::out_of_range);
  const std::string word(100000, 'a');
  EXPECT_TRUE(g2p::Regex("\\p{L}+$").Find(g2p::Utf8Text(word)));
}

TEST(G2PTokenizer, UninitializedComputeReportsErrorWithoutAllocatingOutput) {
  G2PTokenizer tokenizer;
  ortc::Tensor<int64_t> output(&CppAllocator::Instance());
  const auto status = tokenizer.Compute("The apple.", output);
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
  EXPECT_STRNE(status.Message(), "");
  EXPECT_FALSE(output);
}

TEST(G2PTokenizer, EnglishRequiresAPOSTagger) {
  // Checked before any resource is read, so this needs no deployed resources.
  std::unique_ptr<G2PTransformer> transformer;
  const auto status = CreateG2PTransformer("en-US", "missing-resources", {}, transformer);
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
  EXPECT_STRNE(status.Message(), "");
  EXPECT_FALSE(transformer);
}

TEST(G2PUtils, WithStatusReportsThrowsOfAnyTypeAsAStatus) {
  // A host callback such as the POS tagger may throw something that is not a std::exception.
  const auto status = g2p::G2PUtils::WithStatus([]() -> OrtxStatus { throw 42; });
  EXPECT_EQ(status.Code(), kOrtxErrorInternal);
  EXPECT_STRNE(status.Message(), "");
}

TEST_F(G2PVocabLookupTest, MapsUnicodeSparseIdsAndFiltersOnlyUnknownSymbols) {
  Write(R"({"vocab":{"h":50,"\u0259":83,"l":54,"\u02c8":156,"O":31," ":16,"!":5,"x":0},
            "n_token":178,"plbert":{"max_position_embeddings":512}})");
  G2PVocabLookup lookup;
  auto status = lookup.Init(config_);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  ortc::Tensor<int64_t> output(&CppAllocator::Instance());
  status = lookup.ToVocabInputIds("h\xc9\x99l\xcb\x88O !x?", output);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  const std::vector<int64_t> expected{0, 50, 83, 54, 156, 31, 16, 5, 0, 0};
  EXPECT_EQ(output.Shape(), (std::vector<int64_t>{1, 10}));
  EXPECT_EQ(output.Type(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  EXPECT_EQ(std::vector<int64_t>(output.Data(), output.Data() + expected.size()), expected);
  EXPECT_EQ(lookup.ToVocabInputIds("h", output).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(std::vector<int64_t>(output.Data(), output.Data() + expected.size()), expected);
}

TEST_F(G2PVocabLookupTest, AppliesLimitAfterFilteringAndIncludesBothBoundaries) {
  Write(R"({"vocab":{"a":7},"n_token":8,"plbert":{"max_position_embeddings":512}})");
  G2PVocabLookup lookup;
  ASSERT_TRUE(lookup.Init(config_).IsOk());
  ortc::Tensor<int64_t> limit(&CppAllocator::Instance());
  const auto status = lookup.ToVocabInputIds(std::string(510, 'a') + std::string(1000, '?'), limit);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  EXPECT_EQ(limit.Shape(), (std::vector<int64_t>{1, 512}));
  EXPECT_EQ(limit.Data()[0], 0);
  EXPECT_EQ(limit.Data()[510], 7);
  EXPECT_EQ(limit.Data()[511], 0);
  ortc::Tensor<int64_t> too_long(&CppAllocator::Instance());
  EXPECT_EQ(lookup.ToVocabInputIds(std::string(511, 'a'), too_long).Code(), kOrtxErrorOutOfRange);
  EXPECT_FALSE(too_long);
  for (const auto* text : {"", "???"}) {
    ortc::Tensor<int64_t> empty(&CppAllocator::Instance());
    ASSERT_TRUE(lookup.ToVocabInputIds(text, empty).IsOk());
    EXPECT_EQ(empty.Shape(), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(empty.Data()[0], 0);
    EXPECT_EQ(empty.Data()[1], 0);
  }
}

TEST_F(G2PVocabLookupTest, RejectsInvalidConfigurationAndPreservesPreviousVocabulary) {
  Write(R"({"vocab":{"a":3},"n_token":8,"plbert":{"max_position_embeddings":3}})");
  G2PVocabLookup lookup;
  ASSERT_TRUE(lookup.Init(config_).IsOk());
  for (const auto* invalid :
       {R"({"vocab":{"ab":3},"n_token":8,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{"a":8},"n_token":8,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{"a":-1},"n_token":8,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{"a":1.5},"n_token":8,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":[],"n_token":8,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{},"n_token":0,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{},"n_token":18446744073709551615,"plbert":{"max_position_embeddings":3}})",
        R"({"vocab":{},"n_token":8,"plbert":{"max_position_embeddings":1}})", R"({"vocab":{}})", "{"}) {
    SCOPED_TRACE(invalid);
    Write(invalid);
    const auto status = lookup.Init(config_);
    EXPECT_FALSE(status.IsOk());
    EXPECT_STRNE(status.Message(), "");
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    ASSERT_TRUE(lookup.ToVocabInputIds("a", output).IsOk());
    EXPECT_EQ(output.Data()[1], 3);
  }
  Write(R"({"vocab":{"a":6},"n_token":8,"plbert":{"max_position_embeddings":3}})");
  ASSERT_TRUE(lookup.Init(config_).IsOk());
  ortc::Tensor<int64_t> replaced(&CppAllocator::Instance());
  ASSERT_TRUE(lookup.ToVocabInputIds("a", replaced).IsOk());
  EXPECT_EQ(replaced.Data()[1], 6);
}

TEST_F(G2PVocabLookupTest, ReportsUninitializedAndMalformedUtf8Errors) {
  G2PVocabLookup lookup;
  ortc::Tensor<int64_t> uninitialized(&CppAllocator::Instance());
  EXPECT_EQ(lookup.ToVocabInputIds("a", uninitialized).Code(), kOrtxErrorInvalidArgument);
  EXPECT_FALSE(uninitialized);
  Write(R"({"vocab":{"a":3},"n_token":8,"plbert":{"max_position_embeddings":3}})");
  ASSERT_TRUE(lookup.Init(config_).IsOk());
  for (const auto& text : {std::string("\xc0\xaf", 2), std::string("\xed\xa0\x80", 3), std::string("\xf0\x9f", 2)}) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    const auto status = lookup.ToVocabInputIds(text, output);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(output);
  }
}

}  // namespace
