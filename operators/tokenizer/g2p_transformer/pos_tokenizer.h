// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>

#include "g2p_utils.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions::g2p::english {

// A spaCy token: its text, NORM, trailing whitespace, and POS tag (empty until ApplyTags).
struct SpacyToken {
  Text text;
  Text normalized;
  Text whitespace;
  Text tag;
};

// spaCy 3.8.5's English tokenizer, plus the input features and output labels of en_core_web_sm 3.8.0's POS tagger:
// ToTokens -> ToPOSFeatures -> the host runs the tagger -> ApplyTags.
class POSTokenizer {
 public:
  POSTokenizer(const std::filesystem::path& directory, const Unicode& unicode);
  std::vector<SpacyToken> ToTokens(View text) const;
  // The tagger's hashed input features, int64[N, 6, 4] flattened.
  std::vector<int64_t> ToPOSFeatures(const std::vector<SpacyToken>& tokens) const;
  // Tags each token with its highest-scoring label. scores is the tagger's float32[N, 50] output.
  OrtxStatus ApplyTags(std::vector<SpacyToken>& tokens, const Ort::Custom::Tensor<float>& scores) const;

 private:
  struct RuleToken {
    Text text;
    std::optional<Text> norm;
  };
  struct Embedding {
    uint32_t rows;
    uint32_t seed;
  };
  struct Exception {
    std::vector<Text> pattern;
  };
  void Emit(std::vector<SpacyToken>& tokens, View text, const Text* norm = nullptr) const;
  void EmitRule(std::vector<SpacyToken>& tokens, const RuleToken& rule) const;
  void SplitAffixes(std::vector<SpacyToken>& tokens, Utf8Text span, bool special_cases) const;
  std::optional<RegexMatch> FindSuffix(const Utf8Text& value) const;
  std::vector<SpacyToken> SplitOnWhitespace(View text, bool special_cases) const;
  void ApplyMultiTokenRules(std::vector<SpacyToken>& tokens) const;
  uint64_t StringId(View value) const;
  const Unicode& unicode_;
  Regex prefix_, suffix_, infix_, url_;
  std::array<Embedding, 6> embeddings_{};
  std::unordered_map<uint64_t, Text> norms_;
  std::unordered_map<Text, uint64_t> symbols_;
  std::unordered_map<std::string, std::vector<RuleToken>> rules_;
  size_t longest_rule_ = 0;
  std::unordered_map<Text, std::vector<Exception>> exceptions_;
  std::vector<Text> labels_;

  POSTokenizer(const Unicode& unicode, const Json& config);
};

}  // namespace ort_extensions::g2p::english
