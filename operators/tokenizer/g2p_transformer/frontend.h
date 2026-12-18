// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>

#include "g2p_utils.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions::english_g2p {

struct LexicalToken {
  Text text;
  Text normalized;
  Text whitespace;
  Text tag;
};

class Frontend {
 public:
  Frontend(const std::filesystem::path& directory, const Unicode& unicode);
  std::vector<LexicalToken> PreparePOSFeatures(View text) const;
  std::vector<int64_t> Features(const std::vector<LexicalToken>& tokens) const;
  void ApplyTags(std::vector<LexicalToken>& tokens, const Ort::Custom::Tensor<float>& scores) const;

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
  void Emit(std::vector<LexicalToken>& tokens, View text, const Text* norm = nullptr) const;
  void EmitRule(std::vector<LexicalToken>& tokens, const RuleToken& rule) const;
  void Segment(std::vector<LexicalToken>& tokens, std::string_view span, bool special_cases) const;
  std::optional<g2p::RegexMatch> FindSuffix(std::string_view value) const;
  std::vector<LexicalToken> Tokenize(View text, bool special_cases) const;
  void Regroup(std::vector<LexicalToken>& tokens) const;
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

  Frontend(const Unicode& unicode, const Json& config);
};

}  // namespace ort_extensions::english_g2p
