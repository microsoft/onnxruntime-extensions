// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "g2p_utils.h"
#include "ortx_g2p_tokenizer.h"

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
  struct Exception {
    std::vector<Text> pattern;
    std::string key;
  };
  void Emit(std::vector<LexicalToken>& tokens, View text, const Json* rule = nullptr) const;
  void Segment(std::vector<LexicalToken>& tokens, std::string span, bool special_cases) const;
  std::vector<LexicalToken> Tokenize(View text, bool special_cases) const;
  void Regroup(std::vector<LexicalToken>& tokens) const;
  uint64_t StringId(View value) const;
  const Unicode& unicode_;
  Json config_;
  Regex prefix_, suffix_, infix_, url_;
  std::unordered_map<Text, std::vector<Exception>> exceptions_;
  std::vector<Text> labels_;
};

}  // namespace ort_extensions::english_g2p
