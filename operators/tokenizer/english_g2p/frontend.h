// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "text.h"
#include <onnxruntime_cxx_api.h>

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
  std::vector<LexicalToken> Analyze(View text) const;
  std::vector<int64_t> Features(const std::vector<LexicalToken>& tokens) const;

 private:
  struct Exception {
    std::vector<Text> pattern;
    std::string key;
  };
  void Emit(std::vector<LexicalToken>& tokens, View text, const Json* rule = nullptr) const;
  void Segment(std::vector<LexicalToken>& tokens, std::string span, bool special_cases) const;
  std::vector<LexicalToken> Tokenize(View text, bool special_cases) const;
  void Retokenize(std::vector<LexicalToken>& tokens) const;
  uint64_t StringId(View value) const;
  const Unicode& unicode_;
  Json config_;
  Regex prefix_, suffix_, infix_, url_;
  std::unordered_map<Text, std::vector<Exception>> exceptions_;
  Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "EnglishG2P"};
  mutable Ort::Session tagger_{nullptr};
};

class NeuralFallback {
 public:
  NeuralFallback(const std::filesystem::path& directory, bool british);
  Text Pronounce(View word) const;

 private:
  Json config_;
  std::unordered_map<char32_t, int64_t> characters_;
  Text alphabet_;
  Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "EnglishG2PFallback"};
  mutable Ort::Session encoder_{nullptr}, decoder_{nullptr};
};

}  // namespace ort_extensions::english_g2p
