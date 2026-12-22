// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <unordered_map>

#include "g2p_tokenizer.h"

namespace ort_extensions {

// Kokoro-specific phoneme-to-ID lookup, shared by languages that use Kokoro's
// vocabulary format and token conventions.
class G2PVocabLookup {
 public:
  OrtxStatus Init(const std::filesystem::path& model_config);
  // Maps each phoneme in the vocabulary to its ID, skipping the rest, and adds ID 0 at both ends: int64[1, M + 2].
  OrtxStatus ToVocabInputIds(std::string_view phonemes, Ort::Custom::Tensor<int64_t>& input_ids) const;

 private:
  std::unordered_map<char32_t, int64_t> vocab_;
  size_t context_length_ = 0;
};

}  // namespace ort_extensions
