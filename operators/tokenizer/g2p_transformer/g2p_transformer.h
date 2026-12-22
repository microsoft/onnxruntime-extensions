// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

// For POSTagger, part of G2PTokenizer's public API. Operator sources do not have shared/api on their include path.
#include "../../../shared/api/g2p_tokenizer.h"

namespace ort_extensions {

// Language-specific grapheme-to-phoneme conversion. Like the other tokenizers, implementations report invalid input
// through OrtxStatus. They throw only for corrupt resources and internal failures, which G2PTokenizer converts to
// OrtxStatus. text is valid UTF-8 (G2PTokenizer checks it).
class G2PTransformer {
 public:
  virtual ~G2PTransformer() = default;
  // phonemes receives the string that the model's vocabulary lookup maps to IDs.
  virtual OrtxStatus Phonemize(std::string_view text, std::string& phonemes) const = 0;
};

// Creates the transformer for locale (en-US or en-GB, case-insensitive). Languages whose G2P uses POS tags require
// pos_tagger; the others ignore it. Throws for missing or corrupt resources.
OrtxStatus CreateG2PTransformer(std::string_view locale, const std::filesystem::path& resources, POSTagger pos_tagger,
                                std::unique_ptr<G2PTransformer>& transformer);

}  // namespace ort_extensions
