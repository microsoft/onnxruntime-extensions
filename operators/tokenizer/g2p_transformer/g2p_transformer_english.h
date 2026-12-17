// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "g2p_transformer.h"

namespace ort_extensions {

struct EnglishG2PMetadata {
  std::optional<bool> is_head;
  std::optional<std::string> alias;
  std::optional<double> stress;
  std::optional<std::string> currency;
  std::optional<std::string> num_flags;
  std::optional<bool> prespace;
  std::optional<int> rating;
};

struct EnglishG2PToken {
  std::string text;
  std::string tag;
  std::string whitespace;
  std::optional<std::string> phonemes;
  std::optional<double> start_ts;
  std::optional<double> end_ts;
  std::optional<EnglishG2PMetadata> metadata;  // Misaki's "_" attribute.
  std::optional<int> rating;                   // Separate dynamic attribute used by upstream.
};

struct EnglishG2PResult {
  std::string phonemes;
  std::vector<EnglishG2PToken> tokens;
};

class G2PTransformerEnglish final : public G2PTransformer {
 public:
  G2PTransformerEnglish();
  ~G2PTransformerEnglish() override;
  G2PTransformerEnglish(G2PTransformerEnglish&&) noexcept;
  G2PTransformerEnglish& operator=(G2PTransformerEnglish&&) noexcept;
  G2PTransformerEnglish(const G2PTransformerEnglish&) = delete;
  G2PTransformerEnglish& operator=(const G2PTransformerEnglish&) = delete;

  OrtxStatus Init(std::string_view locale, const std::filesystem::path& resources,
                  G2PTokenizerOptions options = {}) override;
  OrtxStatus PreparePOSFeatures(std::string_view text, std::unique_ptr<PreparedInput>& prepared,
                                Ort::Custom::Tensor<int64_t>& pos_features) const override;
  OrtxStatus Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                     std::string& phonemes) const override;
  OrtxStatus Transform(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                       EnglishG2PResult& result) const;

 private:
  struct Input;
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};

}  // namespace ort_extensions
