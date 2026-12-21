// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>

#include "g2p_transformer.h"

namespace ort_extensions {

// Misaki-compatible English G2P with Kokoro's settings: default phoneme version,
// annotation preprocessing, and unresolved words left empty.
class G2PTransformerEnglish final : public G2PTransformer {
 public:
  G2PTransformerEnglish(const std::filesystem::path& resources, bool british);
  ~G2PTransformerEnglish() override;

  OrtxStatus PreparePOSFeatures(std::string_view text, std::unique_ptr<PreparedInput>& prepared,
                                Ort::Custom::Tensor<int64_t>& pos_features) const override;
  OrtxStatus Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                     std::string& phonemes) const override;

 private:
  struct Input;
  struct Impl;
  std::unique_ptr<const Impl> impl_;
};

}  // namespace ort_extensions
