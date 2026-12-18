// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>

#include "g2p_transformer.h"

namespace ort_extensions {

// Misaki-compatible English G2P with Kokoro's settings: default phoneme version and annotation
// preprocessing. Unresolved words use eSpeak NG when espeak_library is set and are otherwise left empty.
class G2PTransformerEnglish final : public G2PTransformer {
 public:
  G2PTransformerEnglish(const std::filesystem::path& resources, bool british,
                        const std::filesystem::path& espeak_library = {});
  ~G2PTransformerEnglish() override;

  std::unique_ptr<PreparedInput> PreparePOSFeatures(std::string_view text, size_t max_tokens,
                                                    Ort::Custom::Tensor<int64_t>& pos_features) const override;
  std::string Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores) const override;

 private:
  struct Input;
  struct Impl;
  std::unique_ptr<const Impl> impl_;
};

}  // namespace ort_extensions
