// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "g2p_tokenizer.h"

namespace ort_extensions {

class G2PTransformer {
 public:
  struct Initialization {};

  struct PreparedInput {
    virtual ~PreparedInput() = default;
    const std::shared_ptr<const Initialization> initialization;

   protected:
    explicit PreparedInput(std::shared_ptr<const Initialization> state) : initialization(std::move(state)) {}
  };

  virtual ~G2PTransformer() = default;
  virtual OrtxStatus Init(std::string_view locale, const std::filesystem::path& resources,
                          G2PTokenizerOptions options) = 0;
  virtual OrtxStatus PreparePOSFeatures(std::string_view text, std::unique_ptr<PreparedInput>& prepared,
                                        Ort::Custom::Tensor<int64_t>& pos_features) const = 0;
  virtual OrtxStatus Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                             std::string& phonemes) const = 0;
};

}  // namespace ort_extensions
