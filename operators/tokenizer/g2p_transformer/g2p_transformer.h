// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "ext_status.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions {

// Language-specific grapheme-to-phoneme conversion around a host-run POS model.
// Like the other tokenizers, implementations report invalid input through OrtxStatus. They throw only for corrupt
// resources and internal failures, which G2PTokenizer converts to OrtxStatus. text is valid UTF-8 (G2PTokenizer
// checks it).
class G2PTransformer {
 public:
  struct PreparedInput {
    virtual ~PreparedInput() = default;
  };

  virtual ~G2PTransformer() = default;
  virtual OrtxStatus PreparePOSFeatures(std::string_view text, std::unique_ptr<PreparedInput>& prepared,
                                        Ort::Custom::Tensor<int64_t>& pos_features) const = 0;
  // phonemes receives the string consumed by the model's vocabulary lookup.
  virtual OrtxStatus Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                             std::string& phonemes) const = 0;
};

}  // namespace ort_extensions
