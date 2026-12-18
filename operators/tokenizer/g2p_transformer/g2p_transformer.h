// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions {

// Language-specific grapheme-to-phoneme conversion around a host-run POS model.
// Implementations throw on failure; G2PTokenizer converts exceptions to OrtxStatus.
class G2PTransformer {
 public:
  struct PreparedInput {
    virtual ~PreparedInput() = default;
  };

  virtual ~G2PTransformer() = default;
  // Throws std::out_of_range, before allocating pos_features, if text has more than max_tokens tokens that normally
  // produce at least one phoneme each, so that the host does not run the POS model on input Compute would reject.
  virtual std::unique_ptr<PreparedInput> PreparePOSFeatures(std::string_view text, size_t max_tokens,
                                                            Ort::Custom::Tensor<int64_t>& pos_features) const = 0;
  // Returns the phoneme string consumed by the model's vocabulary lookup.
  virtual std::string Compute(const PreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores) const = 0;
};

}  // namespace ort_extensions
