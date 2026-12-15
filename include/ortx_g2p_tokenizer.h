// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "ext_status.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions {

enum class G2PLanguage { English };

struct G2PTokenizerOptions {
  bool british = false;
  bool preprocess = true;
  std::string version;
  std::string unknown = "\xE2\x9D\x93";
};

class G2PPreparedInput {
 public:
  G2PPreparedInput();
  ~G2PPreparedInput();
  G2PPreparedInput(G2PPreparedInput&&) noexcept;
  G2PPreparedInput& operator=(G2PPreparedInput&&) noexcept;
  G2PPreparedInput(const G2PPreparedInput&) = delete;
  G2PPreparedInput& operator=(const G2PPreparedInput&) = delete;

 private:
  friend class G2PTokenizer;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Linguistic preparation and pronunciation only; the host runs POS inference.
class G2PTokenizer {
 public:
  G2PTokenizer();
  ~G2PTokenizer();
  G2PTokenizer(G2PTokenizer&&) noexcept;
  G2PTokenizer& operator=(G2PTokenizer&&) noexcept;
  G2PTokenizer(const G2PTokenizer&) = delete;
  G2PTokenizer& operator=(const G2PTokenizer&) = delete;

  OrtxStatus Init(G2PLanguage language, const std::filesystem::path& g2p_resources,
                  const std::filesystem::path& model_config, G2PTokenizerOptions options = {});

  // Feature and ID outputs require unallocated CPU storage with live allocators.
  OrtxStatus PreparePOSFeatures(std::string_view text, G2PPreparedInput& prepared,
                                Ort::Custom::Tensor<int64_t>& pos_features) const;
  // Scores must be CPU-readable float32[N, 50] from the matching POS model.
  OrtxStatus Compute(const G2PPreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                     Ort::Custom::Tensor<int64_t>& input_ids) const;

 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};

}  // namespace ort_extensions
