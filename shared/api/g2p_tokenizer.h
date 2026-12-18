// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

#include "ext_status.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions {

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

// Kokoro text preprocessing: PreparePOSFeatures -> host-run POS model -> Compute.
class G2PTokenizer {
 public:
  G2PTokenizer();
  ~G2PTokenizer();
  G2PTokenizer(G2PTokenizer&&) noexcept;
  G2PTokenizer& operator=(G2PTokenizer&&) noexcept;
  G2PTokenizer(const G2PTokenizer&) = delete;
  G2PTokenizer& operator=(const G2PTokenizer&) = delete;

  // locale is en-US or en-GB (case-insensitive); model_config is the Kokoro checkpoint's config.json.
  // espeak_library is an optional trusted absolute path to the eSpeak NG library for words the
  // dictionaries cannot resolve; it is never read from model resources. A failed Init keeps the
  // previous initialization.
  OrtxStatus Init(std::string_view locale, const std::filesystem::path& g2p_resources,
                  const std::filesystem::path& model_config, const std::filesystem::path& espeak_library = {});

  // Outputs must be unallocated CPU tensors with live allocators.
  // pos_features receives int64[N, 6, 4] for the POS model. Text whose tokens cannot fit the model's context is
  // rejected with kOrtxErrorOutOfRange here, before the POS model runs.
  OrtxStatus PreparePOSFeatures(std::string_view text, G2PPreparedInput& prepared,
                                Ort::Custom::Tensor<int64_t>& pos_features) const;
  // pos_scores is the CPU-readable float32[N, 50] model output; input_ids receives int64[1, M + 2].
  OrtxStatus Compute(const G2PPreparedInput& prepared, const Ort::Custom::Tensor<float>& pos_scores,
                     Ort::Custom::Tensor<int64_t>& input_ids) const;

 private:
  friend class G2PPreparedInput;
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};

// Unloads eSpeak during runtime shutdown, after tokenizers are destroyed. Do not call from DLL detach.
void ShutdownG2P();

}  // namespace ort_extensions
