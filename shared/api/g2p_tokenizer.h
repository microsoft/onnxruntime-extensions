// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string_view>

#include "ext_status.h"

namespace Ort::Custom {
template <typename T>
class Tensor;
}

namespace ort_extensions {

// Runs the host's POS tagger model (tagger.onnx): features int64[N, 6, 4] in, scores float32[N, 50] out. scores
// arrives unallocated; allocate it with the model's output shape. G2P calls the tagger during Compute, possibly from
// several threads at once, so it must be thread-safe and outlive the tokenizer. It may return an error or throw;
// Compute reports either as an OrtxStatus.
using POSTagger =
    std::function<OrtxStatus(const Ort::Custom::Tensor<int64_t>& features, Ort::Custom::Tensor<float>& scores)>;

// Kokoro's text preprocessing: text -> phonemes -> Kokoro input IDs. It is specific to Kokoro, not a general TTS front
// end: the IDs, vocabulary, and length limit come from the Kokoro checkpoint's config.json. Extensions does not run
// models, so languages whose G2P needs POS tags (English) call the host's POSTagger.
class G2PTokenizer {
 public:
  G2PTokenizer();
  ~G2PTokenizer();
  G2PTokenizer(G2PTokenizer&&) noexcept;
  G2PTokenizer& operator=(G2PTokenizer&&) noexcept;
  G2PTokenizer(const G2PTokenizer&) = delete;
  G2PTokenizer& operator=(const G2PTokenizer&) = delete;

  // locale is en-US or en-GB (case-insensitive); model_config is the Kokoro checkpoint's config.json. English requires
  // pos_tagger. A failed Init keeps the previous initialization. Init must not run concurrently with Compute.
  OrtxStatus Init(std::string_view locale, const std::filesystem::path& g2p_resources,
                  const std::filesystem::path& model_config, POSTagger pos_tagger = {});

  // input_ids must be an unallocated CPU tensor with a live allocator; it receives int64[1, M + 2]. Words that G2P
  // cannot pronounce are dropped; if none can be, input_ids holds only the two pad IDs and Kokoro produces no speech.
  // An eSpeak fallback for such words, as in Misaki, will be added later. Calls may run concurrently.
  OrtxStatus Compute(std::string_view text, Ort::Custom::Tensor<int64_t>& input_ids) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ort_extensions
