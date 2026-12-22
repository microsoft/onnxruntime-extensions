// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"

#include <string>
#include <utility>

#include "g2p_vocab_lookup.h"
#include "op_def_struct.h"
#include "tokenizer/g2p_transformer/g2p_transformer.h"
#include "tokenizer/g2p_transformer/g2p_utils.h"

namespace ort_extensions {

struct G2PTokenizer::Impl {
  std::unique_ptr<G2PTransformer> transformer;
  G2PVocabLookup vocab_lookup;
};

G2PTokenizer::G2PTokenizer() = default;
G2PTokenizer::~G2PTokenizer() = default;
G2PTokenizer::G2PTokenizer(G2PTokenizer&&) noexcept = default;
G2PTokenizer& G2PTokenizer::operator=(G2PTokenizer&&) noexcept = default;

OrtxStatus G2PTokenizer::Init(std::string_view locale, const std::filesystem::path& g2p_resources,
                              const std::filesystem::path& model_config, POSTagger pos_tagger) {
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    auto implementation = std::make_unique<Impl>();
    auto status = implementation->vocab_lookup.Init(model_config);
    if (!status.IsOk()) return status;
    status = CreateG2PTransformer(locale, g2p_resources, std::move(pos_tagger), implementation->transformer);
    if (!status.IsOk()) return status;
    impl_ = std::move(implementation);
    return {};
  });
}

OrtxStatus G2PTokenizer::Compute(std::string_view text, ortc::Tensor<int64_t>& input_ids) const {
  if (!impl_) return {kOrtxErrorInvalidArgument, "G2P tokenizer: Init must succeed before Compute"};
  if (input_ids) return {kOrtxErrorInvalidArgument, "G2P tokenizer: output tensor must be unallocated"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    if (!g2p::Utf8Text::IsValid(text)) return {kOrtxErrorInvalidArgument, "G2P tokenizer: text must be valid UTF-8"};
    std::string phonemes;
    auto status = impl_->transformer->Phonemize(text, phonemes);
    if (!status.IsOk()) return status;
    return impl_->vocab_lookup.ToVocabInputIds(phonemes, input_ids);
  });
}

}  // namespace ort_extensions
