// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"

#include <string>

#include "g2p_vocab_lookup.h"
#include "op_def_struct.h"
#include "tokenizer/g2p_transformer/espeak_fallback.h"
#include "tokenizer/g2p_transformer/g2p_utils.h"
#include "tokenizer/g2p_transformer/g2p_transformer_english.h"

namespace ort_extensions {

void ShutdownG2P() { english_g2p::EspeakFallback::Shutdown(); }

struct G2PTokenizer::Impl {
  std::unique_ptr<G2PTransformer> transformer;
  G2PVocabLookup vocab_lookup;
};

struct G2PPreparedInput::Impl {
  std::shared_ptr<const G2PTokenizer::Impl> owner;
  std::unique_ptr<G2PTransformer::PreparedInput> input;
};

G2PPreparedInput::G2PPreparedInput() = default;
G2PPreparedInput::~G2PPreparedInput() = default;
G2PPreparedInput::G2PPreparedInput(G2PPreparedInput&&) noexcept = default;
G2PPreparedInput& G2PPreparedInput::operator=(G2PPreparedInput&&) noexcept = default;

G2PTokenizer::G2PTokenizer() = default;
G2PTokenizer::~G2PTokenizer() = default;
G2PTokenizer::G2PTokenizer(G2PTokenizer&&) noexcept = default;
G2PTokenizer& G2PTokenizer::operator=(G2PTokenizer&&) noexcept = default;

OrtxStatus G2PTokenizer::Init(std::string_view locale, const std::filesystem::path& g2p_resources,
                              const std::filesystem::path& model_config, const std::filesystem::path& espeak_library) {
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    std::string tag(locale);
    for (auto& c : tag) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (tag != "en-us" && tag != "en-gb")
      return {kOrtxErrorNotImplemented, "G2P tokenizer: supported locales are en-US and en-GB"};
    auto implementation = std::make_shared<Impl>();
    auto status = implementation->vocab_lookup.Init(model_config);
    if (!status.IsOk()) return status;
    implementation->transformer =
        std::make_unique<G2PTransformerEnglish>(g2p_resources, tag == "en-gb", espeak_library);
    impl_ = std::move(implementation);
    return {};
  });
}

OrtxStatus G2PTokenizer::PreparePOSFeatures(std::string_view text, G2PPreparedInput& prepared,
                                            ortc::Tensor<int64_t>& pos_features) const {
  prepared.impl_.reset();
  if (!impl_) return {kOrtxErrorInvalidArgument, "G2P tokenizer: Init must succeed before PreparePOSFeatures"};
  if (pos_features) return {kOrtxErrorInvalidArgument, "G2P tokenizer: feature output must be unallocated"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    auto input = std::make_unique<G2PPreparedInput::Impl>();
    input->input = impl_->transformer->PreparePOSFeatures(text, impl_->vocab_lookup.MaxPhonemeIds(), pos_features);
    input->owner = impl_;
    prepared.impl_ = std::move(input);
    return {};
  });
}

OrtxStatus G2PTokenizer::Compute(const G2PPreparedInput& prepared, const ortc::Tensor<float>& pos_scores,
                                 ortc::Tensor<int64_t>& input_ids) const {
  if (!prepared.impl_ || prepared.impl_->owner != impl_)
    return {kOrtxErrorInvalidArgument,
            "G2P tokenizer: prepared input is missing or belongs to a different initialization"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    return impl_->vocab_lookup.Compute(impl_->transformer->Compute(*prepared.impl_->input, pos_scores), input_ids);
  });
}

}  // namespace ort_extensions
