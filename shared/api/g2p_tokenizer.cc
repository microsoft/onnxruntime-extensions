// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ortx_g2p_tokenizer.h"

#include "g2p_vocab_lookup.h"
#include "op_def_struct.h"
#include "tokenizer/g2p_transformer/g2p_utils.h"
#include "tokenizer/g2p_transformer/g2p_transformer_english.h"

namespace ort_extensions {

struct G2PTokenizer::Impl {
  std::unique_ptr<G2PTransformer> transformer;
  G2PVocabLookup vocab_lookup;
};

struct G2PPreparedInput::Impl {
  std::shared_ptr<const void> owner;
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

OrtxStatus G2PTokenizer::Init(G2PLanguage language, const std::filesystem::path& g2p_resources,
                              const std::filesystem::path& model_config, G2PTokenizerOptions options) {
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    auto implementation = std::make_shared<Impl>();
    switch (language) {
      case G2PLanguage::English:
        implementation->transformer = std::make_unique<G2PTransformerEnglish>();
        break;
      default:
        return {kOrtxErrorNotImplemented, "G2P tokenizer: unsupported language"};
    }
    auto status = implementation->vocab_lookup.Init(model_config);
    if (!status.IsOk()) return status;
    status = implementation->transformer->Init(g2p_resources, std::move(options));
    if (!status.IsOk()) return status;
    impl_ = std::move(implementation);
    return {};
  });
}

OrtxStatus G2PTokenizer::PreparePOSFeatures(std::string_view text, G2PPreparedInput& prepared,
                                            ortc::Tensor<int64_t>& pos_features) const {
  prepared.impl_.reset();
  if (pos_features) return {kOrtxErrorInvalidArgument, "G2P tokenizer: feature output must be unallocated"};
  if (!impl_) return {kOrtxErrorInvalidArgument, "G2P tokenizer: Init must succeed before PreparePOSFeatures"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    auto input = std::make_unique<G2PPreparedInput::Impl>();
    input->owner = impl_;
    auto status = impl_->transformer->PreparePOSFeatures(text, input->input, pos_features);
    if (!status.IsOk()) return status;
    if (!input->input) return {kOrtxErrorInternal, "G2P tokenizer: transformer did not return prepared input"};
    prepared.impl_ = std::move(input);
    return {};
  });
}

OrtxStatus G2PTokenizer::Compute(const G2PPreparedInput& prepared, const ortc::Tensor<float>& pos_scores,
                                 ortc::Tensor<int64_t>& input_ids) const {
  if (input_ids) return {kOrtxErrorInvalidArgument, "G2P tokenizer: output tensor must be unallocated"};
  if (!impl_) return {kOrtxErrorInvalidArgument, "G2P tokenizer: Init must succeed before Compute"};
  if (!prepared.impl_ || prepared.impl_->owner.get() != impl_.get())
    return {kOrtxErrorInvalidArgument,
            "G2P tokenizer: prepared input is missing or belongs to a different initialization"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    std::string phonemes;
    auto status = impl_->transformer->Compute(*prepared.impl_->input, pos_scores, phonemes);
    if (!status.IsOk()) return status;
    return impl_->vocab_lookup.Compute(phonemes, input_ids);
  });
}

}  // namespace ort_extensions
