// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_vocab_lookup.h"

#include <limits>
#include <vector>

#include "op_def_struct.h"
#include "tokenizer/g2p_transformer/g2p_utils.h"

namespace ort_extensions {
namespace {

int64_t PositiveInteger(const g2p::Json& value, const char* name) {
  if (!value.is_number_integer() || value <= 0 || value > (std::numeric_limits<int64_t>::max)()) {
    throw std::invalid_argument(std::string("G2P vocabulary: invalid ") + name);
  }
  return value.get<int64_t>();
}

}  // namespace

OrtxStatus G2PVocabLookup::Init(const std::filesystem::path& model_config) {
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    const auto config = g2p::G2PUtils::LoadJson(model_config);
    const auto n_token = PositiveInteger(config.at("n_token"), "n_token");
    const auto context_length =
        PositiveInteger(config.at("plbert").at("max_position_embeddings"), "max_position_embeddings");
    if (context_length < 2 || static_cast<uint64_t>(context_length) > (std::numeric_limits<size_t>::max)()) {
      return {kOrtxErrorInvalidArgument, "G2P vocabulary: context length must accommodate both boundary IDs"};
    }
    const auto& entries = config.at("vocab");
    if (!entries.is_object()) {
      return {kOrtxErrorInvalidArgument, "G2P vocabulary: vocab must be an object"};
    }
    std::unordered_map<char32_t, int64_t> vocab;
    vocab.reserve(entries.size());
    for (auto entry = entries.begin(); entry != entries.end(); ++entry) {
      const auto symbol = g2p::G2PUtils::FromUtf8(entry.key());
      const auto& id = entry.value();
      if (symbol.size() != 1 || !id.is_number_integer() || id < 0 || id >= n_token) {
        return {kOrtxErrorInvalidArgument, "G2P vocabulary: each entry must map one Unicode code point to a valid ID"};
      }
      vocab.emplace(symbol[0], id.get<int64_t>());
    }
    vocab_ = std::move(vocab);
    context_length_ = static_cast<size_t>(context_length);
    return {};
  });
}

OrtxStatus G2PVocabLookup::Compute(std::string_view phonemes, ortc::Tensor<int64_t>& input_ids) const {
  if (input_ids) return {kOrtxErrorInvalidArgument, "G2P vocabulary: output tensor must be unallocated"};
  if (!context_length_) return {kOrtxErrorInvalidArgument, "G2P vocabulary: Init must succeed before Compute"};
  return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
    std::vector<int64_t> ids;
    ids.reserve((std::min)(phonemes.size(), context_length_ - 2) + 2);
    ids.push_back(0);
    for (size_t offset = 0; offset < phonemes.size();) {
      const auto entry = vocab_.find(g2p::G2PUtils::NextCodePoint(phonemes, offset));
      if (entry == vocab_.end()) continue;
      if (ids.size() >= context_length_ - 1) {
        return {kOrtxErrorOutOfRange, "G2P vocabulary: mapped IDs and boundaries exceed the model context length"};
      }
      ids.push_back(entry->second);
    }
    ids.push_back(0);
    auto* data = input_ids.Allocate({1, static_cast<int64_t>(ids.size())});
    if (!data) return {kOrtxErrorOutOfMemory, "G2P vocabulary: output tensor allocation failed"};
    std::copy(ids.begin(), ids.end(), data);
    return {};
  });
}

}  // namespace ort_extensions
