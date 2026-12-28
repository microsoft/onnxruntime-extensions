// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_transformer.h"

#include <utility>

namespace ort_extensions {

// Defined with each language's implementation.
std::unique_ptr<G2PTransformer> CreateEnglishG2P(const std::filesystem::path& resources, bool british,
                                                 POSTagger pos_tagger);

OrtxStatus CreateG2PTransformer(std::string_view locale, const std::filesystem::path& resources, POSTagger pos_tagger,
                                std::unique_ptr<G2PTransformer>& transformer) {
  std::string tag(locale);
  for (auto& c : tag) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (tag == "en-us" || tag == "en-gb") {
    if (!pos_tagger) return {kOrtxErrorInvalidArgument, "G2P: English requires a POS tagger"};
    transformer = CreateEnglishG2P(resources, tag == "en-gb", std::move(pos_tagger));
    return {};
  }
  return {kOrtxErrorNotImplemented, "G2P: supported locales are en-US and en-GB"};
}

}  // namespace ort_extensions
