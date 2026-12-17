// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "g2p_utils.h"

namespace ort_extensions::english_g2p {

class EspeakFallback {
 public:
  EspeakFallback(const std::filesystem::path& directory, bool british, std::string version, const Unicode& unicode);
  Text Pronounce(View word) const;

 private:
  struct Library;
  std::shared_ptr<Library> library_;
  bool british_;
  std::string version_;
  const Unicode& unicode_;
};

}  // namespace ort_extensions::english_g2p
