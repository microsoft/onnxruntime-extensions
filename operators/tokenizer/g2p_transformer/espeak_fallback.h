// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "g2p_utils.h"

namespace ort_extensions::english_g2p {

// Pronounces words the dictionaries and rules cannot resolve, using a caller-supplied eSpeak NG library.
class EspeakFallback {
 public:
  EspeakFallback(const std::filesystem::path& directory, const std::filesystem::path& library, bool british,
                 const Unicode& unicode);
  Text Pronounce(View word) const;
  static void Shutdown();

 private:
  struct Library;
  struct Runtime;
  static Runtime*& ActiveRuntime();
  std::weak_ptr<Library> library_;
  bool british_;
  const Unicode& unicode_;
};

}  // namespace ort_extensions::english_g2p
