// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string>
#include <string_view>
#include <unordered_map>

#include "file_sys.h"
#include "ocos.h"

namespace ort_extensions {

class ClipTextNormalizer {
 public:
  OrtxStatus Load(const path& directory);
  OrtxStatus Normalize(std::string_view text, std::string& result) const;

 private:
  std::unordered_map<std::string, std::string> html_entities_;
};

}  // namespace ort_extensions
