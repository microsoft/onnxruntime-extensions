// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_common.h"

#include <array>
#include <fstream>
#include <utf8proc.h>

namespace ort_extensions::g2p {

char32_t NextCodePoint(std::string_view value, size_t& offset) {
  utf8proc_int32_t c = 0;
  const auto count = utf8proc_iterate(reinterpret_cast<const uint8_t*>(value.data() + offset),
                                      static_cast<utf8proc_ssize_t>(value.size() - offset), &c);
  if (count < 1) throw std::invalid_argument("G2P: invalid UTF-8 at byte " + std::to_string(offset));
  offset += static_cast<size_t>(count);
  return static_cast<char32_t>(c);
}

std::u32string FromUtf8(std::string_view value) {
  std::u32string result;
  for (size_t offset = 0; offset < value.size();) result.push_back(NextCodePoint(value, offset));
  return result;
}

std::string ToUtf8(std::u32string_view value) {
  std::string result;
  for (auto c : value) {
    std::array<uint8_t, 4> bytes{};
    const auto count = utf8proc_encode_char(static_cast<int32_t>(c), bytes.data());
    if (count < 1) throw std::invalid_argument("G2P: invalid Unicode scalar");
    result.append(reinterpret_cast<const char*>(bytes.data()), static_cast<size_t>(count));
  }
  return result;
}

Json LoadJson(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::ios_base::failure("G2P: cannot read " + path.string());
  return Json::parse(file);
}

}  // namespace ort_extensions::g2p
