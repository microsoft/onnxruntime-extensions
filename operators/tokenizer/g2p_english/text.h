// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

namespace ort_extensions::english_g2p {

using Json = nlohmann::json;
using Text = std::u32string;
using View = std::u32string_view;

Text FromUtf8(std::string_view value);
std::string ToUtf8(View value);
Json LoadJson(const std::filesystem::path& path);
bool Has(View characters, char32_t c);
bool StartsWith(View value, View prefix);
bool EndsWith(View value, View suffix);
bool AsciiDigits(View value);
Text Replace(Text value, View before, View after);
std::vector<Text> Split(View value, char32_t separator);
double ParseNumber(View value);

class Unicode {
 public:
  explicit Unicode(const Json& data);
  bool Alpha(char32_t c) const;
  bool Uppercase(char32_t c) const;
  bool Space(char32_t c) const;
  bool Digit(char32_t c) const;
  bool AllAlpha(View value) const;
  Text Lower(View value) const;
  Text Upper(View value) const;
  Text Capitalize(View value) const;
  Text Normalize(View value) const;
  Text Trim(View value, bool right = true) const;
  std::vector<Text> Words(View value) const;

 private:
  struct Character {
    uint8_t flags = 0;
    int digit = -1;
    Text lower, upper, title;
  };
  const Character& Get(char32_t c) const;
  std::unordered_map<char32_t, Character> characters_;
};

struct RegexMatch {
  size_t begin;
  size_t end;
  std::vector<std::string> groups;
};

class Regex {
 public:
  explicit Regex(const std::string& expression);
  std::optional<RegexMatch> Find(std::string_view value, size_t offset = 0) const;
  std::vector<RegexMatch> All(std::string_view value) const;

 private:
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> code_{nullptr, &pcre2_code_free};
};

}  // namespace ort_extensions::english_g2p
