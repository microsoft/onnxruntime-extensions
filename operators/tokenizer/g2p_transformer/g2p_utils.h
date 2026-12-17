// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <ios>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ext_status.h"

namespace ort_extensions::g2p {

using Json = nlohmann::json;
using Text = std::u32string;
using View = std::u32string_view;

class G2PUtils {
 public:
  G2PUtils() = delete;

  static char32_t NextCodePoint(std::string_view value, size_t& offset);
  static Text FromUtf8(std::string_view value);
  static std::string ToUtf8(View value);
  static Json LoadJson(const std::filesystem::path& path);
  static bool Has(View characters, char32_t c);
  static bool StartsWith(View value, View prefix);
  static bool EndsWith(View value, View suffix);
  static bool AsciiDigits(View value);
  static Text Replace(Text value, View before, View after);
  static std::vector<Text> Split(View value, char32_t separator);
  static double ParseNumber(View value);

  template <typename Function>
  static OrtxStatus WithStatus(Function&& function) {
    try {
      return function();
    } catch (const Json::exception& error) {
      return {kOrtxErrorCorruptData, error.what()};
    } catch (const std::ios_base::failure& error) {
      return {kOrtxErrorInvalidFile, error.what()};
    } catch (const std::filesystem::filesystem_error& error) {
      return {kOrtxErrorInvalidFile, error.what()};
    } catch (const std::invalid_argument& error) {
      return {kOrtxErrorInvalidArgument, error.what()};
    } catch (const std::out_of_range& error) {
      return {kOrtxErrorOutOfRange, error.what()};
    } catch (const std::logic_error& error) {
      return {kOrtxErrorInternal, error.what()};
    } catch (const std::runtime_error& error) {
      return {kOrtxErrorInternal, error.what()};
    } catch (const std::bad_alloc& error) {
      return {kOrtxErrorOutOfMemory, error.what()};
    } catch (const std::bad_optional_access& error) {
      return {kOrtxErrorInternal, error.what()};
    } catch (const std::bad_variant_access& error) {
      return {kOrtxErrorInternal, error.what()};
    }
  }
};

}  // namespace ort_extensions::g2p

namespace ort_extensions::english_g2p {

using g2p::G2PUtils;
using g2p::Json;
using g2p::Text;
using g2p::View;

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

}  // namespace ort_extensions::english_g2p

namespace ort_extensions::g2p {

struct RegexMatch {
  size_t begin;
  size_t end;
  std::vector<std::string> groups;
};

class Regex {
 public:
  explicit Regex(const std::string& expression);
  ~Regex();
  Regex(Regex&&) noexcept;
  Regex& operator=(Regex&&) noexcept;
  std::optional<RegexMatch> Find(std::string_view value, size_t offset = 0) const;
  std::vector<RegexMatch> All(std::string_view value) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ort_extensions::g2p

namespace ort_extensions::english_g2p {
using g2p::Regex;
}  // namespace ort_extensions::english_g2p
