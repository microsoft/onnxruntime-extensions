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
  static bool IsAsciiDigit(char32_t c) { return c >= U'0' && c <= U'9'; }
  static bool AsciiDigits(View value);
  static Text Replace(Text value, View before, View after);
  static std::vector<Text> Split(View value, char32_t separator);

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
    } catch (const std::bad_alloc& error) {
      return {kOrtxErrorOutOfMemory, error.what()};
    } catch (const std::exception& error) {
      return {kOrtxErrorInternal, error.what()};
    } catch (...) {
      // A host callback, such as the POS tagger, may throw something other than a std::exception.
      return {kOrtxErrorInternal, "G2P: unknown exception"};
    }
  }
};

// Python str semantics for the character classes, case mappings, and splitting that the G2P rules rely on.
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

// A view of UTF-8 validated once at construction. Sub-views can only be cut at character boundaries, checked in O(1),
// so they stay valid without rescanning. Regex trusts this type to skip PCRE2's per-call validation, which rescans the
// subject to its end and made repeated affix searches quadratic. The viewed bytes must outlive the Utf8Text.
class Utf8Text {
 public:
  explicit Utf8Text(std::string_view value);  // Throws std::invalid_argument on invalid UTF-8.
  explicit Utf8Text(std::string&&) = delete;  // Would view a temporary.
  // The same check without throwing, for validating untrusted input.
  static bool IsValid(std::string_view value);
  std::string_view View() const { return value_; }
  size_t size() const { return value_.size(); }
  bool empty() const { return value_.empty(); }
  bool IsBoundary(size_t offset) const;
  // Throws std::out_of_range unless both ends of the sub-view are character boundaries.
  Utf8Text Substr(size_t begin, size_t count = std::string_view::npos) const;

 private:
  Utf8Text() = default;
  std::string_view value_;
};

class Regex {
 public:
  explicit Regex(const std::string& expression);
  ~Regex();
  Regex(Regex&&) noexcept;
  Regex& operator=(Regex&&) noexcept;
  // offset must be a character boundary of value.
  std::optional<RegexMatch> Find(const Utf8Text& value, size_t offset = 0) const;
  std::vector<RegexMatch> All(const Utf8Text& value) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ort_extensions::g2p
