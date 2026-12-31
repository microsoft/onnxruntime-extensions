// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "tokenizer_clip_normalizer.h"

#include <array>
#include <charconv>
#include <cstdlib>
#include <memory>
#include <utility>

#include <utf8proc.h>
#include "nlohmann/json.hpp"

namespace ort_extensions {
namespace {

using HtmlEntities = std::unordered_map<std::string, std::string>;

void AppendCodepoint(std::string& text, utf8proc_int32_t character) {
  utf8proc_uint8_t bytes[4];
  const auto count = utf8proc_encode_char(character, bytes);
  text.append(reinterpret_cast<const char*>(bytes), static_cast<size_t>(count));
}

bool DecodeEntity(std::string_view entity, const HtmlEntities& entities, std::string& result) {
  if (entity.empty()) {
    return false;
  }
  if (entity.front() != '#') {
    const auto it = entities.find(std::string(entity));
    if (it == entities.end()) {
      return false;
    }
    result.append(it->second);
    return true;
  }

  entity.remove_prefix(1);
  const bool hexadecimal = !entity.empty() && (entity.front() == 'x' || entity.front() == 'X');
  if (hexadecimal) {
    entity.remove_prefix(1);
  }
  uint32_t character{};
  const auto [end, error] = std::from_chars(entity.data(), entity.data() + entity.size(), character,
                                            hexadecimal ? 16 : 10);
  if (error == std::errc::invalid_argument || end != entity.data() + entity.size()) {
    return false;
  }
  if (error == std::errc::result_out_of_range || character == 0 || character > 0x10ffff ||
      !utf8proc_codepoint_valid(static_cast<int32_t>(character))) {
    character = 0xfffd;
  } else if (character >= 0x80 && character <= 0x9f) {
    // HTML numeric references in this range use legacy Windows-1252 assignments.
    constexpr std::array<uint32_t, 32> replacements{
        0x20ac, 0x81, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021,
        0x02c6, 0x2030, 0x0160, 0x2039, 0x0152, 0x8d, 0x017d, 0x8f,
        0x90, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
        0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0x9d, 0x017e, 0x0178};
    character = replacements[character - 0x80];
  }
  AppendCodepoint(result, static_cast<int32_t>(character));
  return true;
}

std::string DecodeHtml(std::string_view text, const HtmlEntities& entities) {
  constexpr size_t kMaxEntityLength = 31;  // Longest HTML5 name, excluding the delimiters.
  std::string decoded;
  decoded.reserve(text.size());
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '&') {
      const auto candidate = text.substr(i + 1, kMaxEntityLength + 1);
      const auto end = candidate.find(';');
      if (end != std::string_view::npos && DecodeEntity(candidate.substr(0, end), entities, decoded)) {
        i += end + 1;
        continue;
      }
    }
    decoded.push_back(text[i]);
  }
  return decoded;
}

bool IsWhitespace(utf8proc_int32_t character) {
  const auto category = utf8proc_category(character);
  return (character >= '\t' && character <= '\r') || character == 0x85 ||
         category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}

OrtxStatus FoldCharacterWidth(std::string_view text, std::string& folded) {
  folded.reserve(text.size());
  for (size_t offset = 0; offset < text.size();) {
    utf8proc_int32_t character{};
    const auto* start = text.data() + offset;
    const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(start),
                                        static_cast<utf8proc_ssize_t>(text.size() - offset), &character);
    if (count < 0) {
      return OrtxStatus(kOrtxErrorInvalidArgument, "CLIP prompts must be valid UTF-8.");
    }
    if (character == 0x3000) {
      folded.push_back(' ');
    } else if (character >= 0xff01 && character < 0xfff0) {
      // Compatibility-decompose only halfwidth and fullwidth forms before the common NFC pass.
      constexpr auto flags = static_cast<utf8proc_option_t>(UTF8PROC_COMPAT | UTF8PROC_DECOMPOSE);
      std::array<utf8proc_int32_t, 4> decomposed{};
        const auto length = utf8proc_decompose_char(character, decomposed.data(), decomposed.size(), flags, nullptr);
      if (length < 0 || static_cast<size_t>(length) > decomposed.size()) {
        return OrtxStatus(kOrtxErrorInternal, "Could not normalize CLIP prompt character width.");
      }
      for (utf8proc_ssize_t i = 0; i < length; ++i) {
        AppendCodepoint(folded, decomposed[i]);
      }
    } else {
      folded.append(start, static_cast<size_t>(count));
    }
    offset += static_cast<size_t>(count);
  }
  return {};
}

}  // namespace

OrtxStatus ClipTextNormalizer::Load(const path& directory) {
  const auto file = directory / "html_entities.json";
  if (!file.exists()) {
    return {};
  }
  if (!file.is_regular_file()) {
    return OrtxStatus(kOrtxErrorInvalidFile, "CLIP html_entities.json must be a regular file.");
  }
  auto stream = file.open(std::ios::binary);
  if (!stream) {
    return OrtxStatus(kOrtxErrorInvalidFile, "Could not read CLIP html_entities.json.");
  }
  const auto entities = nlohmann::json::parse(stream, nullptr, false);
  if (!entities.is_object()) {
    return OrtxStatus(kOrtxErrorInvalidFile, "CLIP html_entities.json must be a JSON object.");
  }
  for (auto it = entities.begin(); it != entities.end(); ++it) {
    if (!it.value().is_string() || it.value().get_ref<const std::string&>().find('\0') != std::string::npos) {
      return OrtxStatus(kOrtxErrorInvalidFile, "CLIP HTML entity values must be strings without embedded NUL.");
    }
    html_entities_.emplace(it.key(), it.value().get_ref<const std::string&>());
  }
  return {};
}

OrtxStatus ClipTextNormalizer::Normalize(std::string_view text, std::string& result) const {
  result.clear();
  if (text.empty()) {
    return {};
  }
  if (text.find('\0') != std::string_view::npos) {
    return OrtxStatus(kOrtxErrorInvalidArgument, "CLIP prompts must not contain embedded NUL.");
  }

  const bool decode_html = !html_entities_.empty() && text.find('<') == std::string_view::npos;
  std::string folded;
  // Width folding can expose an HTML entity, and decoding can introduce a fullwidth character.
  for (int pass = 0; pass < 8; ++pass) {
    std::string next;
    auto status = decode_html && text.find('&') != std::string_view::npos
                      ? FoldCharacterWidth(DecodeHtml(text, html_entities_), next)
                      : FoldCharacterWidth(text, next);
    if (!status.IsOk()) {
      return status;
    }
    const bool done = !decode_html || next == text || next.find('&') == std::string::npos;
    folded = std::move(next);
    if (done) {
      break;
    }
    text = folded;
  }

  utf8proc_uint8_t* output{};
  const auto length = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(folded.data()),
                                   static_cast<utf8proc_ssize_t>(folded.size()), &output,
                                   static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(output, std::free);
  if (length < 0) {
    return OrtxStatus(kOrtxErrorInternal, utf8proc_errmsg(length));
  }

  result.reserve(static_cast<size_t>(length));
  bool pending_space = false;
  for (utf8proc_ssize_t offset = 0; offset < length;) {
    utf8proc_int32_t character{};
    const auto* start = normalized.get() + offset;
    const auto count = utf8proc_iterate(start, length - offset, &character);
    if (count < 0) {
      return OrtxStatus(kOrtxErrorInternal, utf8proc_errmsg(count));
    }
    if (IsWhitespace(character)) {
      pending_space = !result.empty();
    } else {
      if (pending_space) {
        result.push_back(' ');
      }
      pending_space = false;
      if (character == 0x02bc || (character >= 0x2018 && character <= 0x201b)) {
        result.push_back('\'');
      } else if (character >= 0x201c && character <= 0x201f) {
        result.push_back('"');
      } else {
        result.append(reinterpret_cast<const char*>(start), static_cast<size_t>(count));
      }
    }
    offset += count;
  }
  return {};
}

}  // namespace ort_extensions
