// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_utils.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <utf8proc.h>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

namespace ort_extensions::g2p {

char32_t G2PUtils::NextCodePoint(std::string_view value, size_t& offset) {
  utf8proc_int32_t c = 0;
  const auto count = utf8proc_iterate(reinterpret_cast<const uint8_t*>(value.data() + offset),
                                      static_cast<utf8proc_ssize_t>(value.size() - offset), &c);
  if (count < 1) throw std::invalid_argument("G2P: invalid UTF-8 at byte " + std::to_string(offset));
  offset += static_cast<size_t>(count);
  return static_cast<char32_t>(c);
}

Text G2PUtils::FromUtf8(std::string_view value) {
  Text result;
  for (size_t offset = 0; offset < value.size();) result.push_back(NextCodePoint(value, offset));
  return result;
}

std::string G2PUtils::ToUtf8(View value) {
  std::string result;
  for (auto c : value) {
    std::array<uint8_t, 4> bytes{};
    const auto count = utf8proc_encode_char(static_cast<int32_t>(c), bytes.data());
    if (count < 1) throw std::invalid_argument("G2P: invalid Unicode scalar");
    result.append(reinterpret_cast<const char*>(bytes.data()), static_cast<size_t>(count));
  }
  return result;
}

Json G2PUtils::LoadJson(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::ios_base::failure("G2P: cannot read " + path.string());
  return Json::parse(file);
}

bool G2PUtils::Has(View characters, char32_t c) { return characters.find(c) != View::npos; }
bool G2PUtils::StartsWith(View value, View prefix) { return value.substr(0, prefix.size()) == prefix; }
bool G2PUtils::EndsWith(View value, View suffix) {
  return suffix.size() <= value.size() && value.substr(value.size() - suffix.size()) == suffix;
}
bool G2PUtils::AsciiDigits(View value) {
  return !value.empty() && std::all_of(value.begin(), value.end(), IsAsciiDigit);
}
Text G2PUtils::Replace(Text value, View before, View after) {
  if (before.empty()) throw std::invalid_argument("G2P: empty replacement");
  size_t pos = 0;
  while ((pos = value.find(before, pos)) != Text::npos) {
    value.replace(pos, before.size(), after);
    pos += after.size();
  }
  return value;
}
std::vector<Text> G2PUtils::Split(View value, char32_t separator) {
  std::vector<Text> result;
  size_t start = 0;
  for (size_t i = 0; i <= value.size(); ++i) {
    if (i == value.size() || value[i] == separator) {
      result.emplace_back(value.substr(start, i - start));
      start = i + 1;
    }
  }
  return result;
}

Unicode::Unicode(const Json& data) {
  if (data.at("version") != "15.0.0" || std::string(utf8proc_unicode_version()) != "15.0.0") {
    throw std::invalid_argument("G2P: resource and utf8proc Unicode versions must be 15.0.0");
  }
  for (const auto& entry : data.at("characters")) {
    Character value;
    value.flags = entry.at(1).get<uint8_t>();
    value.digit = entry.at(2).get<int>();
    value.lower = G2PUtils::FromUtf8(entry.at(3).get<std::string>());
    value.upper = G2PUtils::FromUtf8(entry.at(4).get<std::string>());
    value.title = G2PUtils::FromUtf8(entry.at(5).get<std::string>());
    characters_.emplace(entry.at(0).get<char32_t>(), std::move(value));
  }
}
const Unicode::Character& Unicode::Get(char32_t c) const {
  static const Character unchanged;
  const auto found = characters_.find(c);
  return found == characters_.end() ? unchanged : found->second;
}
bool Unicode::Alpha(char32_t c) const { return (Get(c).flags & 1) != 0; }
bool Unicode::Uppercase(char32_t c) const { return (Get(c).flags & 2) != 0; }
bool Unicode::Space(char32_t c) const { return (Get(c).flags & 4) != 0; }
bool Unicode::Digit(char32_t c) const { return Get(c).digit >= 0; }
bool Unicode::AllAlpha(View value) const {
  return !value.empty() && std::all_of(value.begin(), value.end(), [&](auto c) { return Alpha(c); });
}
Text Unicode::Lower(View value) const {
  Text result;
  for (size_t i = 0; i < value.size(); ++i) {
    const auto& c = Get(value[i]);
    // Unicode Final_Sigma is the only context-sensitive default lowercase mapping.
    if (value[i] == U'\u03a3') {
      size_t left = i, right = i + 1;
      while (left && (Get(value[left - 1]).flags & 16)) --left;
      while (right < value.size() && (Get(value[right]).flags & 16)) ++right;
      if (left && (Get(value[left - 1]).flags & 8) && (right == value.size() || !(Get(value[right]).flags & 8))) {
        result += U'\u03c2';
        continue;
      }
    }
    if (c.lower.empty())
      result += value[i];
    else
      result += c.lower;
  }
  return result;
}
Text Unicode::Upper(View value) const {
  Text result;
  for (auto c : value) {
    if (Get(c).upper.empty())
      result += c;
    else
      result += Get(c).upper;
  }
  return result;
}
Text Unicode::Capitalize(View value) const {
  if (value.empty()) return {};
  const auto& first = Get(value[0]);
  return (first.title.empty() ? Text(1, value[0]) : first.title) + Lower(value.substr(1));
}
Text Unicode::Normalize(View value) const {
  auto bytes = G2PUtils::ToUtf8(G2PUtils::Replace(G2PUtils::Replace(Text(value), U"\u2018", U"'"), U"\u2019", U"'"));
  uint8_t* mapped = nullptr;
  const auto length =
      utf8proc_map(reinterpret_cast<const uint8_t*>(bytes.data()), static_cast<utf8proc_ssize_t>(bytes.size()), &mapped,
                   static_cast<utf8proc_option_t>(UTF8PROC_COMPOSE | UTF8PROC_COMPAT | UTF8PROC_STABLE));
  std::unique_ptr<uint8_t, decltype(&std::free)> owner(mapped, &std::free);
  if (length < 0) throw std::runtime_error(std::string("G2P: ") + utf8proc_errmsg(length));
  auto result =
      G2PUtils::FromUtf8(std::string_view(reinterpret_cast<const char*>(mapped), static_cast<size_t>(length)));
  for (auto& c : result)
    if (Digit(c)) c = static_cast<char32_t>(U'0' + Get(c).digit);
  return result;
}
Text Unicode::Trim(View value, bool right) const {
  size_t begin = 0, end = value.size();
  while (begin < end && Space(value[begin])) ++begin;
  while (right && end > begin && Space(value[end - 1])) --end;
  return Text(value.substr(begin, end - begin));
}
std::vector<Text> Unicode::Words(View value) const {
  std::vector<Text> result;
  size_t position = 0;
  while (position < value.size()) {
    while (position < value.size() && Space(value[position])) ++position;
    const auto start = position;
    while (position < value.size() && !Space(value[position])) ++position;
    if (position != start) result.emplace_back(value.substr(start, position - start));
  }
  return result;
}

namespace {

auto AllocateMatchData(pcre2_code* code) {
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(code, nullptr), &pcre2_match_data_free);
  if (!data) throw std::bad_alloc{};
  return data;
}

using MatchContext = std::unique_ptr<pcre2_match_context, decltype(&pcre2_match_context_free)>;

// Measured on the English patterns, a search needs at most about 3 match steps per searched byte and 1 KiB of heap.
// These limits leave over 5x headroom (PCRE2's defaults are 10,000,000 steps and about 20 GB). PCRE2 applies the step
// limit at each start position, so it stops runaway backtracking rather than a long search; the compiled-in patterns
// keep searches linear.
constexpr uint32_t kHeapLimitKiB = 4096;
uint32_t StepLimit(size_t searched_bytes) {
  return static_cast<uint32_t>((std::min<uint64_t>)(10000 + 16 * static_cast<uint64_t>(searched_bytes), UINT32_MAX));
}

MatchContext CreateMatchContext() {
  MatchContext context(pcre2_match_context_create(nullptr), &pcre2_match_context_free);
  if (!context) throw std::bad_alloc{};
  pcre2_set_heap_limit(context.get(), kHeapLimitKiB);
  return context;
}

// Runs PCRE2's own validator over all of value: a search from offset 0 without PCRE2_NO_UTF_CHECK validates the
// whole subject first. Utf8Text therefore accepts exactly the text PCRE2 accepts. Returns the byte offset of the
// first invalid sequence, or npos.
size_t FindInvalidUtf8(std::string_view value) {
  static const std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> empty(
      [] {
        int error = 0;
        PCRE2_SIZE offset = 0;
        return pcre2_compile(reinterpret_cast<PCRE2_SPTR>(""), 0, PCRE2_UTF, &error, &offset, nullptr);
      }(),
      &pcre2_code_free);
  if (!empty) throw std::bad_alloc{};
  auto data = AllocateMatchData(empty.get());
  const auto result =
      pcre2_match(empty.get(), reinterpret_cast<PCRE2_SPTR>(value.data()), value.size(), 0, 0, data.get(), nullptr);
  return result < 0 && result != PCRE2_ERROR_NOMATCH ? pcre2_get_startchar(data.get()) : std::string_view::npos;
}

// The subject is valid UTF-8 cut at character boundaries (Utf8Text), so PCRE2 need not validate it again.
std::optional<RegexMatch> Match(pcre2_code* code, pcre2_match_data* data, pcre2_match_context* context,
                                const Utf8Text& subject, size_t offset) {
  if (!subject.IsBoundary(offset)) throw std::out_of_range("G2P: regex offset is not a UTF-8 character boundary");
  const auto value = subject.View();
  const auto steps = StepLimit(value.size() - offset);
  pcre2_set_match_limit(context, steps);
  pcre2_set_depth_limit(context, steps);
  const auto count = pcre2_match(code, reinterpret_cast<PCRE2_SPTR>(value.data()), value.size(), offset,
                                 PCRE2_NO_UTF_CHECK, data, context);
  if (count == PCRE2_ERROR_NOMATCH) return {};
  if (count == PCRE2_ERROR_MATCHLIMIT || count == PCRE2_ERROR_DEPTHLIMIT || count == PCRE2_ERROR_HEAPLIMIT)
    throw std::out_of_range("G2P: regex search exceeded its resource limit");
  if (count < 0) throw std::runtime_error("G2P: regex execution failed: " + std::to_string(count));
  const auto* positions = pcre2_get_ovector_pointer(data);
  RegexMatch result{positions[0], positions[1], {}};
  for (int i = 0; i < count; ++i) {
    result.groups.emplace_back(
        positions[2 * i] == PCRE2_UNSET
            ? ""
            : std::string(value.substr(positions[2 * i], positions[2 * i + 1] - positions[2 * i])));
  }
  return result;
}

}  // namespace

Utf8Text::Utf8Text(std::string_view value) : value_(value) {
  const auto invalid = FindInvalidUtf8(value);
  if (invalid != std::string_view::npos)
    throw std::invalid_argument("G2P: invalid UTF-8 at byte " + std::to_string(invalid));
}

bool Utf8Text::IsValid(std::string_view value) { return FindInvalidUtf8(value) == std::string_view::npos; }

bool Utf8Text::IsBoundary(size_t offset) const {
  // A UTF-8 character starts at any byte that is not a continuation byte (10xxxxxx).
  return offset == value_.size() || (offset < value_.size() && (static_cast<uint8_t>(value_[offset]) & 0xc0) != 0x80);
}

Utf8Text Utf8Text::Substr(size_t begin, size_t count) const {
  if (begin > value_.size()) throw std::out_of_range("G2P: UTF-8 sub-view starts past the end");
  count = (std::min)(count, value_.size() - begin);
  if (!IsBoundary(begin) || !IsBoundary(begin + count)) throw std::out_of_range("G2P: UTF-8 sub-view cuts a character");
  Utf8Text result;
  result.value_ = value_.substr(begin, count);
  return result;
}

struct Regex::Impl {
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> code{nullptr, &pcre2_code_free};
};

Regex::~Regex() = default;
Regex::Regex(Regex&&) noexcept = default;
Regex& Regex::operator=(Regex&&) noexcept = default;

Regex::Regex(const std::string& expression) : impl_(std::make_unique<Impl>()) {
  // The Unicode tables G2P parity was verified with. For \p{L}, \p{Lu}, \p{Ll}, \p{N}, and \d, PCRE2 10.50's Unicode
  // 17.0 differs from the resources' Unicode 15.0.0 only in characters assigned since then and in U+0295, which is no
  // longer a lowercase letter.
  std::array<char, 32> unicode_version{};
  if (pcre2_config(PCRE2_CONFIG_UNICODE_VERSION, unicode_version.data()) < 0 ||
      std::string(unicode_version.data()) != "17.0.0") {
    throw std::invalid_argument("G2P: PCRE2 Unicode version must be 17.0.0");
  }
  int error = 0;
  PCRE2_SIZE offset = 0;
  impl_->code.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(expression.data()), expression.size(),
                                  PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr));
  if (!impl_->code) {
    std::array<uint8_t, 256> message{};
    pcre2_get_error_message(error, message.data(), message.size());
    throw std::invalid_argument("G2P: regex at " + std::to_string(offset) + ": " +
                                reinterpret_cast<const char*>(message.data()));
  }
}

std::optional<RegexMatch> Regex::Find(const Utf8Text& value, size_t offset) const {
  auto data = AllocateMatchData(impl_->code.get());
  const auto context = CreateMatchContext();
  return Match(impl_->code.get(), data.get(), context.get(), value, offset);
}

std::vector<RegexMatch> Regex::All(const Utf8Text& value) const {
  std::vector<RegexMatch> result;
  auto data = AllocateMatchData(impl_->code.get());
  const auto context = CreateMatchContext();
  size_t offset = 0;
  while (offset <= value.size()) {
    auto match = Match(impl_->code.get(), data.get(), context.get(), value, offset);
    if (!match) break;
    offset = match->end;
    const bool empty = match->begin == match->end;
    result.push_back(std::move(*match));
    if (empty) {
      if (offset == value.size()) break;
      ++offset;
      while (!value.IsBoundary(offset)) ++offset;
    }
  }
  return result;
}

}  // namespace ort_extensions::g2p
