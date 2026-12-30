// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// spaCy/Thinc-compatible tokenization and feature extraction (MIT).

#include "pos_tokenizer.h"
#include "spacy_patterns.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include "op_def_struct.h"

namespace ort_extensions::g2p::english {
namespace {

uint64_t HashBytes(std::string_view input) {
  constexpr uint64_t m = 0xc6a4a7935bd1e995ULL;
  uint64_t h = 1 ^ (static_cast<uint64_t>(input.size()) * m);
  size_t offset = 0;
  while (offset + 8 <= input.size()) {
    uint64_t k = 0;
    for (unsigned shift = 0; shift < 8; ++shift) {
      k |= static_cast<uint64_t>(static_cast<uint8_t>(input[offset + shift])) << (8 * shift);
    }
    k *= m;
    k ^= k >> 47;
    k *= m;
    h = (h ^ k) * m;
    offset += 8;
  }
  if (offset != input.size()) {
    for (unsigned shift = 0; offset + shift < input.size(); ++shift) {
      h ^= static_cast<uint64_t>(static_cast<uint8_t>(input[offset + shift])) << (8 * shift);
    }
    h *= m;
  }
  h ^= h >> 47;
  h *= m;
  return h ^ (h >> 47);
}
uint64_t Mix(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  return h ^ (h >> 33);
}
std::array<uint32_t, 4> HashFeature(uint64_t input, uint32_t seed) {
  // Thinc calls this MurmurHash3_x86_128_uint64, but uses the 64-bit mixing constants.
  uint64_t a = input * 0x87c37b91114253d5ULL;
  a = (a << 31) | (a >> 33);
  a = (a * 0x4cf5ad432745937fULL) ^ seed ^ 8;
  uint64_t b = seed ^ 8;
  a += b;
  b += a;
  a = Mix(a);
  b = Mix(b);
  a += b;
  b += a;
  return {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b),
          static_cast<uint32_t>(b >> 32)};
}
Text WordShape(View text, const Unicode& unicode) {
  if (text.size() >= 100) return U"LONG";
  Text result;
  char32_t previous = 0;
  unsigned repeated = 0;
  for (auto c : text) {
    const auto symbol = unicode.Alpha(c) ? (unicode.Uppercase(c) ? U'X' : U'x') : unicode.Digit(c) ? U'd' : c;
    repeated = symbol == previous ? repeated + 1 : 0;
    if (repeated < 4) result += symbol;
    previous = symbol;
  }
  return result;
}

}  // namespace

POSTokenizer::POSTokenizer(const std::filesystem::path& directory, const Unicode& unicode)
    : POSTokenizer(unicode, G2PUtils::LoadJson(directory / "tokenizer.json")) {}

// The affix, infix, and URL patterns are compiled in (spacy_patterns.h); tokenizer.json supplies the data tables.
POSTokenizer::POSTokenizer(const Unicode& unicode, const Json& config)
    : unicode_(unicode),
      prefix_(std::string(kSpacyPrefix)),
      suffix_(std::string(kSpacySuffix)),
      infix_(std::string(kSpacyInfix)),
      url_(std::string(kSpacyUrl)) {
  const auto& embeddings = config.at("embeddings");
  const auto& labels = config.at("labels");
  if (!embeddings.is_array() || embeddings.size() != embeddings_.size() ||
      !labels.is_array() || labels.size() != 50) {
    throw std::invalid_argument("English G2P: incompatible tagger configuration");
  }
  const std::array<uint32_t, 6> rows{5000, 1000, 2500, 2500, 50, 50};
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& embedding = embeddings.at(i);
    if (embedding.at("rows") != rows[i] || embedding.at("seed") != 8 + i) {
      throw std::invalid_argument("English G2P: invalid hash-embedding parameters");
    }
    embeddings_[i] = {rows[i], static_cast<uint32_t>(8 + i)};
  }
  for (const auto& label : labels) labels_.push_back(G2PUtils::FromUtf8(label.get<std::string>()));
  const auto& norms = config.at("norms");
  const auto& symbols = config.at("symbols");
  const auto& rules = config.at("rules");
  if (!norms.is_object() || !symbols.is_object() || !rules.is_object()) {
    throw std::invalid_argument("English G2P: invalid tokenizer lookup tables");
  }
  for (const auto& entry : norms.items()) {
    const auto& key = entry.key();
    uint64_t hash = 0;
    const auto parsed = std::from_chars(key.data(), key.data() + key.size(), hash);
    if (parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size()) {
      throw std::invalid_argument("English G2P: invalid normalization hash");
    }
    norms_.emplace(hash, G2PUtils::FromUtf8(entry.value().get<std::string>()));
  }
  for (const auto& entry : symbols.items())
    symbols_.emplace(G2PUtils::FromUtf8(entry.key()), entry.value().get<uint64_t>());
  // Keep the source iteration order for stable tie-breaking when compiling exceptions.
  for (const auto& entry : rules.items()) {
    if (!entry.value().is_array() || entry.value().empty())
      throw std::invalid_argument("English G2P: empty or invalid tokenizer rule");
    auto& parts = rules_[entry.key()];
    longest_rule_ = std::max(longest_rule_, entry.key().size());
    for (const auto& token : entry.value()) {
      auto text = G2PUtils::FromUtf8(token.at("text").get<std::string>());
      if (text.empty()) throw std::invalid_argument("English G2P: empty tokenizer rule token");
      const auto& norm = token.at("norm");
      parts.push_back({std::move(text), norm.is_null()
                                          ? std::nullopt
                                          : std::optional<Text>{G2PUtils::FromUtf8(norm.get<std::string>())}});
    }
    auto split = SplitOnWhitespace(G2PUtils::FromUtf8(entry.key()), false);
    if (split.empty()) continue;
    Exception rule;
    for (const auto& token : split) rule.pattern.push_back(token.text);
    exceptions_[rule.pattern.front()].push_back(std::move(rule));
  }
}

void POSTokenizer::Emit(std::vector<SpacyToken>& tokens, View text, const Text* norm) const {
  if (norm) {
    tokens.push_back({Text(text), *norm, {}, {}});
    return;
  }
  const auto found = norms_.find(HashBytes(G2PUtils::ToUtf8(text)));
  tokens.push_back({Text(text), found == norms_.end() ? unicode_.Lower(text) : found->second, {}, {}});
}

void POSTokenizer::EmitRule(std::vector<SpacyToken>& tokens, const RuleToken& rule) const {
  Emit(tokens, rule.text, rule.norm ? &*rule.norm : nullptr);
}

void POSTokenizer::SplitAffixes(std::vector<SpacyToken>& tokens, Utf8Text span, bool special_cases) const {
  // Rule keys are short, so skipping longer spans keeps each affix step independent of the span length.
  const auto has_rule = [&](std::string_view value) {
    return special_cases && value.size() <= longest_rule_ && rules_.find(std::string(value)) != rules_.end();
  };
  std::vector<std::string_view> prefixes, suffixes;
  while (!span.empty() && !has_rule(span.View())) {
    const auto prefix = prefix_.Find(span);
    const size_t left = prefix && prefix->begin == 0 ? prefix->end : 0;
    if (left && left < span.size() && has_rule(span.View().substr(left))) {
      prefixes.push_back(span.View().substr(0, left));
      span = span.Substr(left);
      break;
    }
    const auto suffix = FindSuffix(span.Substr(left));
    const size_t right = suffix && suffix->end == span.size() - left ? suffix->end - suffix->begin : 0;
    if (right && right < span.size() && has_rule(span.View().substr(0, span.size() - right))) {
      suffixes.push_back(span.View().substr(span.size() - right));
      span = span.Substr(0, span.size() - right);
      break;
    }
    if (!left && !right) break;
    if (left) prefixes.push_back(span.View().substr(0, left));
    if (right) suffixes.push_back(span.View().substr(span.size() - right));
    span = span.Substr(left, span.size() - left - right);
  }
  for (const auto& prefix : prefixes) Emit(tokens, G2PUtils::FromUtf8(prefix));
  if (!span.empty()) {
    const auto bytes = span.View();
    const auto url = url_.Find(span);
    const auto rule = special_cases ? rules_.find(std::string(bytes)) : rules_.end();
    if (rule != rules_.end()) {
      for (const auto& token : rule->second) EmitRule(tokens, token);
    } else if (url && url->begin == 0) {
      Emit(tokens, G2PUtils::FromUtf8(bytes));
    } else {
      size_t start = 0;
      for (const auto& match : infix_.All(span)) {
        if (match.begin == 0) continue;
        if (match.begin > start) Emit(tokens, G2PUtils::FromUtf8(bytes.substr(start, match.begin - start)));
        if (match.end > match.begin)
          Emit(tokens, G2PUtils::FromUtf8(bytes.substr(match.begin, match.end - match.begin)));
        start = match.end;
      }
      if (start < bytes.size()) Emit(tokens, G2PUtils::FromUtf8(bytes.substr(start)));
    }
  }
  for (auto i = suffixes.rbegin(); i != suffixes.rend(); ++i) Emit(tokens, G2PUtils::FromUtf8(*i));
}

// Equivalent to suffix_.Find(value) for spaCy's suffix patterns (kSpacySuffix): every alternative matches at most a few
// code points except `\.\.+$`, which also matches the tail of any longer match. Searching only the tail, and widening
// the window only while the match reaches its start, keeps runs of punctuation linear instead of rescanning the span
// per suffix.
std::optional<RegexMatch> POSTokenizer::FindSuffix(const Utf8Text& value) const {
  size_t start = value.size(), stepped = 0;
  for (size_t window = 16;; window *= 2) {
    for (; start && stepped < window; ++stepped) {
      do --start;
      while (start && !value.IsBoundary(start));
    }
    auto match = suffix_.Find(value, start);
    if (!match || match->begin != start || !start) return match;
  }
}

std::vector<SpacyToken> POSTokenizer::SplitOnWhitespace(View text, bool special_cases) const {
  std::vector<SpacyToken> tokens;
  size_t offset = 0;
  while (offset < text.size()) {
    size_t start = offset++;
    const bool space = unicode_.Space(text[start]);
    while (offset < text.size() && unicode_.Space(text[offset]) == space) ++offset;
    if (space && start && text[start] == U' ' && !tokens.empty()) {
      tokens.back().whitespace = U" ";
      ++start;
    }
    if (offset > start) {
      const auto span = G2PUtils::ToUtf8(text.substr(start, offset - start));
      SplitAffixes(tokens, Utf8Text(span), special_cases);
    }
  }
  return tokens;
}

void POSTokenizer::ApplyMultiTokenRules(std::vector<SpacyToken>& tokens) const {
  struct Match {
    size_t begin, end;
  };
  std::vector<Match> matches;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto found = exceptions_.find(tokens[i].text);
    if (found == exceptions_.end()) continue;
    for (const auto& rule : found->second) {
      if (rule.pattern.size() > tokens.size() - i) continue;
      size_t j = 0;
      while (j < rule.pattern.size() && rule.pattern[j] == tokens[i + j].text) ++j;
      if (j == rule.pattern.size()) matches.push_back({i, i + j});
    }
  }
  std::stable_sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
    return a.end - a.begin != b.end - b.begin ? a.end - a.begin > b.end - b.begin : a.begin < b.begin;
  });
  std::vector<bool> occupied(tokens.size(), false);
  std::unordered_map<size_t, size_t> selected;
  for (const auto& match : matches) {
    if (!occupied[match.begin] && !occupied[match.end - 1]) selected.emplace(match.begin, match.end);
    std::fill(occupied.begin() + match.begin, occupied.begin() + match.end, true);
  }
  std::vector<SpacyToken> result;
  for (size_t i = 0; i < tokens.size();) {
    const auto found = selected.find(i);
    if (found == selected.end()) {
      result.push_back(std::move(tokens[i++]));
      continue;
    }
    const auto end = found->second;
    Text text;
    for (size_t j = i; j < end; ++j) text += tokens[j].text + (j + 1 < end ? tokens[j].whitespace : U"");
    const auto rule = rules_.find(G2PUtils::ToUtf8(text));
    if (rule == rules_.end()) {
      while (i < end) result.push_back(std::move(tokens[i++]));
      continue;
    }
    size_t cursor = 0;
    for (const auto& item : rule->second) {
      EmitRule(result, item);
      cursor += item.text.size();
      if (cursor < text.size() && text[cursor] == U' ') {
        result.back().whitespace = U" ";
        ++cursor;
      }
    }
    result.back().whitespace = tokens[end - 1].whitespace;
    i = end;
  }
  tokens = std::move(result);
}

uint64_t POSTokenizer::StringId(View value) const {
  if (value.empty()) return 0;
  const auto reserved = symbols_.find(Text(value));
  return reserved == symbols_.end() ? HashBytes(G2PUtils::ToUtf8(value)) : reserved->second;
}

std::vector<int64_t> POSTokenizer::ToPOSFeatures(const std::vector<SpacyToken>& tokens) const {
  std::vector<int64_t> result;
  result.reserve(tokens.size() * 24);
  for (const auto& token : tokens) {
    if (token.text.empty()) throw std::runtime_error("English G2P: empty lexical token");
    const std::array<uint64_t, 6> features{
        StringId(token.normalized),
        StringId(View(token.text).substr(0, 1)),
        StringId(View(token.text).substr(token.text.size() > 3 ? token.text.size() - 3 : 0)),
        StringId(WordShape(token.text, unicode_)),
        static_cast<uint64_t>(!token.whitespace.empty()),
        static_cast<uint64_t>(
            std::all_of(token.text.begin(), token.text.end(), [&](auto c) { return unicode_.Space(c); }))};
    for (size_t i = 0; i < features.size(); ++i) {
      const auto& embedding = embeddings_[i];
      for (auto hash : HashFeature(features[i], embedding.seed)) {
        result.push_back(hash % embedding.rows);
      }
    }
  }
  return result;
}

std::vector<SpacyToken> POSTokenizer::ToTokens(View text) const {
  auto tokens = SplitOnWhitespace(text, true);
  ApplyMultiTokenRules(tokens);
  return tokens;
}

OrtxStatus POSTokenizer::ApplyTags(std::vector<SpacyToken>& tokens, const ortc::Tensor<float>& scores) const {
  const std::vector<int64_t> shape{static_cast<int64_t>(tokens.size()), 50};
  if ((!scores && !tokens.empty()) || (scores && scores.Shape() != shape)) {
    return {kOrtxErrorInvalidArgument, "English G2P: POS scores must have shape [token count, 50]"};
  }
  if (tokens.empty()) return {};
  const float* data = scores.Data();
  if (!data) return {kOrtxErrorInvalidArgument, "English G2P: POS scores have no data"};
  if (!std::all_of(data, data + 50 * tokens.size(), [](float value) { return std::isfinite(value); }))
    return {kOrtxErrorInvalidArgument, "English G2P: POS scores must be finite"};
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto* begin = data + 50 * i;
    tokens[i].tag = labels_[static_cast<size_t>(std::max_element(begin, begin + 50) - begin)];
  }
  return {};
}

}  // namespace ort_extensions::g2p::english
