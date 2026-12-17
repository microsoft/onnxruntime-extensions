// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// spaCy/Thinc-compatible tokenization and feature extraction (MIT).

#include "frontend.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include "op_def_struct.h"

namespace ort_extensions::english_g2p {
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

Frontend::Frontend(const std::filesystem::path& directory, const Unicode& unicode)
    : unicode_(unicode),
      config_(G2PUtils::LoadJson(directory / "tokenizer.json")),
      prefix_(config_.at("prefix")),
      suffix_(config_.at("suffix")),
      infix_(config_.at("infix")),
      url_(config_.at("url")) {
  if (config_.at("embeddings").size() != 6 || config_.at("labels").size() != 50) {
    throw std::invalid_argument("English G2P: incompatible tagger configuration");
  }
  const std::array<uint32_t, 6> rows{5000, 1000, 2500, 2500, 50, 50};
  for (size_t i = 0; i < rows.size(); ++i) {
    if (config_.at("embeddings")[i].at("rows") != rows[i] || config_.at("embeddings")[i].at("seed") != 8 + i) {
      throw std::invalid_argument("English G2P: invalid hash-embedding parameters");
    }
  }
  for (const auto& label : config_.at("labels")) labels_.push_back(G2PUtils::FromUtf8(label.get<std::string>()));
  for (const auto& entry : config_.at("rules").items()) {
    auto split = Tokenize(G2PUtils::FromUtf8(entry.key()), false);
    if (split.empty()) continue;
    Exception rule;
    rule.key = entry.key();
    for (const auto& token : split) rule.pattern.push_back(token.text);
    exceptions_[rule.pattern.front()].push_back(std::move(rule));
  }
}

void Frontend::Emit(std::vector<LexicalToken>& tokens, View text, const Json* rule) const {
  const auto bytes = G2PUtils::ToUtf8(text);
  Text norm = unicode_.Lower(text);
  const auto found = config_.at("norms").find(std::to_string(HashBytes(bytes)));
  if (found != config_.at("norms").end()) norm = G2PUtils::FromUtf8(found->get<std::string>());
  if (rule && !rule->at("norm").is_null()) norm = G2PUtils::FromUtf8(rule->at("norm").get<std::string>());
  tokens.push_back({Text(text), std::move(norm), {}, {}});
}

void Frontend::Segment(std::vector<LexicalToken>& tokens, std::string span, bool special_cases) const {
  const auto& rules = config_.at("rules");
  std::vector<std::string> prefixes, suffixes;
  while (!span.empty() && !(special_cases && rules.contains(span))) {
    const auto prefix = prefix_.Find(span);
    const size_t left = prefix && prefix->begin == 0 ? prefix->end : 0;
    if (left && left < span.size() && special_cases && rules.contains(span.substr(left))) {
      prefixes.push_back(span.substr(0, left));
      span.erase(0, left);
      break;
    }
    const auto suffix = suffix_.Find(std::string_view(span).substr(left));
    const size_t right = suffix && suffix->end == span.size() - left ? suffix->end - suffix->begin : 0;
    if (right && right < span.size() && special_cases && rules.contains(span.substr(0, span.size() - right))) {
      suffixes.push_back(span.substr(span.size() - right));
      span.resize(span.size() - right);
      break;
    }
    if (!left && !right) break;
    if (left) prefixes.push_back(span.substr(0, left));
    if (right) suffixes.push_back(span.substr(span.size() - right));
    span = span.substr(left, span.size() - left - right);
  }
  for (const auto& prefix : prefixes) Emit(tokens, G2PUtils::FromUtf8(prefix));
  if (!span.empty()) {
    const auto url = url_.Find(span);
    if (special_cases && rules.contains(span)) {
      for (const auto& token : rules.at(span))
        Emit(tokens, G2PUtils::FromUtf8(token.at("text").get<std::string>()), &token);
    } else if (url && url->begin == 0) {
      Emit(tokens, G2PUtils::FromUtf8(span));
    } else {
      size_t start = 0;
      for (const auto& match : infix_.All(span)) {
        if (match.begin == 0) continue;
        if (match.begin > start)
          Emit(tokens, G2PUtils::FromUtf8(std::string_view(span).substr(start, match.begin - start)));
        if (match.end > match.begin)
          Emit(tokens, G2PUtils::FromUtf8(std::string_view(span).substr(match.begin, match.end - match.begin)));
        start = match.end;
      }
      if (start < span.size()) Emit(tokens, G2PUtils::FromUtf8(std::string_view(span).substr(start)));
    }
  }
  for (auto i = suffixes.rbegin(); i != suffixes.rend(); ++i) Emit(tokens, G2PUtils::FromUtf8(*i));
}

std::vector<LexicalToken> Frontend::Tokenize(View text, bool special_cases) const {
  std::vector<LexicalToken> tokens;
  size_t offset = 0;
  while (offset < text.size()) {
    size_t start = offset++;
    const bool space = unicode_.Space(text[start]);
    while (offset < text.size() && unicode_.Space(text[offset]) == space) ++offset;
    if (space && start && text[start] == U' ' && !tokens.empty()) {
      tokens.back().whitespace = U" ";
      ++start;
    }
    if (offset > start) Segment(tokens, G2PUtils::ToUtf8(text.substr(start, offset - start)), special_cases);
  }
  return tokens;
}

void Frontend::Regroup(std::vector<LexicalToken>& tokens) const {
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
  std::vector<LexicalToken> result;
  for (size_t i = 0; i < tokens.size();) {
    const auto found = selected.find(i);
    if (found == selected.end()) {
      result.push_back(std::move(tokens[i++]));
      continue;
    }
    const auto end = found->second;
    Text text;
    for (size_t j = i; j < end; ++j) text += tokens[j].text + (j + 1 < end ? tokens[j].whitespace : U"");
    const auto rule = config_.at("rules").find(G2PUtils::ToUtf8(text));
    if (rule == config_.at("rules").end()) {
      while (i < end) result.push_back(std::move(tokens[i++]));
      continue;
    }
    size_t cursor = 0;
    for (const auto& item : *rule) {
      const auto part = G2PUtils::FromUtf8(item.at("text").get<std::string>());
      Emit(result, part, &item);
      cursor += part.size();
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

uint64_t Frontend::StringId(View value) const {
  if (value.empty()) return 0;
  const auto bytes = G2PUtils::ToUtf8(value);
  const auto reserved = config_.at("symbols").find(bytes);
  return reserved == config_.at("symbols").end() ? HashBytes(bytes) : reserved->get<uint64_t>();
}

std::vector<int64_t> Frontend::Features(const std::vector<LexicalToken>& tokens) const {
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
      const auto& embedding = config_.at("embeddings")[i];
      for (auto hash : HashFeature(features[i], embedding.at("seed").get<uint32_t>())) {
        result.push_back(hash % embedding.at("rows").get<uint32_t>());
      }
    }
  }
  return result;
}

std::vector<LexicalToken> Frontend::PreparePOSFeatures(View text) const {
  auto tokens = Tokenize(text, true);
  Regroup(tokens);
  return tokens;
}

void Frontend::ApplyTags(std::vector<LexicalToken>& tokens, const ortc::Tensor<float>& scores) const {
  const std::vector<int64_t> shape{static_cast<int64_t>(tokens.size()), 50};
  if ((!scores && !tokens.empty()) || (scores && scores.Shape() != shape)) {
    throw std::invalid_argument("English G2P: POS scores must have shape [prepared token count, 50]");
  }
  if (tokens.empty()) return;
  const float* data = scores.Data();
  if (!data) throw std::invalid_argument("English G2P: POS scores have no data");
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto* begin = data + 50 * i;
    if (!std::all_of(begin, begin + 50, [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("English G2P: POS scores must be finite");
    tokens[i].tag = labels_.at(static_cast<size_t>(std::max_element(begin, begin + 50) - begin));
  }
}

}  // namespace ort_extensions::english_g2p
