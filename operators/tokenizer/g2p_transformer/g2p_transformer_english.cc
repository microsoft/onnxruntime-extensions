// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// English G2P semantics adapted from hexgrad/Misaki (Apache-2.0).

#include "g2p_transformer_english.h"
#include "frontend.h"
#include "pronunciation.h"
#include "espeak_fallback.h"
#include "op_def_struct.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace ort_extensions {
namespace {

using namespace english_g2p;
using Feature = std::variant<double, Text>;

std::filesystem::path CheckedDirectory(const std::filesystem::path& directory) {
  const auto manifest = G2PUtils::LoadJson(directory / "manifest.json");
  if (manifest.at("schema") != 2 || manifest.at("spacy") != "3.8.5" || manifest.at("english_model") != "3.8.0" ||
      manifest.at("unicode") != "15.0.0" || manifest.at("misaki") != "e820629b96334db28227df37f280e4836d46fadb") {
    throw std::invalid_argument("English G2P: incompatible resource manifest");
  }
  return directory;
}

// An integer or +/-0.5 stress annotation. Only comparisons with -1..1 matter, so large integers saturate.
double AnnotationStress(View value) {
  const double sign = value.front() == U'-' ? -1 : 1;
  if (G2PUtils::Has(U"+-", value.front())) value.remove_prefix(1);
  if (value == U"0.5") return sign * 0.5;
  double magnitude = 0;
  for (auto c : value) magnitude = std::min(magnitude * 10 + static_cast<double>(c - U'0'), 10.0);
  return sign * magnitude;
}

// With join_phonemes, unresolved parts contribute nothing, matching Kokoro's unk=''.
Token Merge(const std::vector<Token>& tokens, size_t first, size_t last, const Unicode& unicode,
            bool join_phonemes = false) {
  if (first >= last) throw std::logic_error("English G2P: empty token merge");
  Token merged;
  merged.is_head = tokens[first].is_head;
  merged.prespace = tokens[first].prespace;
  merged.whitespace = tokens[last - 1].whitespace;
  if (join_phonemes) merged.phonemes = Text{};
  std::set<double> stresses;
  std::set<Text> currencies;
  std::set<char32_t> flags;
  size_t largest = 0;
  for (size_t i = first; i < last; ++i) {
    const auto& token = tokens[i];
    merged.text += token.text;
    if (i + 1 < last) merged.text += token.whitespace;
    size_t weight = 0;
    for (auto c : token.text) weight += unicode.Lower(Text(1, c)) == Text(1, c) ? 1 : 2;
    if (i == first || weight > largest) {
      largest = weight;
      merged.tag = token.tag;
    }
    if (token.stress) stresses.insert(*token.stress);
    if (token.currency) currencies.insert(*token.currency);
    flags.insert(token.num_flags.begin(), token.num_flags.end());
    if (join_phonemes && token.phonemes) {
      if (token.prespace && !merged.phonemes->empty() && !unicode.Space(merged.phonemes->back()) &&
          !token.phonemes->empty())
        *merged.phonemes += U' ';
      *merged.phonemes += *token.phonemes;
    }
  }
  if (stresses.size() == 1) merged.stress = *stresses.begin();
  if (!currencies.empty()) merged.currency = *currencies.rbegin();
  merged.num_flags.assign(flags.begin(), flags.end());
  return merged;
}

Context Advance(Context context, const std::optional<Text>& phones, const Token& token) {
  if (phones) {
    for (auto c : *phones) {
      if (G2PUtils::Has(NonQuotePunctuation, c)) {
        context.following_vowel.reset();
        break;
      }
      if (G2PUtils::Has(Vowels, c) || G2PUtils::Has(Consonants, c)) {
        context.following_vowel = G2PUtils::Has(Vowels, c);
        break;
      }
    }
  }
  context.following_to =
      token.text == U"to" || token.text == U"To" || (token.text == U"TO" && (token.tag == U"TO" || token.tag == U"IN"));
  return context;
}

void Resolve(std::vector<Token>& group, const Unicode& unicode) {
  Text text;
  for (size_t i = 0; i < group.size(); ++i) text += group[i].text + (i + 1 < group.size() ? group[i].whitespace : U"");
  std::set<int> kinds;
  for (auto c : text)
    if (!G2PUtils::Has(Junk, c)) kinds.insert(unicode.Alpha(c) ? 0 : G2PUtils::Has(U"0123456789", c) ? 1 : 2);
  const bool prespace = G2PUtils::Has(text, U' ') || G2PUtils::Has(text, U'/') || kinds.size() > 1;
  for (size_t i = 0; i < group.size(); ++i) {
    auto& token = group[i];
    if (!token.phonemes) {
      if (i + 1 == group.size() && token.text.size() == 1 && G2PUtils::Has(NonQuotePunctuation, token.text[0])) {
        token.phonemes = token.text;
      } else if (std::all_of(token.text.begin(), token.text.end(), [](auto c) { return G2PUtils::Has(Junk, c); })) {
        token.phonemes = U"";
      }
    } else if (i)
      token.prespace = prespace;
  }
  if (prespace) return;
  std::vector<std::tuple<bool, size_t, size_t>> ranked;
  size_t primary_count = 0;
  for (size_t i = 0; i < group.size(); ++i) {
    if (!group[i].phonemes || group[i].phonemes->empty()) continue;
    const auto& phones = *group[i].phonemes;
    const bool primary = G2PUtils::Has(phones, U'\u02c8');
    size_t weight = 0;
    for (auto c : phones) weight += G2PUtils::Has(U"AIOQWY\u02a4\u02a7", c) ? 2 : 1;
    ranked.emplace_back(primary, weight, i);
    primary_count += primary;
  }
  if (ranked.size() == 2 && group[std::get<2>(ranked[0])].text.size() == 1) {
    auto& token = group[std::get<2>(ranked[1])];
    token.phonemes = Stress(token.phonemes, -0.5);
  } else if (ranked.size() >= 2 && primary_count > (ranked.size() + 1) / 2) {
    std::sort(ranked.begin(), ranked.end());
    for (size_t i = 0; i < ranked.size() / 2; ++i) {
      auto& token = group[std::get<2>(ranked[i])];
      token.phonemes = Stress(token.phonemes, -0.5);
    }
  }
}

}  // namespace

struct G2PTransformerEnglish::Input final : G2PTransformer::PreparedInput {
  std::vector<Text> words;
  std::map<size_t, Feature> annotations;
  std::vector<LexicalToken> lexical;
};

struct G2PTransformerEnglish::Impl {
  Impl(const std::filesystem::path& directory, bool british, const std::filesystem::path& espeak_library)
      : unicode(G2PUtils::LoadJson(CheckedDirectory(directory) / "unicode.json")),
        frontend(directory, unicode),
        pronouncer(directory, unicode, british),
        subtokens(
            G2PUtils::ToUtf8(U"^['\u2018\u2019]+|\\p{Lu}(?=\\p{Lu}\\p{Ll})|(?:^-)?(?:\\d?[,.]?\\d)+|[-_]+|"
                             U"['\u2018\u2019]{2,}|\\p{L}*?(?:['\u2018\u2019]\\p{L})*?\\p{Ll}(?=\\p{Lu})|"
                             U"\\p{L}+(?:['\u2018\u2019]\\p{L})*|[^-_\\p{L}'\u2018\u2019\\d]|['\u2018\u2019]+$")) {
    if (!espeak_library.empty()) fallback.emplace(directory, espeak_library, british, unicode);
  }

  Text Preprocess(View input, std::vector<Text>& words, std::map<size_t, Feature>& features) const {
    const auto bytes = G2PUtils::ToUtf8(unicode.Trim(input, false));
    Text text;
    size_t consumed = 0;
    for (const auto& match : links.All(bytes)) {
      const auto plain = G2PUtils::FromUtf8(std::string_view(bytes).substr(consumed, match.begin - consumed));
      text += plain;
      const auto preceding = unicode.Words(plain);
      words.insert(words.end(), preceding.begin(), preceding.end());
      const auto label = G2PUtils::FromUtf8(match.groups.at(1));
      auto feature = G2PUtils::FromUtf8(match.groups.at(2));
      const auto unsigned_feature = View(feature).substr(!feature.empty() && G2PUtils::Has(U"+-", feature[0]) ? 1 : 0);
      if (G2PUtils::AsciiDigits(unsigned_feature) || unsigned_feature == U"0.5") {
        features[words.size()] = AnnotationStress(feature);
      } else if (feature.size() > 1 && ((feature.front() == U'/' && feature.back() == U'/') ||
                                        (feature.front() == U'#' && feature.back() == U'#'))) {
        while (feature.size() > 1 && feature.back() == feature.front()) feature.pop_back();
        features[words.size()] = feature;
      }
      text += label;
      words.push_back(label);
      consumed = match.end;
    }
    const auto remaining = G2PUtils::FromUtf8(std::string_view(bytes).substr(consumed));
    text += remaining;
    const auto tail = unicode.Words(remaining);
    words.insert(words.end(), tail.begin(), tail.end());
    return text;
  }

  void Align(const std::vector<Text>& words, const std::map<size_t, Feature>& features,
             std::vector<Token>& tokens) const {
    Text original, lexical;
    std::vector<size_t> original_owner, lexical_owner;
    for (size_t i = 0; i < words.size(); ++i) {
      original += words[i];
      original_owner.insert(original_owner.end(), unicode.Lower(words[i]).size(), i);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
      lexical += tokens[i].text;
      lexical_owner.insert(lexical_owner.end(), unicode.Lower(tokens[i].text).size(), i);
    }
    original = unicode.Lower(original);
    lexical = unicode.Lower(lexical);
    const auto without_spaces = [&](View text) {
      Text value;
      for (auto c : text)
        if (!unicode.Space(c)) value += c;
      return value;
    };
    if (original.size() != original_owner.size() || lexical.size() != lexical_owner.size() ||
        without_spaces(original) != without_spaces(lexical)) {
      throw std::invalid_argument("English G2P: annotation alignment failed");
    }
    std::vector<std::set<size_t>> alignments(tokens.size());
    size_t a = 0, b = 0;
    while (a < original.size() && b < lexical.size()) {
      const auto x = original_owner[a], y = lexical_owner[b];
      if (words[x] == tokens[y].text && (!a || original_owner[a - 1] < x) && (!b || lexical_owner[b - 1] < y)) {
        alignments[y].insert(x);
        a += words[x].size();
        b += tokens[y].text.size();
      } else if (original[a] == lexical[b]) {
        alignments[y].insert(x);
        ++a;
        ++b;
      } else if (unicode.Space(original[a]))
        ++a;
      else if (unicode.Space(lexical[b]))
        ++b;
      else
        throw std::invalid_argument("English G2P: annotation characters do not align");
    }
    // An annotation applies to every token aligned with its word; the first becomes the head.
    for (const auto& [key, feature] : features) {
      size_t ordinal = 0;
      for (size_t i = 0; i < tokens.size(); ++i) {
        if (!alignments[i].count(key)) continue;
        const bool head = ordinal++ == 0;
        auto& token = tokens[i];
        if (const auto* stress = std::get_if<double>(&feature))
          token.stress = *stress;
        else {
          const auto& value = std::get<Text>(feature);
          if (value.front() == U'/') {
            token.is_head = head;
            const auto start = value.find_first_not_of(U'/');
            token.phonemes = head && start != Text::npos ? value.substr(start) : U"";
          } else {
            const auto start = value.find_first_not_of(U'#');
            token.num_flags = start == Text::npos ? U"" : value.substr(start);
          }
        }
      }
    }
  }

  struct Group {
    std::vector<Token> tokens;
    bool compound = false;
  };

  std::vector<Group> Retokenize(const std::vector<Token>& tokens) const {
    static const std::set<Text> punctuation_tags{U".",  U",", U"-LRB-", U"-RRB-", U"``", U"\"\"",
                                                 U"''", U":", U"$",     U"#",     U"NFP"};
    static const std::map<Text, Text> punctuation_phones{
        {U"-LRB-", U"("}, {U"-RRB-", U")"}, {U"``", U"\u201c"}, {U"\"\"", U"\u201d"}, {U"''", U"\u201d"}};
    std::optional<Text> currency;
    std::vector<Group> groups;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& source = tokens[i];
      std::vector<Token> parts;
      if (!source.alias && !source.phonemes) {
        for (const auto& match : subtokens.All(G2PUtils::ToUtf8(source.text))) {
          Token token;
          token.text = G2PUtils::FromUtf8(match.groups[0]);
          token.tag = source.tag;
          token.stress = source.stress;
          token.num_flags = source.num_flags;
          parts.push_back(std::move(token));
        }
      } else
        parts.push_back(source);
      if (parts.empty()) throw std::runtime_error("English G2P: no subtokens produced");
      parts.back().whitespace = source.whitespace;
      for (size_t j = 0; j < parts.size(); ++j) {
        auto token = parts[j];
        if (token.alias || token.phonemes) {
        } else if (token.tag == U"$" && (token.text == U"$" || token.text == U"\u00a3" || token.text == U"\u20ac")) {
          currency = token.text;
          token.phonemes = U"";
        } else if (token.tag == U":" && (token.text == U"-" || token.text == U"\u2013")) {
          token.phonemes = U"\u2014";
        } else if (punctuation_tags.count(token.tag) && !std::all_of(token.text.begin(), token.text.end(), [&](auto c) {
                     const auto lower = unicode.Lower(Text(1, c));
                     return lower.size() == 1 && lower[0] >= U'a' && lower[0] <= U'z';
                   })) {
          const auto found = punctuation_phones.find(token.tag);
          token.phonemes = found == punctuation_phones.end() ? Text{} : found->second;
          if (found == punctuation_phones.end())
            for (auto c : token.text)
              if (G2PUtils::Has(Punctuation, c)) *token.phonemes += c;
        } else if (currency) {
          if (token.tag != U"CD")
            currency.reset();
          else if (j + 1 == parts.size() && (i + 1 == tokens.size() || tokens[i + 1].tag != U"CD"))
            token.currency = currency;
        } else if (j && j + 1 < parts.size() && token.text == U"2" && unicode.Alpha(parts[j - 1].text.back()) &&
                   unicode.Alpha(parts[j + 1].text.front()))
          token.alias = U"to";
        if (token.alias || token.phonemes)
          groups.push_back({{std::move(token)}, false});
        else if (!groups.empty() && groups.back().compound && groups.back().tokens.back().whitespace.empty()) {
          token.is_head = false;
          groups.back().tokens.push_back(std::move(token));
        } else {
          const bool compound = token.whitespace.empty();
          groups.push_back({{std::move(token)}, compound});
        }
      }
    }
    for (auto& group : groups)
      if (group.tokens.size() == 1) group.compound = false;
    return groups;
  }

  void PronounceGroup(Group& group, Context& context) const {
    auto& tokens = group.tokens;
    if (!group.compound) {
      auto& token = tokens.front();
      if (!token.phonemes) token.phonemes = pronouncer(token, context).phonemes;
      if (!token.phonemes && fallback) token.phonemes = fallback->Pronounce(token.text);
      context = Advance(context, token.phonemes, token);
      return;
    }
    size_t left = 0, right = tokens.size();
    bool use_fallback = false;
    while (left < right) {
      std::optional<Token> merged;
      Pronunciation pronunciation;
      const bool already_resolved = std::any_of(tokens.begin() + left, tokens.begin() + right, [](const Token& token) {
        return token.alias.has_value() || token.phonemes.has_value();
      });
      if (!already_resolved) {
        merged = Merge(tokens, left, right, unicode);
        pronunciation = pronouncer(*merged, context);
      }
      if (pronunciation.phonemes) {
        tokens[left].phonemes = pronunciation.phonemes;
        for (size_t i = left + 1; i < right; ++i) tokens[i].phonemes = U"";
        context = Advance(context, pronunciation.phonemes, *merged);
        right = left;
        left = 0;
      } else if (left + 1 < right)
        ++left;
      else {
        auto& token = tokens[--right];
        if (!token.phonemes) {
          if (std::all_of(token.text.begin(), token.text.end(), [](auto c) { return G2PUtils::Has(Junk, c); })) {
            token.phonemes = U"";
          } else if (fallback) {
            use_fallback = true;
            break;
          }
        }
        left = 0;
      }
    }
    if (use_fallback) {
      tokens[0].phonemes = fallback->Pronounce(Merge(tokens, 0, tokens.size(), unicode).text);
      for (size_t i = 1; i < tokens.size(); ++i) tokens[i].phonemes = U"";
    } else
      Resolve(tokens, unicode);
  }

  std::unique_ptr<Input> PreparePOSFeatures(std::string_view input) const {
    auto prepared = std::make_unique<Input>();
    auto text = Preprocess(G2PUtils::FromUtf8(input), prepared->words, prepared->annotations);
    if (text.size() > 1000000) throw std::out_of_range("English G2P: exceeds spaCy's 1000000-character limit");
    prepared->lexical = frontend.PreparePOSFeatures(text);
    return prepared;
  }

  std::string Run(const Input& input, const ortc::Tensor<float>& pos_scores) const {
    auto lexical_tokens = input.lexical;
    frontend.ApplyTags(lexical_tokens, pos_scores);
    std::vector<Token> tokens;
    for (const auto& lexical : lexical_tokens) {
      Token token;
      token.text = lexical.text;
      token.tag = lexical.tag;
      token.whitespace = lexical.whitespace;
      tokens.push_back(std::move(token));
    }
    if (!input.annotations.empty()) Align(input.words, input.annotations, tokens);
    std::vector<Token> folded;
    for (auto& token : tokens) {
      if (!folded.empty() && !token.is_head) {
        std::vector<Token> pair{std::move(folded.back()), std::move(token)};
        folded.back() = Merge(pair, 0, 2, unicode, true);
      } else
        folded.push_back(std::move(token));
    }
    auto groups = Retokenize(folded);
    Context context;
    for (auto group = groups.rbegin(); group != groups.rend(); ++group) PronounceGroup(*group, context);
    // Kokoro's tokens_to_ps: unset phonemes are empty, whitespace becomes one space, and the result is stripped.
    Text phonemes;
    for (const auto& group : groups) {
      const auto token = group.compound ? Merge(group.tokens, 0, group.tokens.size(), unicode, true) : group.tokens[0];
      // Misaki's default (non-2.0) version writes the flap and glottal stop as T and t.
      if (token.phonemes)
        phonemes += G2PUtils::Replace(G2PUtils::Replace(*token.phonemes, U"\u027e", U"T"), U"\u0294", U"t");
      if (!token.whitespace.empty()) phonemes += U' ';
    }
    return G2PUtils::ToUtf8(unicode.Trim(phonemes));
  }

  Unicode unicode;
  Frontend frontend;
  Pronouncer pronouncer;
  std::optional<EspeakFallback> fallback;
  Regex links{R"(\[([^\]]+)\]\(([^\)]*)\))"};
  Regex subtokens;
};

G2PTransformerEnglish::G2PTransformerEnglish(const std::filesystem::path& resources, bool british,
                                             const std::filesystem::path& espeak_library)
    : impl_(std::make_unique<Impl>(resources, british, espeak_library)) {}

G2PTransformerEnglish::~G2PTransformerEnglish() = default;

std::unique_ptr<G2PTransformer::PreparedInput> G2PTransformerEnglish::PreparePOSFeatures(
    std::string_view text, size_t max_tokens, ortc::Tensor<int64_t>& pos_features) const {
  auto input = impl_->PreparePOSFeatures(text);
  // Whitespace tokens never produce phonemes; a word or punctuation token normally produces at least one.
  const auto spoken = std::count_if(input->lexical.begin(), input->lexical.end(), [&](const LexicalToken& token) {
    return !std::all_of(token.text.begin(), token.text.end(), [&](char32_t c) { return impl_->unicode.Space(c); });
  });
  if (static_cast<size_t>(spoken) > max_tokens) {
    throw std::out_of_range("English G2P: " + std::to_string(spoken) + " tokens exceed the model's limit of " +
                            std::to_string(max_tokens));
  }
  const auto features = impl_->frontend.Features(input->lexical);
  auto* data = pos_features.Allocate({static_cast<int64_t>(input->lexical.size()), 6, 4});
  if (!features.empty()) {
    if (!data) throw std::bad_alloc();
    std::copy(features.begin(), features.end(), data);
  }
  return input;
}

std::string G2PTransformerEnglish::Compute(const PreparedInput& prepared, const ortc::Tensor<float>& pos_scores) const {
  return impl_->Run(static_cast<const Input&>(prepared), pos_scores);
}

}  // namespace ort_extensions