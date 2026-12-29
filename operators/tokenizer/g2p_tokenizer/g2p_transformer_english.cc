// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// English G2P semantics adapted from hexgrad/Misaki (Apache-2.0).

#include "g2p_transformer.h"
#include "pos_tokenizer.h"
#include "pronunciation.h"
#include "op_def_struct.h"
#include "../../../shared/api/c_api_utils.hpp"  // CppAllocator

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>

namespace ort_extensions::g2p::english {
namespace {

// A [word](annotation) link's stress value, or its /phonemes/ or #number flags#.
using Annotation = std::variant<double, Text>;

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

// A [label](annotation) link, as byte offsets and views into the searched text.
struct Link {
  size_t begin, end;
  std::string_view label, annotation;
};

// The matches of Misaki's LINK_REGEX, \[([^\]]+)\]\(([^\)]*)\), in linear time. A label runs from a '[' to the next
// ']', so when that ']' does not start a "(...)", no '[' before it starts a link either. A regex search would instead
// rescan the rest of the text from every '['. The delimiters are ASCII, so byte offsets stay on UTF-8 boundaries.
std::vector<Link> FindLinks(std::string_view text) {
  std::vector<Link> links;
  auto open = text.find('[');
  while (open != std::string_view::npos) {
    const auto close = text.find(']', open + 1);
    if (close == std::string_view::npos) break;
    if (close > open + 1 && close + 1 < text.size() && text[close + 1] == '(') {
      const auto end = text.find(')', close + 2);
      if (end == std::string_view::npos) break;
      links.push_back(
          {open, end + 1, text.substr(open + 1, close - open - 1), text.substr(close + 2, end - close - 2)});
      open = text.find('[', end + 1);
    } else {
      open = text.find('[', close + 1);
    }
  }
  return links;
}

// Pronouncing an unspaced compound tries runs of adjacent pieces against the lexicon, longest first, so its cost grows
// with the cube of the piece count. A request may pass the lexicon this many code points per code point of its text,
// and at least kMinCompoundWork. Ordinary sentences use a few thousand and a 233-character URL about 240,000; past the
// budget, Phonemize fails instead of stalling.
constexpr size_t kCompoundWorkPerCharacter = 64;
constexpr size_t kMinCompoundWork = size_t{1} << 20;

// Misaki's merge_tokens tag weight: one per character that lowercasing leaves unchanged, two per other character.
size_t TagWeight(View text, const Unicode& unicode) {
  size_t weight = 0;
  for (auto c : text) weight += unicode.Lower(Text(1, c)) == Text(1, c) ? 1 : 2;
  return weight;
}

// Misaki's merge_tokens. With join_phonemes, unresolved parts contribute nothing, matching Kokoro's unk=''.
MisakiToken Merge(const std::vector<MisakiToken>& tokens, size_t first, size_t last, const Unicode& unicode,
                  bool join_phonemes = false) {
  if (first >= last) throw std::logic_error("English G2P: empty token merge");
  MisakiToken merged;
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
    const auto weight = TagWeight(token.text, unicode);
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

// folded = Merge({folded, token}, join_phonemes) in place, for Misaki's fold_left. folded_weight is the TagWeight of
// folded.text. Appending instead of rebuilding the merged text keeps folding a long run of tokens linear.
void FoldInto(MisakiToken& folded, size_t& folded_weight, MisakiToken&& token, const Unicode& unicode) {
  const auto weight = TagWeight(token.text, unicode);
  if (weight > folded_weight) folded.tag = std::move(token.tag);
  folded_weight += TagWeight(folded.whitespace, unicode) + weight;
  folded.text += folded.whitespace;
  folded.text += token.text;
  folded.whitespace = std::move(token.whitespace);
  folded.alias.reset();
  if (token.stress) {
    if (!folded.stress)
      folded.stress = token.stress;
    else if (*folded.stress != *token.stress)
      folded.stress.reset();
  }
  if (token.currency && (!folded.currency || *folded.currency < *token.currency)) folded.currency = token.currency;
  if (!folded.num_flags.empty() || !token.num_flags.empty()) {
    std::set<char32_t> flags(folded.num_flags.begin(), folded.num_flags.end());
    flags.insert(token.num_flags.begin(), token.num_flags.end());
    folded.num_flags.assign(flags.begin(), flags.end());
  }
  if (!folded.phonemes) folded.phonemes = Text{};
  if (token.phonemes) {
    if (token.prespace && !folded.phonemes->empty() && !unicode.Space(folded.phonemes->back()) &&
        !token.phonemes->empty())
      *folded.phonemes += U' ';
    *folded.phonemes += *token.phonemes;
  }
}

// Misaki's token_context.
Context Advance(Context context, const std::optional<Text>& phones, const MisakiToken& token) {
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
  context.following_to = IsTo(token.text, token.tag);
  return context;
}

bool AllJunk(View text) {
  return std::all_of(text.begin(), text.end(), [](auto c) { return G2PUtils::Has(Junk, c); });
}

// Misaki's resolve_tokens.
void Resolve(std::vector<MisakiToken>& group, const Unicode& unicode) {
  Text text;
  for (size_t i = 0; i < group.size(); ++i) text += group[i].text + (i + 1 < group.size() ? group[i].whitespace : U"");
  std::set<int> kinds;
  for (auto c : text)
    if (!G2PUtils::Has(Junk, c)) kinds.insert(unicode.Alpha(c) ? 0 : G2PUtils::IsAsciiDigit(c) ? 1 : 2);
  const bool prespace = G2PUtils::Has(text, U' ') || G2PUtils::Has(text, U'/') || kinds.size() > 1;
  for (size_t i = 0; i < group.size(); ++i) {
    auto& token = group[i];
    if (!token.phonemes) {
      if (i + 1 == group.size() && token.text.size() == 1 && G2PUtils::Has(NonQuotePunctuation, token.text[0])) {
        token.phonemes = token.text;
      } else if (AllJunk(token.text)) {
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

// English G2P with Kokoro's settings: Misaki's default version, [word](/phonemes/) annotations, and unresolved words
// left empty. Phonemize follows Misaki's G2P.__call__ (misaki/en.py):
//   PreparePOSFeatures  G2P.preprocess, then spaCy's tokenizer and the tagger's input features
//   pos_tagger_         the host runs spaCy's tagger model
//   ApplyTags           the tags spaCy's tagger assigns
//   ToPhonemes          the rest of G2P.__call__, then Kokoro's tokens_to_ps:
//     Align             G2P.tokenize: attaches the annotations to the tagged tokens
//     (fold)            G2P.fold_left
//     Retokenize        G2P.retokenize
//     PronounceGroup    the Lexicon loop in G2P.__call__, run right to left
class G2PTransformerEnglish final : public G2PTransformer {
 public:
  G2PTransformerEnglish(const std::filesystem::path& resources, bool british, POSTagger pos_tagger);
  OrtxStatus Phonemize(std::string_view text, std::string& phonemes) const override;

 private:
  // The text's words with their annotations, and its spaCy tokens.
  struct Input {
    std::vector<Text> words;
    std::map<size_t, Annotation> annotations;  // by index in words
    std::vector<SpacyToken> tokens;
    size_t length = 0;  // code points in the preprocessed text
  };
  struct Group {
    std::vector<MisakiToken> tokens;
    bool compound = false;
  };

  OrtxStatus PreparePOSFeatures(std::string_view text, Input& input, std::vector<int64_t>& features) const;
  Text Preprocess(View text, Input& input) const;
  OrtxStatus ToPhonemes(const Input& input, std::string& phonemes) const;
  void Align(const Input& input, std::vector<MisakiToken>& tokens) const;
  std::vector<Group> Retokenize(const std::vector<MisakiToken>& tokens) const;
  bool PronounceGroup(Group& group, Context& context, size_t& work) const;

  Unicode unicode_;
  POSTokenizer tokenizer_;
  Pronouncer pronouncer_;
  Regex subtokens_;
  POSTagger pos_tagger_;
};

G2PTransformerEnglish::G2PTransformerEnglish(const std::filesystem::path& resources, bool british, POSTagger pos_tagger)
    : unicode_(G2PUtils::LoadJson(CheckedDirectory(resources) / "unicode.json")),
      tokenizer_(resources, unicode_),
      pronouncer_(resources, unicode_, british),
      subtokens_(G2PUtils::ToUtf8(U"^['\u2018\u2019]+|\\p{Lu}(?=\\p{Lu}\\p{Ll})|(?:^-)?(?:\\d?[,.]?\\d)+|[-_]+|"
                                  U"['\u2018\u2019]{2,}|\\p{L}*?(?:['\u2018\u2019]\\p{L})*?\\p{Ll}(?=\\p{Lu})|"
                                  U"\\p{L}+(?:['\u2018\u2019]\\p{L})*|[^-_\\p{L}'\u2018\u2019\\d]|['\u2018\u2019]+$")),
      pos_tagger_(std::move(pos_tagger)) {}

OrtxStatus G2PTransformerEnglish::Phonemize(std::string_view text, std::string& phonemes) const {
  Input input;
  std::vector<int64_t> features;
  auto status = PreparePOSFeatures(text, input, features);
  if (!status.IsOk()) return status;
  ortc::Tensor<float> scores(&CppAllocator::Instance());
  if (!input.tokens.empty()) {
    const ortc::Tensor<int64_t> feature_tensor({static_cast<int64_t>(input.tokens.size()), 6, 4}, features.data());
    status = pos_tagger_(feature_tensor, scores);
    if (!status.IsOk()) return status;
  }
  status = tokenizer_.ApplyTags(input.tokens, scores);
  if (!status.IsOk()) return status;
  return ToPhonemes(input, phonemes);
}

OrtxStatus G2PTransformerEnglish::PreparePOSFeatures(std::string_view text, Input& input,
                                                     std::vector<int64_t>& features) const {
  const auto preprocessed = Preprocess(G2PUtils::FromUtf8(text), input);
  if (preprocessed.size() > 1000000)
    return {kOrtxErrorOutOfRange, "English G2P: text exceeds spaCy's 1,000,000-character limit"};
  input.length = preprocessed.size();
  input.tokens = tokenizer_.ToTokens(preprocessed);
  features = tokenizer_.ToPOSFeatures(input.tokens);
  return {};
}

// Replaces each [word](annotation) link with its word and records the annotation for that word.
Text G2PTransformerEnglish::Preprocess(View text, Input& input) const {
  const auto bytes = G2PUtils::ToUtf8(unicode_.Trim(text, false));
  Text result;
  size_t consumed = 0;
  for (const auto& link : FindLinks(bytes)) {
    const auto plain = G2PUtils::FromUtf8(std::string_view(bytes).substr(consumed, link.begin - consumed));
    result += plain;
    const auto preceding = unicode_.Words(plain);
    input.words.insert(input.words.end(), preceding.begin(), preceding.end());
    const auto label = G2PUtils::FromUtf8(link.label);
    auto annotation = G2PUtils::FromUtf8(link.annotation);
    const auto unsigned_annotation =
        View(annotation).substr(!annotation.empty() && G2PUtils::Has(U"+-", annotation[0]) ? 1 : 0);
    if (G2PUtils::AsciiDigits(unsigned_annotation) || unsigned_annotation == U"0.5") {
      input.annotations[input.words.size()] = AnnotationStress(annotation);
    } else if (annotation.size() > 1 && ((annotation.front() == U'/' && annotation.back() == U'/') ||
                                         (annotation.front() == U'#' && annotation.back() == U'#'))) {
      while (annotation.size() > 1 && annotation.back() == annotation.front()) annotation.pop_back();
      input.annotations[input.words.size()] = annotation;
    }
    result += label;
    input.words.push_back(label);
    consumed = link.end;
  }
  const auto remaining = G2PUtils::FromUtf8(std::string_view(bytes).substr(consumed));
  result += remaining;
  const auto tail = unicode_.Words(remaining);
  input.words.insert(input.words.end(), tail.begin(), tail.end());
  return result;
}

OrtxStatus G2PTransformerEnglish::ToPhonemes(const Input& input, std::string& phonemes) const {
  std::vector<MisakiToken> tokens;
  for (const auto& tagged : input.tokens) {
    MisakiToken token;
    token.text = tagged.text;
    token.tag = tagged.tag;
    token.whitespace = tagged.whitespace;
    tokens.push_back(std::move(token));
  }
  if (!input.annotations.empty()) Align(input, tokens);
  // Misaki's fold_left: a token that is not a head joins the one before it.
  std::vector<MisakiToken> folded;
  size_t folded_weight = 0;
  for (auto& token : tokens) {
    if (!folded.empty() && !token.is_head) {
      FoldInto(folded.back(), folded_weight, std::move(token), unicode_);
    } else {
      folded_weight = TagWeight(token.text, unicode_);
      folded.push_back(std::move(token));
    }
  }
  auto groups = Retokenize(folded);
  Context context;
  auto work = (std::max)(kMinCompoundWork, kCompoundWorkPerCharacter * input.length);
  for (auto group = groups.rbegin(); group != groups.rend(); ++group) {
    if (!PronounceGroup(*group, context, work))
      return {kOrtxErrorOutOfRange, "English G2P: unspaced runs of text need too much work to pronounce"};
  }
  // Kokoro's tokens_to_ps: unset phonemes are empty, whitespace becomes one space, and the result is stripped.
  Text result;
  for (const auto& group : groups) {
    const auto token = group.compound ? Merge(group.tokens, 0, group.tokens.size(), unicode_, true) : group.tokens[0];
    // Misaki's default (non-2.0) version writes the flap and glottal stop as T and t.
    if (token.phonemes)
      result += G2PUtils::Replace(G2PUtils::Replace(*token.phonemes, U"\u027e", U"T"), U"\u0294", U"t");
    if (!token.whitespace.empty()) result += U' ';
  }
  phonemes = G2PUtils::ToUtf8(unicode_.Trim(result));
  return {};
}

void G2PTransformerEnglish::Align(const Input& input, std::vector<MisakiToken>& tokens) const {
  const auto& words = input.words;
  Text original, spacy;
  std::vector<size_t> original_owner, spacy_owner;
  for (size_t i = 0; i < words.size(); ++i) {
    original += words[i];
    original_owner.insert(original_owner.end(), unicode_.Lower(words[i]).size(), i);
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    spacy += tokens[i].text;
    spacy_owner.insert(spacy_owner.end(), unicode_.Lower(tokens[i].text).size(), i);
  }
  original = unicode_.Lower(original);
  spacy = unicode_.Lower(spacy);
  const auto without_spaces = [&](View text) {
    Text value;
    for (auto c : text)
      if (!unicode_.Space(c)) value += c;
    return value;
  };
  if (original.size() != original_owner.size() || spacy.size() != spacy_owner.size() ||
      without_spaces(original) != without_spaces(spacy)) {
    throw std::invalid_argument("English G2P: annotation alignment failed");
  }
  // spaCy's Alignment.from_strings, recording the tokens aligned with each word. Token indices only grow, so each
  // word's list stays sorted and unique.
  std::vector<std::vector<size_t>> word_tokens(words.size());
  const auto align = [&](size_t x, size_t y) {
    if (word_tokens[x].empty() || word_tokens[x].back() != y) word_tokens[x].push_back(y);
  };
  size_t a = 0, b = 0;
  while (a < original.size() && b < spacy.size()) {
    const auto x = original_owner[a], y = spacy_owner[b];
    if ((!a || original_owner[a - 1] < x) && (!b || spacy_owner[b - 1] < y) && words[x] == tokens[y].text) {
      align(x, y);
      a += words[x].size();
      b += tokens[y].text.size();
    } else if (original[a] == spacy[b]) {
      align(x, y);
      ++a;
      ++b;
    } else if (unicode_.Space(original[a]))
      ++a;
    else if (unicode_.Space(spacy[b]))
      ++b;
    else
      throw std::invalid_argument("English G2P: annotation characters do not align");
  }
  // An annotation applies to the tokens aligned with its word that no earlier annotation took; the first becomes the
  // head. A token spanning two annotated words keeps the first annotation, as in Misaki.
  std::vector<bool> annotated(tokens.size());
  for (const auto& [key, annotation] : input.annotations) {
    if (key >= word_tokens.size()) continue;
    bool head = true;
    for (const auto i : word_tokens[key]) {
      if (annotated[i]) continue;
      annotated[i] = true;
      auto& token = tokens[i];
      if (const auto* stress = std::get_if<double>(&annotation))
        token.stress = *stress;
      else {
        const auto& value = std::get<Text>(annotation);
        if (value.front() == U'/') {
          token.is_head = head;
          const auto start = value.find_first_not_of(U'/');
          token.phonemes = head && start != Text::npos ? value.substr(start) : U"";
        } else {
          const auto start = value.find_first_not_of(U'#');
          token.num_flags = start == Text::npos ? U"" : value.substr(start);
        }
      }
      head = false;
    }
  }
}

std::vector<G2PTransformerEnglish::Group> G2PTransformerEnglish::Retokenize(
    const std::vector<MisakiToken>& tokens) const {
  static const std::set<Text> punctuation_tags{U".",  U",", U"-LRB-", U"-RRB-", U"``", U"\"\"",
                                               U"''", U":", U"$",     U"#",     U"NFP"};
  static const std::map<Text, Text> punctuation_phones{
      {U"-LRB-", U"("}, {U"-RRB-", U")"}, {U"``", U"\u201c"}, {U"\"\"", U"\u201d"}, {U"''", U"\u201d"}};
  std::optional<Text> currency;
  std::vector<Group> groups;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto& source = tokens[i];
    std::vector<MisakiToken> parts;
    if (!source.alias && !source.phonemes) {
      const auto bytes = G2PUtils::ToUtf8(source.text);
      for (const auto& match : subtokens_.All(Utf8Text(bytes))) {
        MisakiToken token;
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
                   const auto lower = unicode_.Lower(Text(1, c));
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
      } else if (j && j + 1 < parts.size() && token.text == U"2" && unicode_.Alpha(parts[j - 1].text.back()) &&
                 unicode_.Alpha(parts[j + 1].text.front()))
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

// Returns false, leaving the group partly pronounced, once its lexicon lookups would exceed work: the code points the
// request may still pass the lexicon.
bool G2PTransformerEnglish::PronounceGroup(Group& group, Context& context, size_t& work) const {
  auto& tokens = group.tokens;
  if (!group.compound) {
    auto& token = tokens.front();
    if (!token.phonemes) token.phonemes = pronouncer_(token, context);
    context = Advance(context, token.phonemes, token);
    return true;
  }
  // Code points and already-resolved tokens before each index. Only tokens at or past right get resolved below, so
  // the counts stay valid for every span checked.
  std::vector<size_t> length(tokens.size() + 1), resolved(tokens.size() + 1);
  for (size_t i = 0; i < tokens.size(); ++i) {
    length[i + 1] = length[i] + tokens[i].text.size();
    resolved[i + 1] = resolved[i] + (tokens[i].alias || tokens[i].phonemes ? 1 : 0);
  }
  size_t left = 0, right = tokens.size();
  while (left < right) {
    std::optional<MisakiToken> merged;
    std::optional<Text> phonemes;
    if (resolved[right] == resolved[left]) {
      const auto cost = length[right] - length[left] + 1;
      if (cost > work) return false;
      work -= cost;
      merged = Merge(tokens, left, right, unicode_);
      phonemes = pronouncer_(*merged, context);
    }
    if (phonemes) {
      tokens[left].phonemes = phonemes;
      for (size_t i = left + 1; i < right; ++i) tokens[i].phonemes = U"";
      context = Advance(context, phonemes, *merged);
      right = left;
      left = 0;
    } else if (left + 1 < right)
      ++left;
    else {
      auto& token = tokens[--right];
      if (!token.phonemes && AllJunk(token.text)) token.phonemes = U"";
      left = 0;
    }
  }
  Resolve(tokens, unicode_);
  return true;
}

}  // namespace
}  // namespace ort_extensions::g2p::english

namespace ort_extensions {

std::unique_ptr<G2PTransformer> CreateEnglishG2P(const std::filesystem::path& resources, bool british,
                                                 POSTagger pos_tagger) {
  return std::make_unique<g2p::english::G2PTransformerEnglish>(resources, british, std::move(pos_tagger));
}

}  // namespace ort_extensions
