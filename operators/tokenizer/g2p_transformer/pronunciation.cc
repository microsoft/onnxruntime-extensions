// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Pronunciation behavior adapted from Misaki (Apache-2.0); see ThirdPartyNotices.txt.

#include "pronunciation.h"

#include <array>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace ort_extensions::english_g2p {
namespace {

constexpr char32_t Primary = U'\u02c8', Secondary = U'\u02cc';
constexpr View UsTaus = U"AIOWYiu\u00e6\u0251\u0259\u025b\u026a\u0279\u028a\u028c";

// Python's repr() digits for a non-negative value, written without an exponent. Floating-point
// std::to_chars is unavailable before macOS 13.3/iOS 16.3, so find the shortest round-trip precision.
Text ShortestDecimal(double value) {
  std::string scientific;
  for (int precision = 0; precision <= std::numeric_limits<double>::max_digits10 - 1; ++precision) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::scientific << std::setprecision(precision) << value;
    scientific = output.str();
    std::istringstream input(scientific);
    input.imbue(std::locale::classic());
    double parsed = 0;
    if (input >> parsed && parsed == value) break;
  }
  const auto exponent_at = scientific.find('e');
  std::string digits = scientific.substr(0, exponent_at);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const auto point = std::stoi(scientific.substr(exponent_at + 1)) + 1;
  std::string fixed;
  if (point <= 0)
    fixed = "0." + std::string(static_cast<size_t>(-point), '0') + digits;
  else if (static_cast<size_t>(point) >= digits.size())
    fixed = digits + std::string(static_cast<size_t>(point) - digits.size(), '0');
  else
    fixed = digits.substr(0, static_cast<size_t>(point)) + "." + digits.substr(static_cast<size_t>(point));
  return G2PUtils::FromUtf8(fixed);
}

bool IsOrdinal(View suffix) { return suffix == U"st" || suffix == U"nd" || suffix == U"rd" || suffix == U"th"; }
Text Parent(View tag) {
  if (G2PUtils::StartsWith(tag, U"VB")) return U"VERB";
  if (G2PUtils::StartsWith(tag, U"NN")) return U"NOUN";
  if (G2PUtils::StartsWith(tag, U"ADV") || G2PUtils::StartsWith(tag, U"RB")) return U"ADV";
  if (G2PUtils::StartsWith(tag, U"ADJ") || G2PUtils::StartsWith(tag, U"JJ")) return U"ADJ";
  return Text(tag);
}
std::pair<Text, Text> Units(const std::optional<Text>& symbol) {
  if (symbol == Text(U"$")) return {U"dollar", U"cent"};
  if (symbol == Text(U"\u00a3")) return {U"pound", U"pence"};
  if (symbol == Text(U"\u20ac")) return {U"euro", U"cent"};
  return {};
}
Text Integer(View digits) {
  if (!G2PUtils::AsciiDigits(digits)) throw std::invalid_argument("English G2P: invalid integer");
  const auto nonzero = digits.find_first_not_of(U'0');
  return nonzero == View::npos ? U"0" : Text(digits.substr(nonzero));
}
int Small(View digits) {
  if (digits.size() > 4 || !G2PUtils::AsciiDigits(digits))
    throw std::invalid_argument("English G2P: invalid numeric group");
  int value = 0;
  for (auto c : digits) value = value * 10 + static_cast<int>(c - U'0');
  return value;
}
bool Numeric(View value, bool head) {
  if (value.find_first_of(U"0123456789") == View::npos) return false;
  for (View suffix : {U"ing", U"'d", U"ed", U"'s", U"st", U"nd", U"rd", U"th", U"s"}) {
    if (G2PUtils::EndsWith(value, suffix)) {
      value = value.substr(0, value.size() - suffix.size());
      break;
    }
  }
  for (size_t i = 0; i < value.size(); ++i) {
    if (!G2PUtils::Has(U"0123456789,.", value[i]) && !(head && !i && value[i] == U'-')) return false;
  }
  return true;
}
std::vector<Text> SpokenWords(View text) {
  std::vector<Text> words;
  size_t offset = 0, begin = 0;
  while (offset < text.size()) {
    if (text[offset] >= U'a' && text[offset] <= U'z') {
      ++offset;
      continue;
    }
    words.emplace_back(text.substr(begin, offset - begin));
    while (offset < text.size() && (text[offset] < U'a' || text[offset] > U'z')) ++offset;
    begin = offset;
  }
  words.emplace_back(text.substr(begin));
  return words;
}

}  // namespace

std::optional<Text> Stress(std::optional<Text> phonemes, std::optional<double> stress) {
  if (!phonemes || !stress) return phonemes;
  auto& value = *phonemes;
  const bool primary = G2PUtils::Has(value, Primary), secondary = G2PUtils::Has(value, Secondary);
  if (*stress < -1) return G2PUtils::Replace(G2PUtils::Replace(value, U"\u02c8", U""), U"\u02cc", U"");
  if (*stress == -1 || ((*stress == 0 || *stress == -0.5) && primary)) {
    return G2PUtils::Replace(G2PUtils::Replace(value, U"\u02cc", U""), U"\u02c8", U"\u02cc");
  }
  if (!primary && !secondary && (*stress == 0 || *stress == 0.5 || *stress == 1 || *stress > 1)) {
    const auto vowel = value.find_first_of(Vowels);
    if (vowel != Text::npos) value.insert(vowel, 1, *stress > 1 ? Primary : Secondary);
  } else if (*stress >= 1 && !primary && secondary) {
    value = G2PUtils::Replace(value, U"\u02cc", U"\u02c8");
  }
  return phonemes;
}

Pronouncer::Pronouncer(const std::filesystem::path& directory, const Unicode& unicode, bool british)
    : unicode_(unicode),
      british_(british),
      gold_(ReadDictionary(directory / (british ? "gb.gold.json" : "us.gold.json"))),
      silver_(ReadDictionary(directory / (british ? "gb.silver.json" : "us.silver.json"))) {
  const auto numbers = G2PUtils::LoadJson(directory / "numbers.json");
  for (const auto& value : numbers.at("small")) small_.push_back(G2PUtils::FromUtf8(value.get<std::string>()));
  for (const auto& value : numbers.at("scales")) scales_.push_back(G2PUtils::FromUtf8(value.get<std::string>()));
  if (small_.size() != 1000 || scales_.size() != 102)
    throw std::invalid_argument("English G2P: incompatible number tables");
}

Pronouncer::Dictionary Pronouncer::ReadDictionary(const std::filesystem::path& path) const {
  const auto data = G2PUtils::LoadJson(path);
  if (!data.is_object()) throw std::invalid_argument("English G2P: invalid pronunciation dictionary");
  std::vector<std::pair<Text, Entry>> entries;
  entries.reserve(data.size());
  for (const auto& item : data.items()) {
    Entry entry;
    const auto& value = item.value();
    if (value.is_object()) {
      Variants variants;
      variants.reserve(value.size());
      for (const auto& variant : value.items()) {
        std::optional<Text> phonemes;
        if (!variant.value().is_null()) phonemes = G2PUtils::FromUtf8(variant.value().get<std::string>());
        variants.emplace_back(G2PUtils::FromUtf8(variant.key()), std::move(phonemes));
      }
      if (!FindVariant(variants, U"DEFAULT"))
        throw std::invalid_argument("English G2P: dictionary variant has no DEFAULT");
      entry = std::move(variants);
    } else if (!value.is_null()) {
      entry = G2PUtils::FromUtf8(value.get<std::string>());
    }
    entries.emplace_back(G2PUtils::FromUtf8(item.key()), std::move(entry));
  }
  Dictionary result;
  result.reserve(entries.size());
  for (const auto& [key, entry] : entries) {
    if (key.size() < 2) continue;
    const auto lower = unicode_.Lower(key), title = unicode_.Capitalize(key);
    if (key == lower && key != title)
      result[title] = entry;
    else if (key == unicode_.Capitalize(lower))
      result[lower] = entry;
  }
  for (auto& [key, entry] : entries) result.insert_or_assign(std::move(key), std::move(entry));
  return result;
}

const std::optional<Text>* Pronouncer::FindVariant(const Variants& variants, View tag) {
  const auto found =
      std::find_if(variants.begin(), variants.end(), [tag](const auto& variant) { return variant.first == tag; });
  return found == variants.end() ? nullptr : &found->second;
}

const Text& Pronouncer::RequiredGoldWord(const Text& word) const {
  const auto found = gold_.find(word);
  const auto* value = found == gold_.end() ? nullptr : std::get_if<Text>(&found->second);
  if (!value) throw std::runtime_error("English G2P: missing or invalid required pronunciation");
  return *value;
}

bool Pronouncer::Known(View word) const {
  const Text key(word);
  if (gold_.count(key) || silver_.count(key) || word == U"%" || word == U"&" || word == U"+" || word == U"@")
    return true;
  if (!unicode_.AllAlpha(word) || !std::all_of(word.begin(), word.end(), [](auto c) {
        return G2PUtils::Has(U"'-ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", c);
      }))
    return false;
  if (word.size() == 1) return true;
  if (word == unicode_.Upper(word) && gold_.count(unicode_.Lower(word))) return true;
  return word.substr(1) == unicode_.Upper(word.substr(1));
}

Pronunciation Pronouncer::Letters(View word) const {
  Text value;
  for (auto c : word) {
    if (!unicode_.Alpha(c)) continue;
    const auto found = gold_.find(unicode_.Upper(Text(1, c)));
    if (found == gold_.end() || std::holds_alternative<std::monostate>(found->second)) return {};
    const auto* phonemes = std::get_if<Text>(&found->second);
    if (!phonemes) throw std::runtime_error("English G2P: invalid letter dictionary entry");
    value += *phonemes;
  }
  value = *Stress(value, 0);
  const auto last = value.rfind(Secondary);
  if (last != Text::npos) value[last] = Primary;
  return {value, 3};
}

Pronunciation Pronouncer::Lookup(Text word, Text tag, std::optional<double> stress, const Context* context) const {
  bool proper = false;
  if (word == unicode_.Upper(word) && !gold_.count(word)) {
    word = unicode_.Lower(word);
    proper = tag == U"NNP";
  }
  const Entry* entry = nullptr;
  auto found = gold_.find(word);
  int rating = 4;
  if (found != gold_.end()) entry = &found->second;
  if ((!entry || std::holds_alternative<std::monostate>(*entry)) && !proper) {
    found = silver_.find(word);
    entry = found == silver_.end() ? nullptr : &found->second;
    rating = 3;
  }
  std::optional<Text> value;
  if (entry) {
    if (const auto* variants = std::get_if<Variants>(entry)) {
      auto* selected = context && !context->following_vowel ? FindVariant(*variants, U"None") : nullptr;
      if (!selected) selected = FindVariant(*variants, tag);
      if (!selected) selected = FindVariant(*variants, Parent(tag));
      if (!selected) selected = FindVariant(*variants, U"DEFAULT");
      if (!selected) throw std::logic_error("English G2P: dictionary variant has no DEFAULT");
      value = *selected;
    } else if (const auto* phonemes = std::get_if<Text>(entry)) {
      value = *phonemes;
    }
  }
  if (!value || (proper && !G2PUtils::Has(*value, Primary))) {
    const auto letters = Letters(word);
    if (letters.phonemes) return letters;
    return {Stress({}, stress), letters.rating};
  }
  return {Stress(value, stress), rating};
}

Pronunciation Pronouncer::Special(View word, View tag, std::optional<double> stress, const Context& context) const {
  if (tag == U"ADD" && (word == U"." || word == U"/")) {
    return Lookup(word == U"." ? U"dot" : U"slash", U"", -0.5, &context);
  }
  for (const auto& pair :
       std::array<std::pair<View, View>, 4>{{{U"%", U"percent"}, {U"&", U"and"}, {U"+", U"plus"}, {U"@", U"at"}}}) {
    if (word == pair.first) return Lookup(Text(pair.second), U"", {}, &context);
  }
  size_t begin = 0, end = word.size();
  while (begin < end && word[begin] == U'.') ++begin;
  while (end > begin && word[end - 1] == U'.') --end;
  if (G2PUtils::Has(word.substr(begin, end - begin), U'.') &&
      unicode_.AllAlpha(G2PUtils::Replace(Text(word), U".", U""))) {
    const auto parts = G2PUtils::Split(word, U'.');
    if (std::all_of(parts.begin(), parts.end(), [](const auto& part) { return part.size() < 3; })) return Letters(word);
  }
  if (word == U"a" || word == U"A") return {tag == U"DT" ? U"\u0250" : U"\u02c8A", 4};
  if (word == U"am" || word == U"Am" || word == U"AM") {
    if (G2PUtils::StartsWith(tag, U"NN")) return Letters(word);
    if (!context.following_vowel.has_value() || word != U"am" || (stress && *stress > 0)) {
      return {RequiredGoldWord(U"am"), 4};
    }
    return {U"\u0250m", 4};
  }
  if (word == U"an" || word == U"An" || word == U"AN") {
    if (word == U"AN" && G2PUtils::StartsWith(tag, U"NN")) return Letters(word);
    return {U"\u0250n", 4};
  }
  if (word == U"I" && tag == U"PRP") return {U"\u02ccI", 4};
  if ((word == U"by" || word == U"By" || word == U"BY") && Parent(tag) == U"ADV") return {U"b\u02c8I", 4};
  if (word == U"to" || word == U"To" || (word == U"TO" && (tag == U"TO" || tag == U"IN"))) {
    if (!context.following_vowel.has_value()) return {RequiredGoldWord(U"to"), 4};
    return {*context.following_vowel ? U"t\u028a" : U"t\u0259", 4};
  }
  if (word == U"in" || word == U"In" || (word == U"IN" && tag != U"NNP")) {
    return {(!context.following_vowel.has_value() || tag != U"IN" ? Text(U"\u02c8") : Text{}) + U"\u026an", 4};
  }
  if (word == U"the" || word == U"The" || (word == U"THE" && tag == U"DT")) {
    return {context.following_vowel.value_or(false) ? U"\u00f0i" : U"\u00f0\u0259", 4};
  }
  if (tag == U"IN" && (unicode_.Lower(word) == U"vs" || unicode_.Lower(word) == U"vs.")) {
    return Lookup(U"versus", U"", {}, &context);
  }
  if (word == U"used" || word == U"Used" || word == U"USED") {
    const auto key = (tag == U"VBD" || tag == U"JJ") && context.following_to ? U"VBD" : U"DEFAULT";
    const auto found = gold_.find(U"used");
    const auto* variants = found == gold_.end() ? nullptr : std::get_if<Variants>(&found->second);
    const auto* value = variants ? FindVariant(*variants, key) : nullptr;
    if (!value || !*value) throw std::runtime_error("English G2P: missing required 'used' pronunciation");
    return {*value, 4};
  }
  return {};
}

std::optional<Text> Pronouncer::Inflect(std::optional<Text> base, int suffix) const {
  if (!base || base->empty()) return {};
  const auto last = base->back();
  if (suffix == 0) {
    if (G2PUtils::Has(U"ptkf\u03b8", last)) return *base + U"s";
    if (G2PUtils::Has(U"sz\u0283\u0292\u02a7\u02a4", last)) return *base + (british_ ? U"\u026az" : U"\u1d7bz");
    return *base + U"z";
  }
  if (suffix == 1) {
    if (G2PUtils::Has(U"pkf\u03b8\u0283s\u02a7", last)) return *base + U"t";
    if (last == U'd') return *base + (british_ ? U"\u026ad" : U"\u1d7bd");
    if (last != U't') return *base + U"d";
    if (british_ || base->size() < 2) return *base + U"\u026ad";
    if (G2PUtils::Has(UsTaus, (*base)[base->size() - 2])) return base->substr(0, base->size() - 1) + U"\u027e\u1d7bd";
    return *base + U"\u1d7bd";
  }
  if (british_ && G2PUtils::Has(U"\u0259\u02d0", last)) return {};
  if (!british_ && base->size() > 1 && last == U't' && G2PUtils::Has(UsTaus, (*base)[base->size() - 2])) {
    return base->substr(0, base->size() - 1) + U"\u027e\u026a\u014b";
  }
  return *base + U"\u026a\u014b";
}

Pronunciation Pronouncer::Stem(View word, View tag, std::optional<double> stress, const Context* context,
                               int suffix) const {
  const auto n = word.size();
  Text root;
  if (suffix == 0) {
    if (n < 3 || !G2PUtils::EndsWith(word, U"s")) return {};
    if (!G2PUtils::EndsWith(word, U"ss") && Known(word.substr(0, n - 1)))
      root = word.substr(0, n - 1);
    else if ((G2PUtils::EndsWith(word, U"'s") ||
              (n > 4 && G2PUtils::EndsWith(word, U"es") && !G2PUtils::EndsWith(word, U"ies"))) &&
             Known(word.substr(0, n - 2)))
      root = word.substr(0, n - 2);
    else if (n > 4 && G2PUtils::EndsWith(word, U"ies") && Known(Text(word.substr(0, n - 3)) + U"y"))
      root = Text(word.substr(0, n - 3)) + U"y";
    else
      return {};
  } else if (suffix == 1) {
    if (n < 4 || !G2PUtils::EndsWith(word, U"d")) return {};
    if (!G2PUtils::EndsWith(word, U"dd") && Known(word.substr(0, n - 1)))
      root = word.substr(0, n - 1);
    else if (n > 4 && G2PUtils::EndsWith(word, U"ed") && !G2PUtils::EndsWith(word, U"eed") &&
             Known(word.substr(0, n - 2)))
      root = word.substr(0, n - 2);
    else
      return {};
  } else {
    if (n < 5 || !G2PUtils::EndsWith(word, U"ing")) return {};
    if (n > 5 && Known(word.substr(0, n - 3)))
      root = word.substr(0, n - 3);
    else if (Known(Text(word.substr(0, n - 3)) + U"e"))
      root = Text(word.substr(0, n - 3)) + U"e";
    else if (n > 5 &&
             ((word[n - 5] == word[n - 4] && G2PUtils::Has(U"bcdgklmnprstvxz", word[n - 4])) ||
              G2PUtils::EndsWith(word, U"cking")) &&
             Known(word.substr(0, n - 4)))
      root = word.substr(0, n - 4);
    else
      return {};
  }
  auto result = Lookup(root, Text(tag), stress, context);
  result.phonemes = Inflect(result.phonemes, suffix);
  return result;
}

Pronunciation Pronouncer::Word(Text word, View tag, std::optional<double> stress, const Context& context) const {
  auto result = Special(word, tag, stress, context);
  if (result.phonemes) return result;
  const auto lower = unicode_.Lower(word);
  if (word.size() > 1 && unicode_.AllAlpha(G2PUtils::Replace(word, U"'", U"")) && word != lower &&
      (tag != U"NNP" || word.size() > 7) && !gold_.count(word) && !silver_.count(word) &&
      (word == unicode_.Upper(word) || word.substr(1) == unicode_.Lower(word.substr(1)))) {
    bool known = gold_.count(lower) || silver_.count(lower);
    for (int suffix = 0; suffix < 3 && !known; ++suffix) {
      const auto root = Stem(lower, tag, stress, &context, suffix);
      known = root.phonemes && !root.phonemes->empty();
    }
    if (known) word = lower;
  }
  if (Known(word)) return Lookup(word, Text(tag), stress, &context);
  if (G2PUtils::EndsWith(word, U"s'") && Known(word.substr(0, word.size() - 2) + U"'s")) {
    return Lookup(word.substr(0, word.size() - 2) + U"'s", Text(tag), stress, &context);
  }
  if (G2PUtils::EndsWith(word, U"'") && Known(word.substr(0, word.size() - 1))) {
    return Lookup(word.substr(0, word.size() - 1), Text(tag), stress, &context);
  }
  for (int suffix = 0; suffix < 3; ++suffix) {
    result = Stem(word, tag, suffix == 2 && !stress ? std::optional<double>(0.5) : stress, &context, suffix);
    if (result.phonemes) return result;
  }
  return {};
}

Text Pronouncer::Cardinal(View digits) const {
  const auto number = Integer(digits);
  if (number == U"0") return small_[0];
  const size_t groups = (number.size() + 2) / 3;
  if (groups > scales_.size()) throw std::out_of_range("English G2P: number exceeds num2words' supported range");
  Text result;
  for (size_t group = groups; group > 0; --group) {
    const auto end = number.size() - 3 * (group - 1);
    const auto begin = end > 3 ? end - 3 : 0;
    const auto value = Small(View(number).substr(begin, end - begin));
    if (!value) continue;
    if (!result.empty()) result += group == 1 && value < 100 ? U" and " : U", ";
    result += small_.at(static_cast<size_t>(value));
    if (group > 1) result += U" " + scales_.at(group - 1);
  }
  return result;
}
Text Pronouncer::Ordinal(View digits) const {
  auto value = Cardinal(digits);
  const auto boundary = value.find_last_of(U" -");
  const auto start = boundary == Text::npos ? 0 : boundary + 1;
  auto last = value.substr(start);
  static const std::unordered_map<Text, Text> irregular{
      {U"one", U"first"},  {U"two", U"second"}, {U"three", U"third"},     {U"four", U"fourth"},
      {U"five", U"fifth"}, {U"six", U"sixth"},  {U"seven", U"seventh"},   {U"eight", U"eighth"},
      {U"nine", U"ninth"}, {U"ten", U"tenth"},  {U"eleven", U"eleventh"}, {U"twelve", U"twelfth"}};
  const auto found = irregular.find(last);
  if (found != irregular.end())
    last = found->second;
  else
    last = (G2PUtils::EndsWith(last, U"y") ? last.substr(0, last.size() - 1) + U"ie" : last) + U"th";
  return value.substr(0, start) + last;
}
Text Pronouncer::Year(View digits) const {
  const int year = Small(digits), high = year / 100, low = year % 100;
  if (!high || (high % 10 == 0 && low < 10) || high >= 100) return Cardinal(digits);
  return small_.at(high) + U" " + (!low ? Text(U"hundred") : low < 10 ? U"oh-" + small_.at(low) : small_.at(low));
}

Pronunciation Pronouncer::Number(Text word, const Token& token) const {
  Text suffix;
  while (!word.empty() && (G2PUtils::Has(U"abcdefghijklmnopqrstuvwxyz'", word.back()))) {
    suffix.insert(suffix.begin(), word.back());
    word.pop_back();
  }
  std::vector<Pronunciation> spoken;
  if (G2PUtils::StartsWith(word, U"-")) {
    spoken.push_back(Lookup(U"minus", U"", {}, nullptr));
    word.erase(0, 1);
  }
  const auto units = Units(token.currency);
  auto extend = [&](View number, bool first = true, bool words = false) {
    const auto parts = SpokenWords(words ? Text(number) : Cardinal(number));
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& part = parts[i];
      if (part != U"and" || G2PUtils::Has(token.num_flags, U'&')) {
        if (first && !i && parts.size() > 1 && part == U"one" && G2PUtils::Has(token.num_flags, U'a')) {
          spoken.push_back({U"\u0259", 4});
        } else
          spoken.push_back(Lookup(part, U"", part == U"point" ? std::optional<double>(-2) : std::nullopt, nullptr));
      } else if (G2PUtils::Has(token.num_flags, U'n') && !spoken.empty() && spoken.back().phonemes) {
        *spoken.back().phonemes += U"\u0259n";
      }
    }
  };
  if (G2PUtils::AsciiDigits(word) && IsOrdinal(suffix))
    extend(Ordinal(word), true, true);
  else if (spoken.empty() && word.size() == 4 && units.first.empty() && G2PUtils::AsciiDigits(word))
    extend(Year(word), true, true);
  else if (!token.is_head && !G2PUtils::Has(word, U'.')) {
    const auto digits = G2PUtils::Replace(word, U",", U"");
    if (digits.front() == U'0' || digits.size() > 3) {
      for (auto c : digits) extend(Text(1, c), false);
    } else if (digits.size() == 3 && !G2PUtils::EndsWith(digits, U"00")) {
      extend(View(digits).substr(0, 1));
      if (digits[1] == U'0') {
        spoken.push_back(Lookup(U"O", U"", -2, nullptr));
        extend(View(digits).substr(2), false);
      } else
        extend(View(digits).substr(1), false);
    } else
      extend(digits);
  } else if (std::count(word.begin(), word.end(), U'.') > 1 || !token.is_head) {
    bool first = true;
    for (const auto& part : G2PUtils::Split(G2PUtils::Replace(word, U",", U""), U'.')) {
      if (!part.empty()) {
        if (part[0] == U'0' || (part.size() != 2 && part.find_first_not_of(U'0', 1) != Text::npos)) {
          for (auto c : part) extend(Text(1, c), false);
        } else
          extend(part, first);
      }
      first = false;
    }
  } else if (!units.first.empty() && (!G2PUtils::Has(word, U'.') || G2PUtils::Split(word, U'.')[1].size() < 3)) {
    std::vector<std::pair<Text, Text>> quantities;
    const auto parts = G2PUtils::Split(G2PUtils::Replace(word, U",", U""), U'.');
    for (size_t i = 0; i < parts.size() && i < 2; ++i) {
      quantities.emplace_back(parts[i].empty() ? U"0" : Integer(parts[i]), i ? units.second : units.first);
    }
    if (quantities.size() == 2) {
      if (quantities[1].first == U"0")
        quantities.resize(1);
      else if (quantities[0].first == U"0")
        quantities.erase(quantities.begin());
    }
    for (size_t i = 0; i < quantities.size(); ++i) {
      if (i) spoken.push_back(Lookup(U"and", U"", {}, nullptr));
      const auto& [number, unit] = quantities[i];
      extend(number, !i);
      spoken.push_back(number != U"1" && unit != U"pence" ? Stem(unit + U"s", U"", {}, nullptr, 0)
                                                          : Lookup(unit, U"", {}, nullptr));
    }
  } else {
    word = G2PUtils::Replace(word, U",", U"");
    if (!G2PUtils::Has(word, U'.'))
      extend(IsOrdinal(suffix) ? Ordinal(word) : Cardinal(word), true, true);
    else if (word.front() == U'.') {
      std::vector<Text> parts{U"point"};
      for (auto c : View(word).substr(1)) parts.push_back(Cardinal(Text(1, c)));
      Text phrase;
      for (const auto& part : parts) {
        if (!phrase.empty()) phrase += U' ';
        phrase += part;
      }
      extend(phrase, true, true);
    } else {
      const auto parts = G2PUtils::Split(ShortestDecimal(G2PUtils::ParseNumber(word)), U'.');
      Text phrase = Cardinal(parts[0]);
      if (parts.size() > 1 && parts[1].find_first_not_of(U'0') != Text::npos) {
        phrase += U" point";
        for (auto c : parts[1]) phrase += U" " + Cardinal(Text(1, c));
      }
      extend(phrase, true, true);
    }
  }
  if (spoken.empty()) throw std::runtime_error("English G2P: number expansion produced no words");
  Text result;
  int rating = std::numeric_limits<int>::max();
  for (size_t i = 0; i < spoken.size(); ++i) {
    if (!spoken[i].phonemes || !spoken[i].rating)
      throw std::runtime_error("English G2P: unresolved number-word pronunciation");
    if (i) result += U' ';
    result += *spoken[i].phonemes;
    rating = std::min(rating, *spoken[i].rating);
  }
  if (suffix == U"s" || suffix == U"'s") return {Inflect(result, 0), rating};
  if (suffix == U"ed" || suffix == U"'d") return {Inflect(result, 1), rating};
  if (suffix == U"ing") return {Inflect(result, 2), rating};
  return {result, rating};
}

Pronunciation Pronouncer::operator()(const Token& token, const Context& context) const {
  const auto word = unicode_.Normalize(token.alias.value_or(token.text));
  const auto lower = unicode_.Lower(word);
  const std::optional<double> emphasis =
      word == lower ? std::nullopt : std::optional<double>(word == unicode_.Upper(word) ? 2 : 0.5);
  auto result = Word(word, token.tag, emphasis, context);
  if (result.phonemes) {
    const auto units = Units(token.currency);
    if (!units.first.empty()) {
      const auto unit = Stem(units.first + U"s", U"", {}, nullptr, 0);
      if (unit.phonemes) *result.phonemes += U" " + *unit.phonemes;
    }
  } else if (Numeric(word, token.is_head))
    result = Number(word, token);
  else
    return {};
  result.phonemes = Stress(result.phonemes, token.stress);
  return result;
}

}  // namespace ort_extensions::english_g2p
