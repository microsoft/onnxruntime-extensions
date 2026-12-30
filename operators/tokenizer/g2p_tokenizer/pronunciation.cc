// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Pronunciation behavior adapted from Misaki (Apache-2.0); see ThirdPartyNotices.txt.

#include "pronunciation.h"

#include <array>

namespace ort_extensions::g2p::english {
namespace {

constexpr char32_t Primary = U'\u02c8', Secondary = U'\u02cc';
constexpr View UsTaus = U"AIOWYiu\u00e6\u0251\u0259\u025b\u026a\u0279\u028a\u028c";

bool IsOrdinal(View suffix) { return suffix == U"st" || suffix == U"nd" || suffix == U"rd" || suffix == U"th"; }

// English number names, built from the rules in docs/g2p_english.md ("Reading numbers").
constexpr std::array<View, 20> kBelowTwenty{U"zero",    U"one",     U"two",       U"three",    U"four",
                                            U"five",    U"six",     U"seven",     U"eight",    U"nine",
                                            U"ten",     U"eleven",  U"twelve",    U"thirteen", U"fourteen",
                                            U"fifteen", U"sixteen", U"seventeen", U"eighteen", U"nineteen"};
constexpr std::array<View, 10> kTens{U"",      U"",      U"twenty",  U"thirty", U"forty",
                                     U"fifty", U"sixty", U"seventy", U"eighty", U"ninety"};

// 0-999: "forty-two", "three hundred", "three hundred and five".
Text BelowThousand(int n) {
  Text words;
  if (n >= 100) {
    words = Text(kBelowTwenty[n / 100]) + U" hundred";
    n %= 100;
    if (!n) return words;
    words += U" and ";
  }
  if (n < 20) return words + Text(kBelowTwenty[n]);
  words += kTens[n / 10];
  if (n % 10) words += U"-" + Text(kBelowTwenty[n % 10]);
  return words;
}
const std::vector<Text>& BelowThousandNames() {
  static const auto names = [] {
    std::vector<Text> result;
    for (int n = 0; n < 1000; ++n) result.push_back(BelowThousand(n));
    return result;
  }();
  return names;
}

// The names of 1000^k for k = 0-101: none, thousand, then "-illion" names from Latin number prefixes. Million
// (k = 2) through nonillion (k = 10) have their own prefixes; decillion through novemnonagintillion join a units prefix
// to a tens root; centillion is 10^303.
const std::vector<Text>& ScaleNames() {
  static const auto names = [] {
    constexpr std::array<View, 9> first{U"m", U"b", U"tr", U"quadr", U"quint", U"sext", U"sept", U"oct", U"non"};
    constexpr std::array<View, 10> units{U"",     U"un",  U"duo",  U"tre",  U"quattuor",
                                         U"quin", U"sex", U"sept", U"octo", U"novem"};
    constexpr std::array<View, 9> tens{U"dec",      U"vigint",     U"trigint",  U"quadragint", U"quinquagint",
                                       U"sexagint", U"septuagint", U"octogint", U"nonagint"};
    std::vector<Text> result{U"", U"thousand"};
    for (const auto prefix : first) result.push_back(Text(prefix) + U"illion");
    for (const auto ten : tens)
      for (const auto unit : units) result.push_back(Text(unit) + Text(ten) + U"illion");
    result.push_back(U"centillion");
    return result;
  }();
  return names;
}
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
// Misaki intends to accept all-zero cents too, but compares the characters with the integer 0.
bool CurrencyAmount(View word) {
  const auto point = word.find(U'.');
  if (point == View::npos) return true;
  const auto cents = word.substr(point + 1);
  return cents.size() < 3 || cents.find_first_not_of(U'0') == View::npos;
}
int Small(View digits) {
  if (digits.size() > 4 || !G2PUtils::AsciiDigits(digits))
    throw std::invalid_argument("English G2P: invalid numeric group");
  int value = 0;
  for (auto c : digits) value = value * 10 + static_cast<int>(c - U'0');
  return value;
}
bool Numeric(View value, bool head) {
  if (std::none_of(value.begin(), value.end(), G2PUtils::IsAsciiDigit)) return false;
  for (View suffix : {U"ing", U"'d", U"ed", U"'s", U"st", U"nd", U"rd", U"th", U"s"}) {
    if (G2PUtils::EndsWith(value, suffix)) {
      value = value.substr(0, value.size() - suffix.size());
      break;
    }
  }
  for (size_t i = 0; i < value.size(); ++i) {
    const auto c = value[i];
    if (!G2PUtils::IsAsciiDigit(c) && c != U',' && c != U'.' && !(head && !i && c == U'-')) return false;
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

bool IsTo(View word, View tag) {
  return word == U"to" || word == U"To" || (word == U"TO" && (tag == U"TO" || tag == U"IN"));
}

uint8_t NumberFlags(View letters) {
  uint8_t flags = 0;
  for (auto c : letters) {
    if (c == U'&')
      flags |= NumberFlag_And;
    else if (c == U'a')
      flags |= NumberFlag_A;
    else if (c == U'n')
      flags |= NumberFlag_N;
  }
  return flags;
}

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
      silver_(ReadDictionary(directory / (british ? "gb.silver.json" : "us.silver.json"))) {}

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

std::optional<Text> Pronouncer::Letters(View word) const {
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
  return value;
}

std::optional<Text> Pronouncer::Lookup(Text word, Text tag, std::optional<double> stress,
                                       const Context* context) const {
  bool proper = false;
  if (word == unicode_.Upper(word) && !gold_.count(word)) {
    word = unicode_.Lower(word);
    proper = tag == U"NNP";
  }
  const Entry* entry = nullptr;
  auto found = gold_.find(word);
  if (found != gold_.end()) entry = &found->second;
  if ((!entry || std::holds_alternative<std::monostate>(*entry)) && !proper) {
    found = silver_.find(word);
    entry = found == silver_.end() ? nullptr : &found->second;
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
  if (!value || (proper && !G2PUtils::Has(*value, Primary))) return Letters(word);
  return Stress(value, stress);
}

std::optional<Text> Pronouncer::Special(View word, View tag, std::optional<double> stress,
                                        const Context& context) const {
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
  if (word == U"a" || word == U"A") return Text(tag == U"DT" ? U"\u0250" : U"\u02c8A");
  if (word == U"am" || word == U"Am" || word == U"AM") {
    if (G2PUtils::StartsWith(tag, U"NN")) return Letters(word);
    if (!context.following_vowel.has_value() || word != U"am" || (stress && *stress > 0)) {
      return RequiredGoldWord(U"am");
    }
    return Text(U"\u0250m");
  }
  if (word == U"an" || word == U"An" || word == U"AN") {
    if (word == U"AN" && G2PUtils::StartsWith(tag, U"NN")) return Letters(word);
    return Text(U"\u0250n");
  }
  if (word == U"I" && tag == U"PRP") return Text(U"\u02ccI");
  if ((word == U"by" || word == U"By" || word == U"BY") && Parent(tag) == U"ADV") return Text(U"b\u02c8I");
  if (IsTo(word, tag)) {
    if (!context.following_vowel.has_value()) return RequiredGoldWord(U"to");
    return Text(*context.following_vowel ? U"t\u028a" : U"t\u0259");
  }
  if (word == U"in" || word == U"In" || (word == U"IN" && tag != U"NNP")) {
    return (!context.following_vowel.has_value() || tag != U"IN" ? Text(U"\u02c8") : Text{}) + U"\u026an";
  }
  if (word == U"the" || word == U"The" || (word == U"THE" && tag == U"DT")) {
    return Text(context.following_vowel.value_or(false) ? U"\u00f0i" : U"\u00f0\u0259");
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
    return *value;
  }
  return {};
}

std::optional<Text> Pronouncer::Inflect(std::optional<Text> base, Suffix suffix) const {
  if (!base || base->empty()) return {};
  const auto last = base->back();
  if (suffix == Suffix_S) {
    if (G2PUtils::Has(U"ptkf\u03b8", last)) return *base + U"s";
    if (G2PUtils::Has(U"sz\u0283\u0292\u02a7\u02a4", last)) return *base + (british_ ? U"\u026az" : U"\u1d7bz");
    return *base + U"z";
  }
  if (suffix == Suffix_Ed) {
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

std::optional<Text> Pronouncer::Stem(View word, View tag, std::optional<double> stress, const Context* context,
                                     Suffix suffix) const {
  const auto n = word.size();
  Text root;
  if (suffix == Suffix_S) {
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
  } else if (suffix == Suffix_Ed) {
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
  return Inflect(Lookup(root, Text(tag), stress, context), suffix);
}

std::optional<Text> Pronouncer::Word(Text word, View tag, std::optional<double> stress, const Context& context) const {
  auto result = Special(word, tag, stress, context);
  if (result) return result;
  const auto lower = unicode_.Lower(word);
  if (word.size() > 1 && unicode_.AllAlpha(G2PUtils::Replace(word, U"'", U"")) && word != lower &&
      (tag != U"NNP" || word.size() > 7) && !gold_.count(word) && !silver_.count(word) &&
      (word == unicode_.Upper(word) || word.substr(1) == unicode_.Lower(word.substr(1)))) {
    bool known = gold_.count(lower) || silver_.count(lower);
    for (const auto suffix : {Suffix_S, Suffix_Ed, Suffix_Ing}) {
      if (known) break;
      const auto root = Stem(lower, tag, stress, &context, suffix);
      known = root && !root->empty();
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
  for (const auto suffix : {Suffix_S, Suffix_Ed, Suffix_Ing}) {
    result = Stem(word, tag, suffix == Suffix_Ing && !stress ? std::optional<double>(0.5) : stress, &context, suffix);
    if (result) return result;
  }
  return {};
}

// Groups of three digits from the left, each followed by its scale name. Groups join with ", ", except that a final
// group below 100 joins with " and ".
Text Pronouncer::Cardinal(View digits) const {
  const auto& below_thousand = BelowThousandNames();
  const auto& scales = ScaleNames();
  const auto number = Integer(digits);
  if (number == U"0") return below_thousand[0];
  const size_t groups = (number.size() + 2) / 3;
  if (groups > scales.size()) {
    // Past centillion, the largest scale name; read digit by digit instead of failing the request.
    Text result;
    for (auto c : number) result += (result.empty() ? U"" : U" ") + below_thousand[static_cast<size_t>(c - U'0')];
    return result;
  }
  Text result;
  for (size_t group = groups; group > 0; --group) {
    const auto end = number.size() - 3 * (group - 1);
    const auto begin = end > 3 ? end - 3 : 0;
    const auto value = Small(View(number).substr(begin, end - begin));
    if (!value) continue;
    if (!result.empty()) result += group == 1 && value < 100 ? U" and " : U", ";
    result += below_thousand[static_cast<size_t>(value)];
    if (group > 1) result += U" " + scales[group - 1];
  }
  return result;
}
// The cardinal with its last word made ordinal: one, two, three, five, eight, nine, and twelve are irregular; a final
// y becomes "ieth"; other words add "th".
Text Pronouncer::Ordinal(View digits) const {
  static constexpr std::array<std::pair<View, View>, 7> irregular{{{U"one", U"first"},
                                                                   {U"two", U"second"},
                                                                   {U"three", U"third"},
                                                                   {U"five", U"fifth"},
                                                                   {U"eight", U"eighth"},
                                                                   {U"nine", U"ninth"},
                                                                   {U"twelve", U"twelfth"}}};
  const auto words = Cardinal(digits);
  const auto boundary = words.find_last_of(U" -");
  const auto start = boundary == Text::npos ? 0 : boundary + 1;
  const auto last = View(words).substr(start);
  for (const auto& [cardinal, ordinal] : irregular) {
    if (last == cardinal) return words.substr(0, start) + Text(ordinal);
  }
  if (G2PUtils::EndsWith(last, U"y")) return words.substr(0, words.size() - 1) + U"ieth";
  return words + U"th";
}
// A four-digit year. It is read as a cardinal when its century is 0, or when the century ends in 0 and the last two
// digits are below 10 (1000-1009, 2000-2009). Otherwise it is the century, then "hundred" (1900), "oh-" and a digit
// (1905), or the last two digits (1984).
Text Pronouncer::Year(View digits) const {
  const auto& below_thousand = BelowThousandNames();
  const int year = Small(digits), century = year / 100, rest = year % 100;
  if (!century || (century % 10 == 0 && rest < 10)) return Cardinal(digits);
  const auto words = below_thousand[static_cast<size_t>(century)] + U" ";
  if (!rest) return words + U"hundred";
  if (rest < 10) return words + U"oh-" + below_thousand[static_cast<size_t>(rest)];
  return words + below_thousand[static_cast<size_t>(rest)];
}

// Reads a number aloud like Misaki's Lexicon.get_number. Each Read method handles one written form and appends the
// phonemes of the spoken words.
struct Pronouncer::NumberReader {
  const Pronouncer& pronouncer;
  const MisakiToken& token;
  std::vector<std::optional<Text>> spoken;

  // Misaki's extend_num: the phonemes of number words such as "twenty-one", following the token's #flags#
  // annotation. & keeps "and", a reads a leading "one" as "a", and n joins "and" to the previous word.
  void Say(View words, bool first = true) {
    const auto parts = SpokenWords(words);
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& part = parts[i];
      if (part != U"and" || (token.num_flags & NumberFlag_And)) {
        if (first && !i && parts.size() > 1 && part == U"one" && (token.num_flags & NumberFlag_A)) {
          spoken.emplace_back(U"\u0259");
        } else {
          spoken.push_back(
              pronouncer.Lookup(part, U"", part == U"point" ? std::optional<double>(-2) : std::nullopt, nullptr));
        }
      } else if ((token.num_flags & NumberFlag_N) && !spoken.empty() && spoken.back()) {
        *spoken.back() += U"\u0259n";
      }
    }
  }
  void SayCardinal(View digits, bool first = true) { Say(pronouncer.Cardinal(digits), first); }
  void ReadDigits(View digits) {
    for (auto c : digits) SayCardinal(Text(1, c), false);
  }

  // A number that continues the token before it, such as 0199 in 555-0199.
  void ReadGroup(View digits) {
    if (digits.front() == U'0' || digits.size() > 3) {
      ReadDigits(digits);
    } else if (digits.size() == 3 && !G2PUtils::EndsWith(digits, U"00")) {
      SayCardinal(digits.substr(0, 1));
      if (digits[1] == U'0') {
        spoken.push_back(pronouncer.Lookup(U"O", U"", -2, nullptr));
        SayCardinal(digits.substr(2), false);
      } else {
        SayCardinal(digits.substr(1), false);
      }
    } else {
      SayCardinal(digits);
    }
  }

  // A number with several points, as in 1.2.3, or with one point when it continues the token before it: each part
  // is read on its own.
  void ReadDotted(View word) {
    bool first = true;
    for (const auto& part : G2PUtils::Split(G2PUtils::Replace(Text(word), U",", U""), U'.')) {
      if (!part.empty()) {
        if (part[0] == U'0' || (part.size() != 2 && part.find_first_not_of(U'0', 1) != Text::npos))
          ReadDigits(part);
        else
          SayCardinal(part, first);
      }
      first = false;
    }
  }

  // An amount after a currency symbol: $5.25 is "five dollars and twenty-five cents".
  void ReadCurrency(View word, const std::pair<Text, Text>& units) {
    std::vector<std::pair<Text, Text>> quantities;
    const auto parts = G2PUtils::Split(G2PUtils::Replace(Text(word), U",", U""), U'.');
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
      if (i) spoken.push_back(pronouncer.Lookup(U"and", U"", {}, nullptr));
      const auto& [number, unit] = quantities[i];
      SayCardinal(number, !i);
      spoken.push_back(number != U"1" && unit != U"pence" ? pronouncer.Stem(unit + U"s", U"", {}, nullptr, Suffix_S)
                                                          : pronouncer.Lookup(unit, U"", {}, nullptr));
    }
  }

  // A whole number (an ordinal when suffix is st, nd, rd, or th) or a decimal.
  void ReadDecimal(View number, View suffix) {
    if (!G2PUtils::Has(number, U'.')) {
      Say(IsOrdinal(suffix) ? pronouncer.Ordinal(number) : pronouncer.Cardinal(number));
    } else if (number.front() == U'.') {
      Text phrase = U"point";
      for (auto c : number.substr(1)) phrase += U" " + pronouncer.Cardinal(Text(1, c));
      Say(phrase);
    } else {
      // Read the written digits exactly. Misaki converts to float, which drops digits past double precision.
      const auto point = number.find(U'.');
      Text fraction(number.substr(point + 1));
      while (!fraction.empty() && fraction.back() == U'0') fraction.pop_back();
      Text phrase = pronouncer.Cardinal(number.substr(0, point));
      if (!fraction.empty()) {
        phrase += U" point";
        for (auto c : fraction) phrase += U" " + pronouncer.Cardinal(Text(1, c));
      }
      Say(phrase);
    }
  }
};

std::optional<Text> Pronouncer::Number(Text word, const MisakiToken& token) const {
  Text suffix;
  while (!word.empty() && (G2PUtils::Has(U"abcdefghijklmnopqrstuvwxyz'", word.back()))) {
    suffix.insert(suffix.begin(), word.back());
    word.pop_back();
  }
  NumberReader reader{*this, token, {}};
  if (G2PUtils::StartsWith(word, U"-")) {
    reader.spoken.push_back(Lookup(U"minus", U"", {}, nullptr));
    word.erase(0, 1);
  }
  const auto units = Units(token.currency);
  if (G2PUtils::AsciiDigits(word) && IsOrdinal(suffix))
    reader.Say(Ordinal(word));
  else if (reader.spoken.empty() && word.size() == 4 && units.first.empty() && G2PUtils::AsciiDigits(word))
    reader.Say(Year(word));
  else if (!token.is_head && !G2PUtils::Has(word, U'.'))
    reader.ReadGroup(G2PUtils::Replace(word, U",", U""));
  else if (std::count(word.begin(), word.end(), U'.') > 1 || !token.is_head)
    reader.ReadDotted(word);
  else if (!units.first.empty() && CurrencyAmount(word))
    reader.ReadCurrency(word, units);
  else
    reader.ReadDecimal(G2PUtils::Replace(word, U",", U""), suffix);
  if (reader.spoken.empty()) throw std::runtime_error("English G2P: number expansion produced no words");
  Text result;
  for (size_t i = 0; i < reader.spoken.size(); ++i) {
    if (!reader.spoken[i]) throw std::runtime_error("English G2P: unresolved number-word pronunciation");
    if (i) result += U' ';
    result += *reader.spoken[i];
  }
  if (suffix == U"s" || suffix == U"'s") return Inflect(result, Suffix_S);
  if (suffix == U"ed" || suffix == U"'d") return Inflect(result, Suffix_Ed);
  if (suffix == U"ing") return Inflect(result, Suffix_Ing);
  return result;
}

std::optional<Text> Pronouncer::operator()(const MisakiToken& token, const Context& context, WorkBudget& budget) const {
  const auto word = unicode_.Normalize(token.alias.value_or(token.text));
  // Normalization can lengthen text up to 18x, and the lookups below scale with the normalized length.
  if (!budget.Charge(word.size() + 1)) return {};
  const auto lower = unicode_.Lower(word);
  const std::optional<double> emphasis =
      word == lower ? std::nullopt : std::optional<double>(word == unicode_.Upper(word) ? 2 : 0.5);
  auto result = Word(word, token.tag, emphasis, context);
  if (result) {
    const auto units = Units(token.currency);
    if (!units.first.empty()) {
      const auto unit = Stem(units.first + U"s", U"", {}, nullptr, Suffix_S);
      if (unit) *result += U" " + *unit;
    }
  } else if (Numeric(word, token.is_head))
    result = Number(word, token);
  else
    return {};
  return Stress(result, token.stress);
}

}  // namespace ort_extensions::g2p::english
