// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Pronunciation behavior follows Misaki, licensed under Apache-2.0.

#pragma once

#include <variant>

#include "g2p_utils.h"

namespace ort_extensions::g2p::english {

inline constexpr View Vowels = U"AIOQWYaiu\u00e6\u0251\u0252\u0254\u0259\u025b\u025c\u026a\u028a\u028c\u1d7b";
inline constexpr View Consonants = U"bdfhjklmnpstvwz\u00f0\u014b\u0261\u0279\u027e\u0283\u0292\u02a4\u02a7\u03b8";
inline constexpr View Punctuation = U";:,.!?\u2014\u2026\"\u201c\u201d";
inline constexpr View NonQuotePunctuation = U";:,.!?\u2014\u2026";
inline constexpr View Junk = U"',-._\u2018\u2019/";

// Misaki's MToken, with its `_` attributes as fields. Timestamps and the rating are not used.
struct MisakiToken {
  Text text, tag, whitespace;
  std::optional<Text> phonemes;
  bool is_head = true;
  std::optional<Text> alias;
  std::optional<double> stress;
  std::optional<Text> currency;
  Text num_flags;
  bool prespace = false;
};

struct Context {
  std::optional<bool> following_vowel;
  bool following_to = false;
};

// The word "to" as Misaki recognizes it: "to" or "To", or "TO" tagged TO or IN.
bool IsTo(View word, View tag);
std::optional<Text> Stress(std::optional<Text> phonemes, std::optional<double> stress);

class Pronouncer {
 public:
  Pronouncer(const std::filesystem::path& directory, const Unicode& unicode, bool british);
  std::optional<Text> operator()(const MisakiToken& token, const Context& context) const;

 private:
  // Endings Stem strips from words missing from the dictionaries, and Inflect adds back as sounds: plural,
  // possessive, or third-person -s; past-tense -ed; and -ing. Misaki's _s, _ed, and _ing.
  enum Suffix { Suffix_S, Suffix_Ed, Suffix_Ing };
  struct NumberReader;
  using Variants = std::vector<std::pair<Text, std::optional<Text>>>;
  using Entry = std::variant<std::monostate, Text, Variants>;
  using Dictionary = std::unordered_map<Text, Entry>;
  Dictionary ReadDictionary(const std::filesystem::path& path) const;
  static const std::optional<Text>* FindVariant(const Variants& variants, View tag);
  const Text& RequiredGoldWord(const Text& word) const;
  bool Known(View word) const;
  std::optional<Text> Letters(View word) const;
  std::optional<Text> Lookup(Text word, Text tag, std::optional<double> stress, const Context* context) const;
  std::optional<Text> Special(View word, View tag, std::optional<double> stress, const Context& context) const;
  std::optional<Text> Word(Text word, View tag, std::optional<double> stress, const Context& context) const;
  std::optional<Text> Stem(View word, View tag, std::optional<double> stress, const Context* context,
                           Suffix suffix) const;
  std::optional<Text> Inflect(std::optional<Text> base, Suffix suffix) const;
  std::optional<Text> Number(Text word, const MisakiToken& token) const;
  Text Cardinal(View digits) const;
  Text Ordinal(View digits) const;
  Text Year(View digits) const;
  const Unicode& unicode_;
  bool british_;
  Dictionary gold_, silver_;
  std::vector<Text> small_, scales_;
};

}  // namespace ort_extensions::g2p::english
