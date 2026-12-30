// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Pronunciation behavior follows Misaki, licensed under Apache-2.0.

#pragma once

#include <cstdint>
#include <variant>

#include "g2p_utils.h"

namespace ort_extensions::g2p::english {

inline constexpr View Vowels = U"AIOQWYaiu\u00e6\u0251\u0252\u0254\u0259\u025b\u025c\u026a\u028a\u028c\u1d7b";
inline constexpr View Consonants = U"bdfhjklmnpstvwz\u00f0\u014b\u0261\u0279\u027e\u0283\u0292\u02a4\u02a7\u03b8";
inline constexpr View Punctuation = U";:,.!?\u2014\u2026\"\u201c\u201d";
inline constexpr View NonQuotePunctuation = U";:,.!?\u2014\u2026";
inline constexpr View Junk = U"',-._\u2018\u2019/";

// The letters of a #flags# number annotation that change how Misaki reads the number: & keeps "and", a reads a
// leading "one" as "a", and n joins "and" to the previous word. Other letters have no effect.
enum NumberFlag : uint8_t { NumberFlag_And = 1, NumberFlag_A = 2, NumberFlag_N = 4 };
uint8_t NumberFlags(View letters);

// Misaki's MToken, with its `_` attributes as fields. Timestamps and the rating are not used.
struct MisakiToken {
  Text text, tag, whitespace;
  std::optional<Text> phonemes;
  bool is_head = true;
  std::optional<Text> alias;
  std::optional<double> stress;
  std::optional<Text> currency;
  uint8_t num_flags = 0;  // NumberFlag bits
  bool prespace = false;
};

struct Context {
  std::optional<bool> following_vowel;
  bool following_to = false;
};

// The code points a request may still pass the lexicon. Once a charge exceeds what remains, it fails and the budget
// stays exhausted.
class WorkBudget {
 public:
  explicit WorkBudget(size_t limit) : remaining_(limit) {}
  bool Charge(size_t cost) {
    if (!exhausted_ && cost <= remaining_) {
      remaining_ -= cost;
      return true;
    }
    exhausted_ = true;
    return false;
  }
  bool Exhausted() const { return exhausted_; }

 private:
  size_t remaining_;
  bool exhausted_ = false;
};

// The word "to" as Misaki recognizes it: "to" or "To", or "TO" tagged TO or IN.
bool IsTo(View word, View tag);
std::optional<Text> Stress(std::optional<Text> phonemes, std::optional<double> stress);

class Pronouncer {
 public:
  Pronouncer(const std::filesystem::path& directory, const Unicode& unicode, bool british);
  // Charges budget for the normalized word before looking it up, and returns nothing once the budget is exhausted.
  std::optional<Text> operator()(const MisakiToken& token, const Context& context, WorkBudget& budget) const;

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
