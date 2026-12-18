// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"
#include "g2p_transformer_english.h"
#include "espeak_fallback.h"
#include "frontend.h"
#include "c_api_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>
#include <gsl/util>
#include <gtest/gtest.h>

namespace {
using namespace ort_extensions;
namespace detail = ort_extensions::english_g2p;
using Json = detail::Json;

// Linguistic resources ship with the model and are deployed here; they are not checked in.
std::filesystem::path Resources() { return std::filesystem::path("data") / "g2p_english"; }

Json Cases(const char* name) {
  return detail::G2PUtils::LoadJson(std::filesystem::path("data") / "g2p_english_cases" / name);
}

// Kokoro's 512-position context minus the two boundary IDs.
constexpr size_t kKokoroPhonemeIds = 510;

// The application supplies the trusted eSpeak NG library; eSpeak tests skip without it.
std::filesystem::path EspeakLibrary() {
#ifdef _WIN32
  wchar_t* path = nullptr;
  _wdupenv_s(&path, nullptr, L"ORTX_TEST_ESPEAK_LIBRARY_PATH");
  const std::unique_ptr<wchar_t, decltype(&std::free)> owned(path, &std::free);
  return path ? std::filesystem::path(path) : std::filesystem::path{};
#else
  const auto* path = std::getenv("ORTX_TEST_ESPEAK_LIBRARY_PATH");
  return path ? std::filesystem::u8path(path) : std::filesystem::path{};
#endif
}

// Kokoro phoneme strings recorded from Misaki e820629 with Kokoro's settings and no eSpeak fallback.
const Json& Sentences() {
  static const auto cases = Cases("sentences.json");
  return cases;
}

const Json& Sentence(std::string_view text) {
  const auto& cases = Sentences();
  const auto found =
      std::find_if(cases.begin(), cases.end(), [&](const Json& c) { return c.at("text").get<std::string>() == text; });
  if (found == cases.end()) throw std::invalid_argument("Missing reference sentence");
  return *found;
}

std::vector<float> ScoresForTags(const Json& tags) {
  // Compute consumes argmax labels, so fixed tags can be supplied as one-hot score rows.
  static const auto labels =
      detail::G2PUtils::LoadJson(Resources() / "tokenizer.json").at("labels").get<std::vector<std::string>>();
  std::vector<float> scores(tags.size() * labels.size(), 0.0f);
  for (size_t row = 0; row < tags.size(); ++row) {
    const auto label = std::find(labels.begin(), labels.end(), tags[row].get<std::string>());
    if (label == labels.end()) throw std::invalid_argument("Unknown reference POS tag");
    scores[row * labels.size() + static_cast<size_t>(label - labels.begin())] = 1.0f;
  }
  return scores;
}

// A Kokoro-style config whose vocabulary covers every symbol in the reference phonemes.
class Config {
 public:
  Config()
      : path_(std::filesystem::temp_directory_path() /
              ("ortx_g2p_config_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
               ".json")) {
    Json vocab = Json::object();
    for (const auto& sentence : Sentences()) {
      for (const auto* accent : {"us", "gb"}) {
        for (auto c : detail::G2PUtils::FromUtf8(sentence.at(accent).get<std::string>())) {
          const auto symbol = detail::G2PUtils::ToUtf8(std::u32string(1, c));
          if (!vocab.contains(symbol)) {
            const auto id = vocab.size() + 1;
            vocab[symbol] = id;
          }
        }
      }
    }
    if (!vocab.contains("!")) {
      const auto id = vocab.size() + 1;
      vocab["!"] = id;
    }
    vocab_ = vocab;
    std::ofstream file(path_, std::ios::binary);
    file << Json{{"n_token", vocab.size() + 1}, {"plbert", {{"max_position_embeddings", 512}}}, {"vocab", vocab}};
  }
  ~Config() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }
  const std::filesystem::path& Path() const { return path_; }
  std::vector<int64_t> Ids(const std::string& phonemes) const {
    std::vector<int64_t> ids{0};
    for (auto c : detail::G2PUtils::FromUtf8(phonemes))
      ids.push_back(vocab_.at(detail::G2PUtils::ToUtf8(std::u32string(1, c))).get<int64_t>());
    ids.push_back(0);
    return ids;
  }

 private:
  std::filesystem::path path_;
  Json vocab_;
};

std::vector<int64_t> TokenIds(const G2PTokenizer& tokenizer, std::string_view text, const Json& tags) {
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  auto status = tokenizer.PreparePOSFeatures(text, prepared, features);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  auto predictions = ScoresForTags(tags);
  ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
  ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
  status = tokenizer.Compute(prepared, scores, ids);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return {ids.Data(), ids.Data() + ids.NumberOfElement()};
}

TEST(EnglishG2P, TokenizerExceptionsMatchTheDeployedRules) {
  // spaCy applies a special case to its whole key, yielding exactly the rule's pieces and explicit norms.
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Resources() / "unicode.json"));
  detail::Frontend frontend(Resources(), unicode);
  const auto rules = detail::G2PUtils::LoadJson(Resources() / "tokenizer.json").at("rules");
  ASSERT_GT(rules.size(), 1000u);
  for (const auto& rule : rules.items()) {
    SCOPED_TRACE(rule.key());
    const auto tokens = frontend.PreparePOSFeatures(detail::G2PUtils::FromUtf8(rule.key()));
    ASSERT_EQ(tokens.size(), rule.value().size());
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& piece = rule.value()[i];
      EXPECT_EQ(detail::G2PUtils::ToUtf8(tokens[i].text), piece.at("text").get<std::string>());
      if (!piece.at("norm").is_null())
        EXPECT_EQ(detail::G2PUtils::ToUtf8(tokens[i].normalized), piece.at("norm").get<std::string>());
    }
  }
}

TEST(EnglishG2P, ReferenceSentencesMatchFeaturesAndKokoroPhonemes) {
  for (const bool british : {false, true}) {
    const G2PTransformerEnglish g2p(Resources(), british);
    for (const auto& sentence : Sentences()) {
      const auto text = sentence.at("text").get<std::string>();
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + text);
      ortc::Tensor<int64_t> features(&CppAllocator::Instance());
      const auto prepared = g2p.PreparePOSFeatures(text, kKokoroPhonemeIds, features);
      std::vector<int64_t> expected;
      for (const auto& row : sentence.at("features")) {
        for (const auto& value : row) expected.push_back(value.get<int64_t>());
      }
      const auto count = static_cast<int64_t>(sentence.at("tags").size());
      EXPECT_EQ(features.Shape(), (std::vector<int64_t>{count, 6, 4}));
      EXPECT_EQ(std::vector<int64_t>(features.Data(), features.Data() + features.NumberOfElement()), expected);
      auto predictions = ScoresForTags(sentence.at("tags"));
      ortc::Tensor<float> scores({count, 50}, predictions.data());
      EXPECT_EQ(g2p.Compute(*prepared, scores), sentence.at(british ? "gb" : "us").get<std::string>());
    }
  }
}

TEST(EnglishG2P, CorrectsMisakiBugs) {
  // Expected strings come from Misaki e820629 with these fixes applied; unmodified Misaki differs on each.
  const G2PTransformerEnglish g2p(Resources(), false);
  auto phonemes = [&](const std::string& text, const std::vector<std::string>& tags) {
    ortc::Tensor<int64_t> features(&CppAllocator::Instance());
    const auto prepared = g2p.PreparePOSFeatures(text, kKokoroPhonemeIds, features);
    auto predictions = ScoresForTags(Json(tags));
    ortc::Tensor<float> scores({static_cast<int64_t>(tags.size()), 50}, predictions.data());
    return g2p.Compute(*prepared, scores);
  };
  // Misaki shifts annotations one token left per preceding whitespace token.
  EXPECT_EQ(phonemes("Say  hello [world](/wˈɜɹlt/).", {"VB", "_SP", "UH", "NN", "."}), "sˈA həlˈO wˈɜɹlt.");
  // Stress must be an integer or ±0.5 without a trailing newline; huge integers saturate instead of failing.
  EXPECT_EQ(phonemes("[the](2\n) cat", {"DT", "NN"}), "ðə kˈæt");
  EXPECT_EQ(phonemes("[the](" + std::string(400, '9') + ") cat", {"DT", "NN"}), "ðˈə kˈæt");
  // Integers past num2words' range are read digit by digit, and decimals keep every written digit.
  std::string ones = "wˈʌn";
  for (int i = 1; i < 400; ++i) ones += " wˈʌn";
  EXPECT_EQ(phonemes(std::string(400, '1'), {"CD"}), ones);
  EXPECT_EQ(phonemes("3.14159265358979323846", {"CD"}),
            "θɹˈi pYnt wˈʌn fˈɔɹ wˈʌn fˈIv nˈIn tˈu sˈɪks fˈIv θɹˈi fˈIv ˈAt nˈIn sˈɛvən nˈIn θɹˈi tˈu θɹˈi ˈAt "
            "fˈɔɹ sˈɪks");
  // All-zero cents are still currency.
  EXPECT_EQ(phonemes("$5.000", {"$", "CD"}), "fˈIv dˈɑləɹz");
}

TEST(EnglishG2P, SplitsLongAffixRunsLikeSpacy) {
  // spaCy 3.8.5 tokens for affix runs longer than the suffix search window. The first took minutes when every
  // stripped suffix rescanned the whole span.
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Resources() / "unicode.json"));
  detail::Frontend frontend(Resources(), unicode);
  auto texts = [&](const std::string& text) {
    std::vector<std::string> result;
    for (const auto& token : frontend.PreparePOSFeatures(detail::G2PUtils::FromUtf8(text)))
      result.push_back(detail::G2PUtils::ToUtf8(token.text));
    return result;
  };
  using Tokens = std::vector<std::string>;
  auto run = [](Tokens head, const std::string& piece, size_t count) {
    head.insert(head.end(), count, piece);
    return head;
  };
  EXPECT_EQ(texts(std::string(20000, '!')), run({}, "!", 20000));
  EXPECT_EQ(texts("Wait" + std::string(100, '.') + "!"), (Tokens{"Wait", std::string(100, '.'), "!"}));
  EXPECT_EQ(texts(std::string(30, 'x') + "100km" + std::string(20, '!')),
            run({std::string(30, 'x') + "100", "km"}, "!", 20));
  EXPECT_EQ(texts("U.S." + std::string(20, '!')), run({"U.S."}, "!", 20));
  std::string han, ellipses;
  for (int i = 0; i < 20; ++i) {
    han += "中";
    ellipses += "…";
  }
  EXPECT_EQ(texts(han + ellipses), run({han}, "……", 10));
}

TEST(G2PTokenizer, MapsReferencePhonemesThroughTheVocabulary) {
  const Config config;
  G2PTokenizer tokenizer;
  const auto status = tokenizer.Init("en-US", Resources(), config.Path());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  for (const auto& sentence : Sentences()) {
    SCOPED_TRACE(sentence.at("text").get<std::string>());
    EXPECT_EQ(TokenIds(tokenizer, sentence.at("text").get<std::string>(), sentence.at("tags")),
              config.Ids(sentence.at("us").get<std::string>()));
  }
}

TEST(G2PTokenizer, InitValidatesInputsAndKeepsThePreviousInitialization) {
  const Config config;
  const auto& apple = Sentence("The apple and the banana.");
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("EN-gb", Resources(), config.Path()).IsOk());
  const auto british = TokenIds(tokenizer, apple.at("text").get<std::string>(), apple.at("tags"));
  EXPECT_EQ(british, config.Ids(apple.at("gb").get<std::string>()));
  for (const auto* locale : {"", "en", "ja-JP", "en_US"}) {
    EXPECT_EQ(tokenizer.Init(locale, Resources(), config.Path()).Code(), kOrtxErrorNotImplemented);
  }
  EXPECT_EQ(tokenizer.Init("en-US", Resources(), config.Path().string() + ".missing").Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(tokenizer.Init("en-US", Resources() / "missing", config.Path()).Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(TokenIds(tokenizer, apple.at("text").get<std::string>(), apple.at("tags")), british);
}

TEST(G2PTokenizer, PreparedInputsAreIndependentAndBoundToTheirInitialization) {
  const Config config;
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("en-US", Resources(), config.Path()).IsOk());
  const auto& apple = Sentence("The apple and the banana.");
  const auto& hello = Sentence("Hello, world!");
  G2PPreparedInput first, second;
  ortc::Tensor<int64_t> first_features(&CppAllocator::Instance()), second_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures(apple.at("text").get<std::string>(), first, first_features).IsOk());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures(hello.at("text").get<std::string>(), second, second_features).IsOk());
  auto first_predictions = ScoresForTags(apple.at("tags"));
  auto second_predictions = ScoresForTags(hello.at("tags"));
  ortc::Tensor<float> first_scores({first_features.Shape()[0], 50}, first_predictions.data());
  ortc::Tensor<float> second_scores({second_features.Shape()[0], 50}, second_predictions.data());
  auto complete = [](const G2PTokenizer& target, const G2PPreparedInput& input, const ortc::Tensor<float>& scores) {
    ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
    const auto status = target.Compute(input, scores, ids);
    if (!status.IsOk()) throw std::runtime_error(status.ToString());
    return std::vector<int64_t>(ids.Data(), ids.Data() + ids.NumberOfElement());
  };
  auto moved = std::move(first);
  ortc::Tensor<int64_t> unused(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.Compute(first, first_scores, unused).Code(), kOrtxErrorInvalidArgument);
  auto a = std::async(std::launch::async, [&] { return complete(tokenizer, moved, first_scores); });
  auto b = std::async(std::launch::async, [&] { return complete(tokenizer, second, second_scores); });
  EXPECT_EQ(a.get(), config.Ids(apple.at("us").get<std::string>()));
  EXPECT_EQ(b.get(), config.Ids(hello.at("us").get<std::string>()));

  G2PTokenizer other;
  ASSERT_TRUE(other.Init("en-US", Resources(), config.Path()).IsOk());
  EXPECT_EQ(other.Compute(moved, first_scores, unused).Code(), kOrtxErrorInvalidArgument);
  G2PTokenizer relocated = std::move(tokenizer);
  EXPECT_EQ(complete(relocated, moved, first_scores), config.Ids(apple.at("us").get<std::string>()));
  ASSERT_TRUE(relocated.Init("en-US", Resources(), config.Path()).IsOk());
  EXPECT_EQ(relocated.Compute(moved, first_scores, unused).Code(), kOrtxErrorInvalidArgument);
  EXPECT_FALSE(unused);
}

TEST(G2PTokenizer, RejectsInvalidTextScoresAndOutputs) {
  const Config config;
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("en-US", Resources(), config.Path()).IsOk());
  const auto& apple = Sentence("The apple and the banana.");
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures(apple.at("text").get<std::string>(), prepared, features).IsOk());
  const auto count = features.Shape()[0];
  auto predictions = ScoresForTags(apple.at("tags"));
  auto reject = [&](const ortc::Tensor<float>& scores) {
    ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
    const auto status = tokenizer.Compute(prepared, scores, ids);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(ids);
  };
  ortc::Tensor<float> missing(&CppAllocator::Instance());
  reject(missing);
  for (const auto& shape :
       {std::vector<int64_t>{count, 49}, std::vector<int64_t>{count + 1, 50}, std::vector<int64_t>{1, count, 50}}) {
    ortc::Tensor<float> scores(shape, predictions.data());
    reject(scores);
  }
  ortc::Tensor<float> no_data({count, 50}, nullptr);
  reject(no_data);
  for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    auto copy = predictions;
    copy[0] = invalid;
    ortc::Tensor<float> scores({count, 50}, copy.data());
    reject(scores);
  }

  ortc::Tensor<float> valid({count, 50}, predictions.data());
  ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.Compute(prepared, valid, ids).IsOk());
  const auto first = std::vector<int64_t>(ids.Data(), ids.Data() + ids.NumberOfElement());
  EXPECT_EQ(tokenizer.Compute(prepared, valid, ids).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(std::vector<int64_t>(ids.Data(), ids.Data() + ids.NumberOfElement()), first);
  ortc::Tensor<int64_t> allocated(&CppAllocator::Instance());
  allocated.Allocate({1});
  EXPECT_EQ(tokenizer.PreparePOSFeatures("text", prepared, allocated).Code(), kOrtxErrorInvalidArgument);

  ortc::Tensor<int64_t> invalid_features(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.PreparePOSFeatures(std::string("\xc0\xaf", 2), prepared, invalid_features).Code(),
            kOrtxErrorInvalidArgument);
  EXPECT_FALSE(invalid_features);
  reject(valid);

  G2PPreparedInput empty;
  ortc::Tensor<int64_t> empty_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("", empty, empty_features).IsOk());
  EXPECT_EQ(empty_features.Shape(), (std::vector<int64_t>{0, 6, 4}));
  ortc::Tensor<int64_t> empty_ids(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.Compute(empty, missing, empty_ids).IsOk());
  EXPECT_EQ(std::vector<int64_t>(empty_ids.Data(), empty_ids.Data() + empty_ids.NumberOfElement()),
            (std::vector<int64_t>{0, 0}));

  // Text with more tokens than the context holds is rejected before the POS model would run. Whitespace tokens
  // produce no phonemes, so they do not count.
  G2PPreparedInput too_long;
  ortc::Tensor<int64_t> unused(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.PreparePOSFeatures(std::string(511, '!'), too_long, unused).Code(), kOrtxErrorOutOfRange);
  EXPECT_FALSE(unused);
  std::string paragraphs;
  for (int i = 0; i < 510; ++i) paragraphs += "!\n\n";
  ortc::Tensor<int64_t> paragraph_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures(paragraphs, too_long, paragraph_features).IsOk());
  EXPECT_GT(paragraph_features.Shape()[0], 510);

  // Tokens that fit can still map to more IDs than the context holds; Compute rejects those.
  std::string spaced;
  for (int i = 0; i < 300; ++i) spaced += "! ";
  G2PPreparedInput many_ids;
  ortc::Tensor<int64_t> spaced_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures(spaced, many_ids, spaced_features).IsOk());
  auto long_predictions = ScoresForTags(Json(std::vector<std::string>(spaced_features.Shape()[0], ".")));
  ortc::Tensor<float> long_scores({spaced_features.Shape()[0], 50}, long_predictions.data());
  ortc::Tensor<int64_t> long_ids(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.Compute(many_ids, long_scores, long_ids).Code(), kOrtxErrorOutOfRange);
  EXPECT_FALSE(long_ids);
}

TEST(EnglishG2P, EspeakFallbackMatchesReferenceAndIsolatesAccents) {
  const auto library = EspeakLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak NG library.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  const detail::Unicode unicode(detail::G2PUtils::LoadJson(Resources() / "unicode.json"));
  const detail::EspeakFallback american(Resources(), library, false, unicode);
  const detail::EspeakFallback british(Resources(), library, true, unicode);
  for (const auto& word : Cases("espeak_words.json")) {
    SCOPED_TRACE(word.dump());
    const auto& fallback = word.at("british").get<bool>() ? british : american;
    EXPECT_EQ(
        detail::G2PUtils::ToUtf8(fallback.Pronounce(detail::G2PUtils::FromUtf8(word.at("word").get<std::string>()))),
        word.at("phonemes").get<std::string>());
  }
  // eSpeak's voice is process-global, so interleaved accents must not leak into each other.
  const auto us = american.Pronounce(U"quuxify");
  const auto gb = british.Pronounce(U"quuxify");
  ASSERT_NE(us, gb);
  auto a = std::async(std::launch::async, [&] {
    for (int i = 0; i < 20; ++i) EXPECT_EQ(american.Pronounce(U"quuxify"), us);
  });
  auto b = std::async(std::launch::async, [&] {
    for (int i = 0; i < 20; ++i) EXPECT_EQ(british.Pronounce(U"quuxify"), gb);
  });
  a.get();
  b.get();
}

TEST(EnglishG2P, EspeakFallbackSentencesMatchKokoro) {
  const Config config;
  G2PTokenizer tokenizer;
  EXPECT_EQ(tokenizer.Init("en-US", Resources(), config.Path(), "espeak-ng").Code(), kOrtxErrorInvalidArgument);
  const auto library = EspeakLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak NG library.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  for (const bool british : {false, true}) {
    const G2PTransformerEnglish g2p(Resources(), british, library);
    for (const auto& expected : Cases("espeak_sentences.json")) {
      const auto text = expected.at("text").get<std::string>();
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + text);
      ortc::Tensor<int64_t> features(&CppAllocator::Instance());
      const auto prepared = g2p.PreparePOSFeatures(text, kKokoroPhonemeIds, features);
      auto predictions = ScoresForTags(Sentence(text).at("tags"));
      ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
      EXPECT_EQ(g2p.Compute(*prepared, scores), expected.at(british ? "gb" : "us").get<std::string>());
    }
  }
}

}  // namespace
