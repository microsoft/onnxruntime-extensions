// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"
#include "g2p_transformer_english.h"
#include "espeak_fallback.h"
#include "c_api_utils.hpp"
#include "frontend.h"

#include <algorithm>
#include <future>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <gsl/util>
#include <gtest/gtest.h>

namespace {
using namespace ort_extensions;
namespace detail = ort_extensions::english_g2p;
using Json = detail::Json;

std::filesystem::path Assets() { return std::filesystem::path("data") / "g2p_english"; }
std::filesystem::path Cases() { return std::filesystem::path("data") / "g2p_english_cases"; }

std::filesystem::path TestLibrary() {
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

G2PTokenizerOptions WithoutFallback() {
  G2PTokenizerOptions options;
  options.fallback = false;
  return options;
}

std::vector<float> ScoresForTags(const std::vector<std::string>& tags) {
  // Compute consumes argmax labels, so fixed tags can be supplied as one-hot score rows.
  static const auto labels =
      detail::G2PUtils::LoadJson(Assets() / "tokenizer.json").at("labels").get<std::vector<std::string>>();
  std::vector<float> scores(tags.size() * labels.size(), 0.0f);
  for (size_t row = 0; row < tags.size(); ++row) {
    const auto label = std::find(labels.begin(), labels.end(), tags[row]);
    if (label == labels.end()) throw std::invalid_argument("Unknown reference POS tag: " + tags[row]);
    scores[row * labels.size() + static_cast<size_t>(label - labels.begin())] = 1.0f;
  }
  return scores;
}

std::vector<float> ScoresForTokens(const Json& tokens) {
  std::vector<std::string> tags;
  for (const auto& token : tokens) tags.push_back(token.at("tag").get<std::string>());
  return ScoresForTags(tags);
}

std::vector<detail::LexicalToken> Analyze(const detail::Frontend& frontend, detail::View text,
                                          const Json& expected_tokens) {
  auto tokens = frontend.PreparePOSFeatures(text);
  auto predictions = ScoresForTokens(expected_tokens);
  ortc::Tensor<float> scores({static_cast<int64_t>(expected_tokens.size()), 50}, predictions.data());
  frontend.ApplyTags(tokens, scores);
  return tokens;
}

EnglishG2PResult Phonemize(const G2PTransformerEnglish& g2p, std::string_view text, std::vector<float> predictions) {
  std::unique_ptr<G2PTransformer::PreparedInput> prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  auto status = g2p.PreparePOSFeatures(text, prepared, features);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  ortc::Tensor<float> scores({static_cast<int64_t>(predictions.size() / 50), 50}, predictions.data());
  EnglishG2PResult result;
  status = g2p.Transform(*prepared, scores, result);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return result;
}

OrtxStatus Tokenize(const G2PTokenizer& tokenizer, std::string_view text, ortc::Tensor<int64_t>& output,
                    std::vector<float> predictions) {
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  auto status = tokenizer.PreparePOSFeatures(text, prepared, features);
  if (!status.IsOk()) return status;
  ortc::Tensor<float> scores({static_cast<int64_t>(predictions.size() / 50), 50}, predictions.data());
  return tokenizer.Compute(prepared, scores, output);
}
template <typename T>
Json Nullable(const std::optional<T>& value) {
  return value ? Json(*value) : Json(nullptr);
}

Json Record(const EnglishG2PToken& token) {
  const auto& meta = token.metadata.value();
  return {{"text", token.text},
          {"tag", token.tag},
          {"whitespace", token.whitespace},
          {"phonemes", Nullable(token.phonemes)},
          {"start_ts", Nullable(token.start_ts)},
          {"end_ts", Nullable(token.end_ts)},
          {"rating", Nullable(token.rating)},
          {"_",
           {{"is_head", Nullable(meta.is_head)},
            {"alias", Nullable(meta.alias)},
            {"stress", Nullable(meta.stress)},
            {"currency", Nullable(meta.currency)},
            {"num_flags", Nullable(meta.num_flags)},
            {"prespace", Nullable(meta.prespace)},
            {"rating", Nullable(meta.rating)}}}};
}

TEST(EnglishG2P, ReferenceTokenizationFeaturesAndSuppliedTags) {
  const auto path = Assets();
  detail::Unicode unicode(detail::G2PUtils::LoadJson(path / "unicode.json"));
  detail::Frontend frontend(path, unicode);
  for (const auto& fixture : detail::G2PUtils::LoadJson(Cases() / "us.fixtures.json")) {
    SCOPED_TRACE(fixture.at("input").get<std::string>());
    const auto tokens =
        Analyze(frontend, detail::G2PUtils::FromUtf8(fixture.at("processed").get<std::string>()), fixture.at("spacy"));
    Json records = Json::array();
    for (const auto& token : tokens) {
      records.push_back({{"text", detail::G2PUtils::ToUtf8(token.text)},
                         {"tag", detail::G2PUtils::ToUtf8(token.tag)},
                         {"norm", detail::G2PUtils::ToUtf8(token.normalized)},
                         {"whitespace", detail::G2PUtils::ToUtf8(token.whitespace)}});
    }
    EXPECT_EQ(records, fixture.at("spacy"));
    std::vector<int64_t> features;
    for (const auto& token : fixture.at("features")) {
      for (const auto& column : token)
        for (const auto& value : column) features.push_back(value.get<int64_t>());
    }
    EXPECT_EQ(frontend.Features(tokens), features);
  }
  for (const auto& fixture : detail::G2PUtils::LoadJson(Cases() / "frontend.fixtures.json")) {
    SCOPED_TRACE(fixture.at("text").get<std::string>());
    const auto tokens =
        Analyze(frontend, detail::G2PUtils::FromUtf8(fixture.at("text").get<std::string>()), fixture.at("tokens"));
    Json records = Json::array();
    for (const auto& token : tokens) {
      records.push_back({{"text", detail::G2PUtils::ToUtf8(token.text)},
                         {"tag", detail::G2PUtils::ToUtf8(token.tag)},
                         {"norm", detail::G2PUtils::ToUtf8(token.normalized)},
                         {"whitespace", detail::G2PUtils::ToUtf8(token.whitespace)}});
    }
    EXPECT_EQ(records, fixture.at("tokens"));
    std::vector<int64_t> features;
    for (const auto& row : fixture.at("features")) {
      for (const auto& column : row)
        for (const auto& value : column) features.push_back(value.get<int64_t>());
    }
    EXPECT_EQ(frontend.Features(tokens), features);
  }
}

TEST(EnglishG2P, CompleteAmericanAndBritishReferenceOutput) {
  const auto library = TestLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak binary.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  for (const auto british : {false, true}) {
    const auto path = Assets();
    G2PTokenizerOptions defaults;
    defaults.espeak_library = library;
    const auto* locale = british ? "en-GB" : "en-US";
    G2PTransformerEnglish g2p;
    const auto init = g2p.Init(locale, path, defaults);
    ASSERT_TRUE(init.IsOk()) << init.ToString();
    for (const auto& fixture :
         detail::G2PUtils::LoadJson(Cases() / (british ? "gb.fixtures.json" : "us.fixtures.json"))) {
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + fixture.at("input").get<std::string>());
      std::unique_ptr<G2PTransformerEnglish> configured;
      if (!fixture.at("version").is_null() || !fixture.at("preprocess").get<bool>()) {
        auto options = defaults;
        if (!fixture.at("version").is_null()) options.version = fixture.at("version").get<std::string>();
        options.preprocess = fixture.at("preprocess").get<bool>();
        configured = std::make_unique<G2PTransformerEnglish>();
        const auto status = configured->Init(locale, path, options);
        ASSERT_TRUE(status.IsOk()) << status.ToString();
      }
      const auto result = Phonemize(configured ? *configured : g2p, fixture.at("input").get<std::string>(),
                                    ScoresForTokens(fixture.at("spacy")));
      EXPECT_EQ(result.phonemes, fixture.at("phonemes").get<std::string>());
      Json records = Json::array();
      for (const auto& token : result.tokens) records.push_back(Record(token));
      EXPECT_EQ(records, fixture.at("tokens"));
    }
  }
}

TEST(EnglishG2P, RejectsInvalidInputAndUnsupportedResources) {
  G2PTransformerEnglish g2p;
  std::unique_ptr<G2PTransformer::PreparedInput> prepared;
  ortc::Tensor<int64_t> uninitialized(&CppAllocator::Instance());
  EXPECT_EQ(g2p.PreparePOSFeatures("text", prepared, uninitialized).Code(), kOrtxErrorInvalidArgument);
  auto status = g2p.Init("en-US", Assets(), WithoutFallback());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  for (const auto& text : {std::string("\xc0\xaf", 2), std::string("\xed\xa0\x80", 3)}) {
    ortc::Tensor<int64_t> features(&CppAllocator::Instance());
    status = g2p.PreparePOSFeatures(text, prepared, features);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(prepared);
    EXPECT_FALSE(features);
  }
  EXPECT_FALSE(Phonemize(g2p, std::string(63, 'q'), ScoresForTags({"NN"})).tokens.empty());
  status = g2p.Init("en-US", Assets() / "nonexistent");
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidFile);
  EXPECT_FALSE(Phonemize(g2p, "The apple.", ScoresForTags({"DT", "NN", "."})).tokens.empty());
}

TEST(EnglishG2P, PreservesEmptyVersusUnsetAndConcurrentCalls) {
  G2PTransformerEnglish g2p;
  const auto status = g2p.Init("en-US", Assets(), WithoutFallback());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  EXPECT_TRUE(Phonemize(g2p, "", {}).tokens.empty());
  const auto empty = Phonemize(g2p, "[word](///)", ScoresForTags({"NN"}));
  ASSERT_FALSE(empty.tokens.empty());
  EXPECT_EQ(empty.tokens[0].phonemes, std::optional<std::string>(""));
  EXPECT_FALSE(empty.tokens[0].start_ts.has_value());
  const auto scores = ScoresForTags({"DT", "NN", "CC", "DT", "NN", "."});
  const auto expected = Phonemize(g2p, "The apple and the banana.", scores).phonemes;
  auto a = std::async(std::launch::async, [&] { return Phonemize(g2p, "The apple and the banana.", scores).phonemes; });
  auto b = std::async(std::launch::async, [&] { return Phonemize(g2p, "The apple and the banana.", scores).phonemes; });
  EXPECT_EQ(a.get(), expected);
  EXPECT_EQ(b.get(), expected);
}

TEST(G2PTokenizer, MatchesReferenceTokensThroughVocabulary) {
  const auto library = TestLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak binary.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  const auto config_path = std::filesystem::path("data") / "kokoro_config.json";
  const auto vocab = detail::G2PUtils::LoadJson(config_path).at("vocab");
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  for (const bool british : {false, true}) {
    G2PTokenizerOptions defaults;
    defaults.espeak_library = library;
    const auto* locale = british ? "en-gb" : "en-US";
    G2PTokenizer tokenizer;
    auto status = tokenizer.Init(locale, Assets(), config_path, defaults);
    ASSERT_TRUE(status.IsOk()) << status.ToString();
    for (const auto& fixture :
         detail::G2PUtils::LoadJson(Cases() / (british ? "gb.fixtures.json" : "us.fixtures.json"))) {
      SCOPED_TRACE(fixture.at("input").get<std::string>());
      std::unique_ptr<G2PTokenizer> configured;
      if (!fixture.at("version").is_null() || !fixture.at("preprocess").get<bool>()) {
        auto options = defaults;
        if (!fixture.at("version").is_null()) options.version = fixture.at("version").get<std::string>();
        options.preprocess = fixture.at("preprocess").get<bool>();
        configured = std::make_unique<G2PTokenizer>();
        status = configured->Init(locale, Assets(), config_path, options);
        ASSERT_TRUE(status.IsOk()) << status.ToString();
      }
      std::u32string phonemes;
      for (const auto& token : fixture.at("tokens")) {
        if (!token.at("phonemes").is_null())
          phonemes += detail::G2PUtils::FromUtf8(token.at("phonemes").get<std::string>());
        if (!token.at("whitespace").get<std::string>().empty()) phonemes += U' ';
      }
      std::vector<int64_t> expected{0};
      for (auto c : unicode.Trim(phonemes)) {
        const auto key = detail::G2PUtils::ToUtf8(std::u32string(1, c));
        if (vocab.contains(key)) expected.push_back(vocab.at(key).get<int64_t>());
      }
      expected.push_back(0);
      ortc::Tensor<int64_t> output(&CppAllocator::Instance());
      status = Tokenize(configured ? *configured : tokenizer, fixture.at("input").get<std::string>(), output,
                        ScoresForTokens(fixture.at("spacy")));
      ASSERT_TRUE(status.IsOk()) << status.ToString();
      EXPECT_EQ(output.Shape(), (std::vector<int64_t>{1, static_cast<int64_t>(expected.size())}));
      EXPECT_EQ(std::vector<int64_t>(output.Data(), output.Data() + output.NumberOfElement()), expected);
    }
  }
}

TEST(G2PTokenizer, ReportsErrorsPreservesInitializationAndSupportsConcurrentCalls) {
  const auto config_path = std::filesystem::path("data") / "kokoro_config.json";
  G2PTokenizer tokenizer;
  auto run = [&](std::string_view text, const std::vector<float>& scores) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    const auto status = Tokenize(tokenizer, text, output, scores);
    if (!status.IsOk()) throw std::runtime_error(status.ToString());
    return std::vector<int64_t>(output.Data(), output.Data() + output.NumberOfElement());
  };
  auto status = tokenizer.Init("en-US", Assets(), config_path, WithoutFallback());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  const auto scores = ScoresForTags({"DT", "NN", "."});
  const auto expected = run("The apple.", scores);
  for (const auto* language : {"", "en", "ja-JP", "en_US"}) {
    EXPECT_EQ(tokenizer.Init(language, Assets(), config_path).Code(), kOrtxErrorNotImplemented);
    EXPECT_EQ(run("The apple.", scores), expected);
  }
  EXPECT_EQ(tokenizer.Init("en-US", Assets(), config_path / "missing").Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(run("The apple.", scores), expected);
  EXPECT_EQ(tokenizer.Init("en-US", Assets() / "missing", config_path).Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(run("The apple.", scores), expected);
  ortc::Tensor<int64_t> invalid(&CppAllocator::Instance());
  EXPECT_EQ(Tokenize(tokenizer, std::string("\xc0\xaf", 2), invalid, {}).Code(), kOrtxErrorInvalidArgument);
  EXPECT_FALSE(invalid);
  ortc::Tensor<int64_t> too_long(&CppAllocator::Instance());
  EXPECT_EQ(
      Tokenize(tokenizer, std::string(511, '!'), too_long, ScoresForTags(std::vector<std::string>(511, "."))).Code(),
      kOrtxErrorOutOfRange);
  EXPECT_FALSE(too_long);
  EXPECT_EQ(run("", {}), (std::vector<int64_t>{0, 0}));
  auto first = std::async(std::launch::async, [&] { return run("The apple.", scores); });
  auto second = std::async(std::launch::async, [&] { return run("The apple.", scores); });
  EXPECT_EQ(first.get(), expected);
  EXPECT_EQ(second.get(), expected);
}

TEST(G2PTokenizer, PreparedRequestsRemainIndependentAndTrackInitialization) {
  const auto config = std::filesystem::path("data") / "kokoro_config.json";
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("en-US", Assets(), config, WithoutFallback()).IsOk());
  G2PPreparedInput apple, banana;
  ortc::Tensor<int64_t> apple_features(&CppAllocator::Instance());
  ortc::Tensor<int64_t> banana_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The apple.", apple, apple_features).IsOk());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The banana.", banana, banana_features).IsOk());
  auto apple_predictions = ScoresForTags({"DT", "NN", "."});
  auto banana_predictions = ScoresForTags({"DT", "NN", "."});
  ortc::Tensor<float> apple_scores({apple_features.Shape()[0], 50}, apple_predictions.data());
  ortc::Tensor<float> banana_scores({banana_features.Shape()[0], 50}, banana_predictions.data());
  auto moved = std::move(apple);
  auto complete = [&](const G2PTokenizer& target, const G2PPreparedInput& input, const ortc::Tensor<float>& scores) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    const auto status = target.Compute(input, scores, output);
    if (!status.IsOk()) throw std::runtime_error(status.ToString());
    return std::vector<int64_t>(output.Data(), output.Data() + output.NumberOfElement());
  };
  const auto expected_apple = complete(tokenizer, moved, apple_scores);
  const auto expected_banana = complete(tokenizer, banana, banana_scores);
  EXPECT_NE(expected_apple, expected_banana);
  ortc::Tensor<int64_t> moved_from(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.Compute(apple, apple_scores, moved_from).Code(), kOrtxErrorInvalidArgument);
  G2PTokenizer other;
  ASSERT_TRUE(other.Init("en-US", Assets(), config, WithoutFallback()).IsOk());
  ortc::Tensor<int64_t> foreign(&CppAllocator::Instance());
  EXPECT_EQ(other.Compute(moved, apple_scores, foreign).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(tokenizer.Init("en-US", Assets() / "missing", config).Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(complete(tokenizer, moved, apple_scores), expected_apple);
  auto first = std::async(std::launch::async, [&] { return complete(tokenizer, moved, apple_scores); });
  auto second = std::async(std::launch::async, [&] { return complete(tokenizer, banana, banana_scores); });
  EXPECT_EQ(first.get(), expected_apple);
  EXPECT_EQ(second.get(), expected_banana);
  G2PTokenizer relocated = std::move(tokenizer);
  EXPECT_EQ(complete(relocated, moved, apple_scores), expected_apple);
  ASSERT_TRUE(relocated.Init("en-US", Assets(), config, WithoutFallback()).IsOk());
  ortc::Tensor<int64_t> stale(&CppAllocator::Instance());
  EXPECT_EQ(relocated.Compute(moved, apple_scores, stale).Code(), kOrtxErrorInvalidArgument);
  EXPECT_FALSE(stale);
}

TEST(G2PTokenizer, RejectsInvalidScoresAndInvalidatesFailedPreparation) {
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("en-US", Assets(), std::filesystem::path("data") / "kokoro_config.json",
                            WithoutFallback()).IsOk());
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The apple.", prepared, features).IsOk());
  const auto count = features.Shape()[0];
  auto predictions = ScoresForTags({"DT", "NN", "."});
  auto reject = [&](const ortc::Tensor<float>& scores) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    const auto status = tokenizer.Compute(prepared, scores, output);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(output);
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
  const auto original = predictions[0];
  for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    predictions[0] = invalid;
    ortc::Tensor<float> scores({count, 50}, predictions.data());
    reject(scores);
  }
  predictions[0] = original;
  ortc::Tensor<float> valid({count, 50}, predictions.data());
  ortc::Tensor<int64_t> output(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.Compute(prepared, valid, output).IsOk());
  const auto previous_shape = output.Shape();
  EXPECT_EQ(tokenizer.Compute(prepared, valid, output).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(output.Shape(), previous_shape);
  ortc::Tensor<int64_t> invalid_features(&CppAllocator::Instance());
  EXPECT_EQ(tokenizer.PreparePOSFeatures(std::string("\xc0\xaf", 2), prepared, invalid_features).Code(),
            kOrtxErrorInvalidArgument);
  reject(valid);
  EXPECT_FALSE(invalid_features);
  G2PPreparedInput empty;
  ortc::Tensor<int64_t> empty_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("", empty, empty_features).IsOk());
  EXPECT_EQ(empty_features.Shape(), (std::vector<int64_t>{0, 6, 4}));
  ortc::Tensor<int64_t> empty_output(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.Compute(empty, missing, empty_output).IsOk());
  EXPECT_EQ(empty_output.Shape(), (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(empty_output.Data()[0], 0);
  EXPECT_EQ(empty_output.Data()[1], 0);
}

TEST(G2PTokenizer, CompletePipelineDoesNotRequireThePosModelFile) {
  const auto temporary =
      std::filesystem::temp_directory_path() /
      ("ortx_g2p_prepare_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  const std::vector<std::string> files{"manifest.json", "unicode.json", "tokenizer.json",
                                       "numbers.json",  "us.gold.json", "us.silver.json"};
  auto cleanup = gsl::finally([&] {
    for (const auto& file : files) std::filesystem::remove(temporary / file);
    std::filesystem::remove(temporary);
  });
  for (const auto& file : files) std::filesystem::copy_file(Assets() / file, temporary / file);
  ASSERT_FALSE(std::filesystem::exists(temporary / "tagger.onnx"));
  G2PTokenizer tokenizer;
  const auto config = std::filesystem::path("data") / "kokoro_config.json";
  EXPECT_EQ(tokenizer.Init("en-US", temporary, config).Code(), kOrtxErrorInvalidArgument);
  auto status = tokenizer.Init("en-US", temporary, config, WithoutFallback());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  status = tokenizer.PreparePOSFeatures("The apple.", prepared, features);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  auto predictions = ScoresForTags({"DT", "NN", "."});
  ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
  ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
  status = tokenizer.Compute(prepared, scores, ids);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  EXPECT_GT(ids.NumberOfElement(), 2);

  ortc::Tensor<int64_t> unknown(&CppAllocator::Instance());
  status = Tokenize(tokenizer, std::string(63, 'q'), unknown, ScoresForTags({"NN"}));
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  ASSERT_EQ(unknown.NumberOfElement(), 2);
  EXPECT_EQ(unknown.Data()[0], 0);
  EXPECT_EQ(unknown.Data()[1], 0);
}

TEST(EnglishG2P, EspeakMatchesReferenceAndIsolatesAccentsAcrossConcurrentCalls) {
  const auto library = TestLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak binary.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  for (const auto& fixture : detail::G2PUtils::LoadJson(Cases() / "espeak.fixtures.json")) {
    SCOPED_TRACE(fixture.dump());
    detail::EspeakFallback fallback(Assets(), library, fixture.at("british").get<bool>(),
                                    fixture.at("version").is_null() ? "" : fixture.at("version").get<std::string>(),
                                    unicode);
    EXPECT_EQ(
        detail::G2PUtils::ToUtf8(fallback.Pronounce(detail::G2PUtils::FromUtf8(fixture.at("word").get<std::string>()))),
        fixture.at("phonemes").get<std::string>());
  }
  detail::EspeakFallback american(Assets(), library, false, "", unicode);
  detail::EspeakFallback british(Assets(), library, true, "", unicode);
  const auto us = american.Pronounce(U"quuxify");
  const auto gb = british.Pronounce(U"quuxify");
  auto first = std::async(std::launch::async, [&] {
    for (int i = 0; i < 20; ++i) EXPECT_EQ(american.Pronounce(U"quuxify"), us);
  });
  auto second = std::async(std::launch::async, [&] {
    for (int i = 0; i < 20; ++i) EXPECT_EQ(british.Pronounce(U"quuxify"), gb);
  });
  first.get();
  second.get();
}

TEST(EnglishG2P, EspeakUsesRuntimePathAndSupportsExplicitShutdown) {
  const auto library = TestLibrary();
  if (library.empty()) GTEST_SKIP() << "Set ORTX_TEST_ESPEAK_LIBRARY_PATH to the trusted eSpeak binary.";
  auto shutdown = gsl::finally([] { ShutdownG2P(); });
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  const auto temporary =
      std::filesystem::absolute(Assets().parent_path()) /
      ("ortx_espeak_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  auto cleanup = gsl::finally([&] {
    std::filesystem::remove(temporary / "espeak.json");
    std::filesystem::remove(temporary);
  });
  auto config = detail::G2PUtils::LoadJson(Assets() / "espeak.json");
  config["library"] = "missing-model-selected-library";
  config.erase("data");
  auto initialize = [&](const std::filesystem::path& path) {
    std::ofstream(temporary / "espeak.json") << config.dump();
    return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
      detail::EspeakFallback invalid(temporary, path, false, "", unicode);
      return {};
    });
  };
  EXPECT_EQ(initialize({}).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(initialize(temporary / "missing.dll").Code(), kOrtxErrorInvalidFile);
  config["data"] = "../g2p_english";
  EXPECT_EQ(initialize(library).Code(), kOrtxErrorInvalidArgument);

  detail::EspeakFallback working(Assets(), library, false, "", unicode);
  const auto expected = working.Pronounce(U"quuxify");
  EXPECT_FALSE(expected.empty());
  ShutdownG2P();
  EXPECT_THROW(working.Pronounce(U"quuxify"), std::runtime_error);
  detail::EspeakFallback reloaded(Assets(), library, false, "", unicode);
  EXPECT_EQ(reloaded.Pronounce(U"quuxify"), expected);
  EXPECT_THROW(working.Pronounce(U"quuxify"), std::runtime_error);
}

}  // namespace
