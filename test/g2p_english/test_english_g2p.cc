// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ortx_g2p_tokenizer.h"
#include "g2p_transformer_english.h"
#include "espeak_fallback.h"
#include "c_api_utils.hpp"
#include "frontend.h"
#include "pos_model.h"

#include <future>
#include <chrono>
#include <fstream>
#include <limits>
#include <gsl/util>
#include <gtest/gtest.h>

namespace {
using namespace ort_extensions;
namespace detail = ort_extensions::english_g2p;
using Json = detail::Json;

std::filesystem::path Assets() { return std::filesystem::path("data") / "g2p_english"; }

const OrtApi& Api() {
  const auto* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!api) throw std::runtime_error("The test runtime does not support the configured ORT API version");
  return *api;
}

std::vector<float> Predict(const ortc::Tensor<int64_t>& features) {
  if (features.Shape()[0] == 0) return {};
  struct PosModel {
    g2p_test::Runtime runtime{Api()};
    g2p_test::Session session{runtime, Assets() / "tagger.onnx"};
    PosModel() {
      session.CheckSignature({"features"}, {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64}, {{-1, 6, 4}}, "scores", {-1, 50});
    }
  };
  static PosModel model;
  g2p_test::Tensor input(model.runtime, const_cast<int64_t*>(features.Data()), features.SizeInBytes(), features.Shape(),
                         ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  auto scores = model.session.Run({"features"}, {input.Get()}, "scores");
  if (scores.Shape() != std::vector<int64_t>{features.Shape()[0], 50})
    throw std::runtime_error("Test host: unexpected POS output shape");
  const auto* data = scores.Data<float>();
  return {data, data + features.Shape()[0] * 50};
}

std::vector<detail::LexicalToken> Analyze(const detail::Frontend& frontend, detail::View text) {
  auto tokens = frontend.PreparePOSFeatures(text);
  auto data = frontend.Features(tokens);
  ortc::Tensor<int64_t> features({static_cast<int64_t>(tokens.size()), 6, 4}, data.data());
  auto predictions = Predict(features);
  ortc::Tensor<float> scores({static_cast<int64_t>(tokens.size()), 50}, predictions.data());
  frontend.ApplyTags(tokens, scores);
  return tokens;
}

EnglishG2PResult Phonemize(const G2PTransformerEnglish& g2p, std::string_view text) {
  std::unique_ptr<G2PTransformer::PreparedInput> prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  auto status = g2p.PreparePOSFeatures(text, prepared, features);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  auto predictions = Predict(features);
  ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
  EnglishG2PResult result;
  status = g2p.Transform(*prepared, scores, result);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return result;
}

OrtxStatus Tokenize(const G2PTokenizer& tokenizer, std::string_view text, ortc::Tensor<int64_t>& output) {
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  auto status = tokenizer.PreparePOSFeatures(text, prepared, features);
  if (!status.IsOk()) return status;
  auto predictions = Predict(features);
  ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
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

TEST(EnglishG2P, UpstreamTokenizationPosAndHashEmbeddings) {
  const auto path = Assets();
  detail::Unicode unicode(detail::G2PUtils::LoadJson(path / "unicode.json"));
  detail::Frontend frontend(path, unicode);
  for (const auto& fixture : detail::G2PUtils::LoadJson(path / "us.fixtures.json")) {
    SCOPED_TRACE(fixture.at("input").get<std::string>());
    const auto tokens = Analyze(frontend, detail::G2PUtils::FromUtf8(fixture.at("processed").get<std::string>()));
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
  for (const auto& fixture : detail::G2PUtils::LoadJson(path / "frontend.fixtures.json")) {
    SCOPED_TRACE(fixture.at("text").get<std::string>());
    const auto tokens = Analyze(frontend, detail::G2PUtils::FromUtf8(fixture.at("text").get<std::string>()));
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
  for (const auto british : {false, true}) {
    const auto path = Assets();
    G2PTokenizerOptions defaults;
    defaults.british = british;
    G2PTransformerEnglish g2p;
    const auto init = g2p.Init(path, defaults);
    ASSERT_TRUE(init.IsOk()) << init.ToString();
    for (const auto& fixture : detail::G2PUtils::LoadJson(path / (british ? "gb.fixtures.json" : "us.fixtures.json"))) {
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + fixture.at("input").get<std::string>());
      std::unique_ptr<G2PTransformerEnglish> configured;
      if (!fixture.at("version").is_null() || !fixture.at("preprocess").get<bool>()) {
        auto options = defaults;
        if (!fixture.at("version").is_null()) options.version = fixture.at("version").get<std::string>();
        options.preprocess = fixture.at("preprocess").get<bool>();
        configured = std::make_unique<G2PTransformerEnglish>();
        const auto status = configured->Init(path, options);
        ASSERT_TRUE(status.IsOk()) << status.ToString();
      }
      const auto result = Phonemize(configured ? *configured : g2p, fixture.at("input").get<std::string>());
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
  auto status = g2p.Init(Assets());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  for (const auto& text : {std::string("\xc0\xaf", 2), std::string("\xed\xa0\x80", 3)}) {
    ortc::Tensor<int64_t> features(&CppAllocator::Instance());
    status = g2p.PreparePOSFeatures(text, prepared, features);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(prepared);
    EXPECT_FALSE(features);
  }
  EXPECT_FALSE(Phonemize(g2p, std::string(63, 'q')).tokens.empty());
  status = g2p.Init(Assets() / "nonexistent");
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidFile);
  EXPECT_FALSE(Phonemize(g2p, "The apple.").tokens.empty());
}

TEST(EnglishG2P, PreservesEmptyVersusUnsetAndConcurrentCalls) {
  G2PTransformerEnglish g2p;
  const auto status = g2p.Init(Assets());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  EXPECT_TRUE(Phonemize(g2p, "").tokens.empty());
  const auto empty = Phonemize(g2p, "[word](///)");
  ASSERT_FALSE(empty.tokens.empty());
  EXPECT_EQ(empty.tokens[0].phonemes, std::optional<std::string>(""));
  EXPECT_FALSE(empty.tokens[0].start_ts.has_value());
  const auto expected = Phonemize(g2p, "The apple and the banana.").phonemes;
  auto a = std::async(std::launch::async, [&] { return Phonemize(g2p, "The apple and the banana.").phonemes; });
  auto b = std::async(std::launch::async, [&] { return Phonemize(g2p, "The apple and the banana.").phonemes; });
  EXPECT_EQ(a.get(), expected);
  EXPECT_EQ(b.get(), expected);
}

TEST(G2PTokenizer, MatchesReferenceTokensThroughVocabulary) {
  const auto config_path = std::filesystem::path("data") / "kokoro_config.json";
  const auto vocab = detail::G2PUtils::LoadJson(config_path).at("vocab");
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  for (const bool british : {false, true}) {
    G2PTokenizerOptions defaults;
    defaults.british = british;
    G2PTokenizer tokenizer;
    auto status = tokenizer.Init(G2PLanguage::English, Assets(), config_path, defaults);
    ASSERT_TRUE(status.IsOk()) << status.ToString();
    for (const auto& fixture :
         detail::G2PUtils::LoadJson(Assets() / (british ? "gb.fixtures.json" : "us.fixtures.json"))) {
      SCOPED_TRACE(fixture.at("input").get<std::string>());
      std::unique_ptr<G2PTokenizer> configured;
      if (!fixture.at("version").is_null() || !fixture.at("preprocess").get<bool>()) {
        auto options = defaults;
        if (!fixture.at("version").is_null()) options.version = fixture.at("version").get<std::string>();
        options.preprocess = fixture.at("preprocess").get<bool>();
        configured = std::make_unique<G2PTokenizer>();
        status = configured->Init(G2PLanguage::English, Assets(), config_path, options);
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
      status = Tokenize(configured ? *configured : tokenizer, fixture.at("input").get<std::string>(), output);
      ASSERT_TRUE(status.IsOk()) << status.ToString();
      EXPECT_EQ(output.Shape(), (std::vector<int64_t>{1, static_cast<int64_t>(expected.size())}));
      EXPECT_EQ(std::vector<int64_t>(output.Data(), output.Data() + output.NumberOfElement()), expected);
    }
  }
}

TEST(G2PTokenizer, ReportsErrorsPreservesInitializationAndSupportsConcurrentCalls) {
  const auto config_path = std::filesystem::path("data") / "kokoro_config.json";
  G2PTokenizer tokenizer;
  auto run = [&](std::string_view text) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    const auto status = Tokenize(tokenizer, text, output);
    if (!status.IsOk()) throw std::runtime_error(status.ToString());
    return std::vector<int64_t>(output.Data(), output.Data() + output.NumberOfElement());
  };
  auto status = tokenizer.Init(G2PLanguage::English, Assets(), config_path);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  const auto expected = run("The apple.");
  for (const auto language : {static_cast<G2PLanguage>(-1), static_cast<G2PLanguage>(100)}) {
    EXPECT_EQ(tokenizer.Init(language, Assets(), config_path).Code(), kOrtxErrorNotImplemented);
    EXPECT_EQ(run("The apple."), expected);
  }
  EXPECT_EQ(tokenizer.Init(G2PLanguage::English, Assets(), config_path / "missing").Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(run("The apple."), expected);
  EXPECT_EQ(tokenizer.Init(G2PLanguage::English, Assets() / "missing", config_path).Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(run("The apple."), expected);
  for (const auto& text : {std::string("\xc0\xaf", 2), std::string(511, '!')}) {
    ortc::Tensor<int64_t> output(&CppAllocator::Instance());
    status = Tokenize(tokenizer, text, output);
    EXPECT_FALSE(status.IsOk());
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(output);
  }
  EXPECT_EQ(run(""), (std::vector<int64_t>{0, 0}));
  auto first = std::async(std::launch::async, [&] { return run("The apple."); });
  auto second = std::async(std::launch::async, [&] { return run("The apple."); });
  EXPECT_EQ(first.get(), expected);
  EXPECT_EQ(second.get(), expected);
}

TEST(G2PTokenizer, PreparedRequestsRemainIndependentAndTrackInitialization) {
  const auto config = std::filesystem::path("data") / "kokoro_config.json";
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init(G2PLanguage::English, Assets(), config).IsOk());
  G2PPreparedInput apple, banana;
  ortc::Tensor<int64_t> apple_features(&CppAllocator::Instance());
  ortc::Tensor<int64_t> banana_features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The apple.", apple, apple_features).IsOk());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The banana.", banana, banana_features).IsOk());
  auto apple_predictions = Predict(apple_features);
  auto banana_predictions = Predict(banana_features);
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
  ASSERT_TRUE(other.Init(G2PLanguage::English, Assets(), config).IsOk());
  ortc::Tensor<int64_t> foreign(&CppAllocator::Instance());
  EXPECT_EQ(other.Compute(moved, apple_scores, foreign).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(tokenizer.Init(G2PLanguage::English, Assets() / "missing", config).Code(), kOrtxErrorInvalidFile);
  EXPECT_EQ(complete(tokenizer, moved, apple_scores), expected_apple);
  auto first = std::async(std::launch::async, [&] { return complete(tokenizer, moved, apple_scores); });
  auto second = std::async(std::launch::async, [&] { return complete(tokenizer, banana, banana_scores); });
  EXPECT_EQ(first.get(), expected_apple);
  EXPECT_EQ(second.get(), expected_banana);
  G2PTokenizer relocated = std::move(tokenizer);
  EXPECT_EQ(complete(relocated, moved, apple_scores), expected_apple);
  ASSERT_TRUE(relocated.Init(G2PLanguage::English, Assets(), config).IsOk());
  ortc::Tensor<int64_t> stale(&CppAllocator::Instance());
  EXPECT_EQ(relocated.Compute(moved, apple_scores, stale).Code(), kOrtxErrorInvalidArgument);
  EXPECT_FALSE(stale);
}

TEST(G2PTokenizer, RejectsInvalidScoresAndInvalidatesFailedPreparation) {
  G2PTokenizer tokenizer;
  ASSERT_TRUE(
      tokenizer.Init(G2PLanguage::English, Assets(), std::filesystem::path("data") / "kokoro_config.json").IsOk());
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  ASSERT_TRUE(tokenizer.PreparePOSFeatures("The apple.", prepared, features).IsOk());
  const auto count = features.Shape()[0];
  auto predictions = Predict(features);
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

TEST(G2PTokenizer, InitializationAndPreparationDoNotRequireThePosModelFile) {
  const auto temporary =
      std::filesystem::temp_directory_path() /
      ("ortx_g2p_prepare_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  const std::vector<std::string> files{"manifest.json", "unicode.json", "tokenizer.json",
                                       "numbers.json",  "us.gold.json", "us.silver.json"};
  auto cleanup = gsl::finally([&] {
    for (const auto& file : files) std::filesystem::remove(temporary / file);
    std::filesystem::remove(temporary / "espeak.json");
    std::filesystem::remove(temporary);
  });
  for (const auto& file : files) std::filesystem::copy_file(Assets() / file, temporary / file);
  auto config = detail::G2PUtils::LoadJson(Assets() / "espeak.json");
  config["library"] = std::filesystem::canonical(Assets() / config.at("library").get<std::string>()).u8string();
  config["data"] = std::filesystem::canonical(Assets() / config.at("data").get<std::string>()).u8string();
  std::ofstream(temporary / "espeak.json") << config.dump();
  ASSERT_FALSE(std::filesystem::exists(temporary / "tagger.onnx"));
  G2PTokenizer tokenizer;
  auto status = tokenizer.Init(G2PLanguage::English, temporary, std::filesystem::path("data") / "kokoro_config.json");
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  G2PPreparedInput prepared;
  ortc::Tensor<int64_t> features(&CppAllocator::Instance());
  status = tokenizer.PreparePOSFeatures("The apple.", prepared, features);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  auto predictions = Predict(features);
  ortc::Tensor<float> scores({features.Shape()[0], 50}, predictions.data());
  ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
  status = tokenizer.Compute(prepared, scores, ids);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  EXPECT_GT(ids.NumberOfElement(), 2);
}

TEST(EnglishG2P, EspeakMatchesReferenceAndIsolatesAccentsAcrossConcurrentCalls) {
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  for (const auto& fixture : detail::G2PUtils::LoadJson(Assets() / "espeak.fixtures.json")) {
    SCOPED_TRACE(fixture.dump());
    detail::EspeakFallback fallback(Assets(), fixture.at("british").get<bool>(),
                                    fixture.at("version").is_null() ? "" : fixture.at("version").get<std::string>(),
                                    unicode);
    EXPECT_EQ(
        detail::G2PUtils::ToUtf8(fallback.Pronounce(detail::G2PUtils::FromUtf8(fixture.at("word").get<std::string>()))),
        fixture.at("phonemes").get<std::string>());
  }
  detail::EspeakFallback american(Assets(), false, "", unicode);
  detail::EspeakFallback british(Assets(), true, "", unicode);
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

TEST(EnglishG2P, EspeakResourceFailuresPreserveAnAlreadyLoadedEngine) {
  detail::Unicode unicode(detail::G2PUtils::LoadJson(Assets() / "unicode.json"));
  detail::EspeakFallback working(Assets(), false, "", unicode);
  const auto expected = working.Pronounce(U"quuxify");
  const auto temporary = std::filesystem::temp_directory_path() /
                         ("ortx_espeak_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(temporary));
  auto cleanup = gsl::finally([&] {
    std::filesystem::remove(temporary / "espeak.json");
    std::filesystem::remove(temporary / "empty.dll");
    std::filesystem::remove(temporary);
  });
  auto config = detail::G2PUtils::LoadJson(Assets() / "espeak.json");
  config["library"] = std::filesystem::canonical(Assets() / config.at("library").get<std::string>()).u8string();
  config["data"] = std::filesystem::canonical(Assets() / config.at("data").get<std::string>()).u8string();
  config["version"] = "incompatible";
  auto initialize = [&]() {
    std::ofstream(temporary / "espeak.json") << config.dump();
    return g2p::G2PUtils::WithStatus([&]() -> OrtxStatus {
      detail::EspeakFallback invalid(temporary, false, "", unicode);
      return {};
    });
  };
  EXPECT_EQ(initialize().Code(), kOrtxErrorInvalidArgument);
  config["library"] = "missing.dll";
  EXPECT_EQ(initialize().Code(), kOrtxErrorInvalidFile);
  config["library"] = "empty.dll";
  std::ofstream(temporary / "empty.dll").close();
  EXPECT_EQ(initialize().Code(), kOrtxErrorInternal);
  EXPECT_EQ(working.Pronounce(U"quuxify"), expected);
}

}  // namespace
