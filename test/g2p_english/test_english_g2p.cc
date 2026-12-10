// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ortx_g2p_english.h"
#include "frontend.h"

#include <future>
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

EnglishG2PResult Phonemize(const EnglishG2P& g2p, std::string_view text) {
  EnglishG2PResult result;
  const auto status = g2p.Compute(text, result);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return result;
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
  detail::Unicode unicode(detail::LoadJson(path / "unicode.json"));
  detail::Runtime runtime(Api());
  detail::Frontend frontend(runtime, path, unicode);
  for (const auto& fixture : detail::LoadJson(path / "us.fixtures.json")) {
    SCOPED_TRACE(fixture.at("input").get<std::string>());
    const auto tokens = frontend.Analyze(detail::FromUtf8(fixture.at("processed").get<std::string>()));
    Json records = Json::array();
    for (const auto& token : tokens) {
      records.push_back({{"text", detail::ToUtf8(token.text)},
                         {"tag", detail::ToUtf8(token.tag)},
                         {"norm", detail::ToUtf8(token.normalized)},
                         {"whitespace", detail::ToUtf8(token.whitespace)}});
    }
    EXPECT_EQ(records, fixture.at("spacy"));
    std::vector<int64_t> features;
    for (const auto& token : fixture.at("features")) {
      for (const auto& column : token)
        for (const auto& value : column) features.push_back(value.get<int64_t>());
    }
    EXPECT_EQ(frontend.Features(tokens), features);
  }
  for (const auto& fixture : detail::LoadJson(path / "frontend.fixtures.json")) {
    SCOPED_TRACE(fixture.at("text").get<std::string>());
    const auto tokens = frontend.Analyze(detail::FromUtf8(fixture.at("text").get<std::string>()));
    Json records = Json::array();
    for (const auto& token : tokens) {
      records.push_back({{"text", detail::ToUtf8(token.text)},
                         {"tag", detail::ToUtf8(token.tag)},
                         {"norm", detail::ToUtf8(token.normalized)},
                         {"whitespace", detail::ToUtf8(token.whitespace)}});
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
    EnglishG2POptions defaults;
    defaults.british = british;
    EnglishG2P g2p;
    const auto init = g2p.Init(Api(), path, defaults);
    ASSERT_TRUE(init.IsOk()) << init.ToString();
    for (const auto& fixture : detail::LoadJson(path / (british ? "gb.fixtures.json" : "us.fixtures.json"))) {
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + fixture.at("input").get<std::string>());
      std::unique_ptr<EnglishG2P> configured;
      if (!fixture.at("version").is_null() || !fixture.at("preprocess").get<bool>()) {
        auto options = defaults;
        if (!fixture.at("version").is_null()) options.version = fixture.at("version").get<std::string>();
        options.preprocess = fixture.at("preprocess").get<bool>();
        configured = std::make_unique<EnglishG2P>();
        const auto status = configured->Init(Api(), path, options);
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
  EnglishG2P g2p;
  EnglishG2PResult result;
  EXPECT_EQ(g2p.Compute("text", result).Code(), kOrtxErrorInvalidArgument);
  auto status = g2p.Init(Api(), Assets());
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  for (const auto& text : {std::string("\xc0\xaf", 2), std::string("\xed\xa0\x80", 3)}) {
    result = Phonemize(g2p, "The apple.");
    status = g2p.Compute(text, result);
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_TRUE(result.phonemes.empty());
    EXPECT_TRUE(result.tokens.empty());
  }
  status = g2p.Compute(std::string(63, 'q'), result);
  EXPECT_EQ(status.Code(), kOrtxErrorOutOfRange);
  EXPECT_TRUE(result.tokens.empty());
  status = g2p.Init(Api(), Assets() / "nonexistent");
  EXPECT_EQ(status.Code(), kOrtxErrorInvalidFile);
  EXPECT_FALSE(Phonemize(g2p, "The apple.").tokens.empty());
}

TEST(EnglishG2P, PreservesEmptyVersusUnsetAndConcurrentCalls) {
  EnglishG2P g2p;
  const auto status = g2p.Init(Api(), Assets());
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

}  // namespace
