// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "g2p_tokenizer.h"
#include "g2p_transformer.h"
#include "pos_tokenizer.h"
#include "c_api_utils.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <gtest/gtest.h>

namespace {
using namespace ort_extensions;
namespace english = ort_extensions::g2p::english;
using g2p::G2PUtils;
using Json = g2p::Json;

// Linguistic resources ship with the model and are deployed here; they are not checked in.
std::filesystem::path Resources() { return std::filesystem::path("data") / "g2p_english"; }

// Kokoro phoneme strings recorded from Misaki e820629 with Kokoro's settings and no eSpeak fallback.
const Json& Sentences() {
  static const auto cases = G2PUtils::LoadJson(std::filesystem::path("data") / "g2p_english_cases" / "sentences.json");
  return cases;
}

const Json& Sentence(std::string_view text) {
  const auto& cases = Sentences();
  const auto found =
      std::find_if(cases.begin(), cases.end(), [&](const Json& c) { return c.at("text").get<std::string>() == text; });
  if (found == cases.end()) throw std::invalid_argument("Missing reference sentence");
  return *found;
}

std::vector<int64_t> FeatureValues(const Json& sentence) {
  std::vector<int64_t> values;
  for (const auto& row : sentence.at("features")) {
    for (const auto& value : row) values.push_back(value.get<int64_t>());
  }
  return values;
}

// One-hot scores for fixed tags. G2P keeps each token's highest-scoring tag, so these stand in for the POS model.
OrtxStatus WriteScores(const Json& tags, ortc::Tensor<float>& scores) {
  static const auto labels =
      G2PUtils::LoadJson(Resources() / "tokenizer.json").at("labels").get<std::vector<std::string>>();
  auto* data = scores.Allocate({static_cast<int64_t>(tags.size()), static_cast<int64_t>(labels.size())});
  std::fill(data, data + tags.size() * labels.size(), 0.0f);
  for (size_t row = 0; row < tags.size(); ++row) {
    const auto label = std::find(labels.begin(), labels.end(), tags[row].get<std::string>());
    if (label == labels.end()) return {kOrtxErrorInvalidArgument, "Unknown reference POS tag"};
    data[row * labels.size() + static_cast<size_t>(label - labels.begin())] = 1.0f;
  }
  return {};
}

// Stands in for tagger.onnx: returns the recorded tags of the reference sentence with these features.
OrtxStatus ReferenceTagger(const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) {
  const std::vector<int64_t> values(features.Data(), features.Data() + features.NumberOfElement());
  for (const auto& sentence : Sentences()) {
    if (FeatureValues(sentence) == values) return WriteScores(sentence.at("tags"), scores);
  }
  return {kOrtxErrorInvalidArgument, "Features match no reference sentence"};
}

std::unique_ptr<G2PTransformer> English(bool british, POSTagger pos_tagger) {
  std::unique_ptr<G2PTransformer> g2p;
  const auto status = CreateG2PTransformer(british ? "en-GB" : "en-US", Resources(), std::move(pos_tagger), g2p);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return g2p;
}

std::string Phonemes(const G2PTransformer& g2p, std::string_view text) {
  std::string phonemes;
  const auto status = g2p.Phonemize(text, phonemes);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return phonemes;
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
        for (auto c : G2PUtils::FromUtf8(sentence.at(accent).get<std::string>())) {
          const auto symbol = G2PUtils::ToUtf8(std::u32string(1, c));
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
    for (auto c : G2PUtils::FromUtf8(phonemes))
      ids.push_back(vocab_.at(G2PUtils::ToUtf8(std::u32string(1, c))).get<int64_t>());
    ids.push_back(0);
    return ids;
  }

 private:
  std::filesystem::path path_;
  Json vocab_;
};

std::vector<int64_t> TokenIds(const G2PTokenizer& tokenizer, std::string_view text) {
  ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
  const auto status = tokenizer.Compute(text, ids);
  if (!status.IsOk()) throw std::runtime_error(status.ToString());
  return {ids.Data(), ids.Data() + ids.NumberOfElement()};
}

TEST(EnglishG2P, TokenizerExceptionsMatchTheDeployedRules) {
  // spaCy applies a special case to its whole key, yielding exactly the rule's pieces and explicit norms.
  g2p::Unicode unicode(G2PUtils::LoadJson(Resources() / "unicode.json"));
  english::POSTokenizer tokenizer(Resources(), unicode);
  const auto rules = G2PUtils::LoadJson(Resources() / "tokenizer.json").at("rules");
  ASSERT_GT(rules.size(), 1000u);
  for (const auto& rule : rules.items()) {
    SCOPED_TRACE(rule.key());
    const auto tokens = tokenizer.ToTokens(G2PUtils::FromUtf8(rule.key()));
    ASSERT_EQ(tokens.size(), rule.value().size());
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& piece = rule.value()[i];
      EXPECT_EQ(G2PUtils::ToUtf8(tokens[i].text), piece.at("text").get<std::string>());
      if (!piece.at("norm").is_null())
        EXPECT_EQ(G2PUtils::ToUtf8(tokens[i].normalized), piece.at("norm").get<std::string>());
    }
  }
}

TEST(EnglishG2P, ReferenceSentencesMatchFeaturesAndKokoroPhonemes) {
  // The tagger checks that it receives the recorded spaCy features, then returns the recorded tags.
  const Json* reference = nullptr;
  const auto tagger = [&](const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) {
    const auto count = static_cast<int64_t>(reference->at("tags").size());
    EXPECT_EQ(features.Shape(), (std::vector<int64_t>{count, 6, 4}));
    EXPECT_EQ(std::vector<int64_t>(features.Data(), features.Data() + features.NumberOfElement()),
              FeatureValues(*reference));
    return WriteScores(reference->at("tags"), scores);
  };
  for (const bool british : {false, true}) {
    const auto g2p = English(british, tagger);
    for (const auto& sentence : Sentences()) {
      reference = &sentence;
      const auto text = sentence.at("text").get<std::string>();
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + text);
      EXPECT_EQ(Phonemes(*g2p, text), sentence.at(british ? "gb" : "us").get<std::string>());
    }
  }
}

TEST(EnglishG2P, CorrectsMisakiBugs) {
  // Expected strings come from Misaki e820629 with these fixes applied; unmodified Misaki differs on each.
  std::vector<std::string> tags;
  const auto g2p = English(false, [&](const ortc::Tensor<int64_t>&, ortc::Tensor<float>& scores) {
    return WriteScores(Json(tags), scores);
  });
  auto phonemes = [&](const std::string& text, std::vector<std::string> text_tags) {
    tags = std::move(text_tags);
    return Phonemes(*g2p, text);
  };
  // Misaki shifts annotations one token left per preceding whitespace token.
  EXPECT_EQ(phonemes("Say  hello [world](/wˈɜɹlt/).", {"VB", "_SP", "UH", "NN", "."}), "sˈA həlˈO wˈɜɹlt.");
  // Stress must be an integer or ±0.5 without a trailing newline; huge integers saturate instead of failing.
  EXPECT_EQ(phonemes("[the](2\n) cat", {"DT", "NN"}), "ðə kˈæt");
  EXPECT_EQ(phonemes("[the](" + std::string(400, '9') + ") cat", {"DT", "NN"}), "ðˈə kˈæt");
  // Integers of 307 or more digits are read digit by digit, and decimals keep every written digit.
  std::string ones = "wˈʌn";
  for (int i = 1; i < 400; ++i) ones += " wˈʌn";
  EXPECT_EQ(phonemes(std::string(400, '1'), {"CD"}), ones);
  EXPECT_EQ(phonemes("3.14159265358979323846", {"CD"}),
            "θɹˈi pYnt wˈʌn fˈɔɹ wˈʌn fˈIv nˈIn tˈu sˈɪks fˈIv θɹˈi fˈIv ˈAt nˈIn sˈɛvən nˈIn θɹˈi tˈu θɹˈi ˈAt "
            "fˈɔɹ sˈɪks");
  // All-zero cents are still currency.
  EXPECT_EQ(phonemes("$5.000", {"$", "CD"}), "fˈIv dˈɑləɹz");
  // Misaki moves an annotation onto the next word when an earlier spaCy token spans two annotated words.
  EXPECT_EQ(phonemes("[foo](/x/)[bar](/y/) cat", {"NN", "NN"}), "x kˈæt");
}

TEST(EnglishG2P, KeepsTheFirstAnnotationOfASharedToken) {
  // [foo](/x/)[bar](/y/) is one spaCy token; Misaki e820629 keeps x.
  const auto g2p = English(false, [](const ortc::Tensor<int64_t>&, ortc::Tensor<float>& scores) {
    return WriteScores(Json(std::vector<std::string>{"NN"}), scores);
  });
  EXPECT_EQ(Phonemes(*g2p, "[foo](/x/)[bar](/y/)"), "x");
}

TEST(EnglishG2P, BoundsTheWorkOfLongUnspacedOrAnnotatedText) {
  auto tag = std::string("NN");
  const auto g2p = English(false, [&](const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) {
    return WriteScores(Json(std::vector<std::string>(static_cast<size_t>(features.Shape()[0]), tag)), scores);
  });
  const auto repeat = [](std::string_view unit, size_t count) {
    std::string text;
    for (size_t i = 0; i < count; ++i) text += unit;
    return text;
  };
  std::string phonemes;
  // Compound lookups grow with the cube of the piece count: 600 bytes of this took 2 seconds, and 12 KB would take
  // hours. An ordinary long compound stays far within the budget.
  EXPECT_EQ(g2p->Phonemize(repeat("zzyzx_", 2000), phonemes).Code(), kOrtxErrorOutOfRange);
  EXPECT_TRUE(
      g2p->Phonemize("https://www.example.com/some/long-path/to/a_page-name.html?query=value&id=123", phonemes).IsOk());
  // These were quadratic: each annotation scanned every token, folding an annotated span rebuilt its text for every
  // token, and an unclosed link rescanned the text from every '['.
  EXPECT_EQ(Phonemes(*g2p, repeat("[a](/b/) ", 20000)), repeat("b ", 19999) + "b");
  EXPECT_EQ(Phonemes(*g2p, "[" + repeat("a ", 20000) + "](/x/)"), "x");
  tag = "-LRB-";
  EXPECT_EQ(Phonemes(*g2p, repeat("[", 50000) + "])"), std::string(50002, '('));
  tag = "NN";
  // Normalization is counted: U+FDFA becomes 18 code points, so the same 100-piece compound that passes with U+00A7
  // (about a third of the budget) fails with U+FDFA.
  EXPECT_TRUE(g2p->Phonemize(repeat("\xc2\xa7_", 50), phonemes).IsOk());
  EXPECT_EQ(g2p->Phonemize(repeat("\xef\xb7\xba_", 50), phonemes).Code(), kOrtxErrorOutOfRange);
  // A #flags# annotation keeps only &, a, and n, so other letters are ignored, and a long flag string over many tokens
  // isn't copied to each of them.
  EXPECT_EQ(Phonemes(*g2p, "[1001](#q&q#)"), Phonemes(*g2p, "[1001](#&#)"));
  EXPECT_NE(Phonemes(*g2p, "[1001](#&#)"), Phonemes(*g2p, "1001"));
  EXPECT_EQ(Phonemes(*g2p, "[" + repeat("1 ", 20000) + "](#" + std::string(100000, 'q') + "&#)"),
            repeat("wˈʌn ", 19999) + "wˈʌn");
}

TEST(EnglishG2P, ClassifiesCharactersAddedAfterUnicode15WithUnicode17) {
  // U+2EBF0 (CJK Extension I) was added in Unicode 15.1. PCRE2's Unicode 17 tables make it a letter, so this URL scheme
  // matches and the URL stays one token. spaCy's Python 3.12 data (Unicode 15.0) leaves it unassigned, so spaCy does
  // not match the URL and splits it, which also changes the tagger features.
  g2p::Unicode unicode(G2PUtils::LoadJson(Resources() / "unicode.json"));
  english::POSTokenizer tokenizer(Resources(), unicode);
  const std::u32string url = U"x\U0002EBF0://example.com";
  const auto tokens = tokenizer.ToTokens(url);
  ASSERT_EQ(tokens.size(), 1u);
  EXPECT_EQ(tokens[0].text, url);
}

TEST(EnglishG2P, SplitsLongAffixRunsLikeSpacy) {
  // spaCy 3.8.5 tokens for affix runs longer than the suffix search window. The first took minutes when every
  // stripped suffix rescanned the whole span.
  g2p::Unicode unicode(G2PUtils::LoadJson(Resources() / "unicode.json"));
  english::POSTokenizer tokenizer(Resources(), unicode);
  auto texts = [&](const std::string& text) {
    std::vector<std::string> result;
    for (const auto& token : tokenizer.ToTokens(G2PUtils::FromUtf8(text)))
      result.push_back(G2PUtils::ToUtf8(token.text));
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

TEST(EnglishG2P, ReportsInvalidInputAsStatusWithoutThrowing) {
  // Like the other tokenizers, bad input returns an OrtxStatus; exceptions are reserved for corrupt resources and
  // internal failures, so these errors do not depend on exception support.
  const auto& hello = Sentence("Hello, world!");
  const auto count = static_cast<int64_t>(hello.at("tags").size());
  std::function<void(ortc::Tensor<float>&)> respond;
  bool called = false;
  const auto g2p = English(false, [&](const ortc::Tensor<int64_t>&, ortc::Tensor<float>& scores) {
    called = true;
    respond(scores);
    return OrtxStatus{};
  });
  std::string phonemes;
  OrtxStatus status;
  EXPECT_NO_THROW(status = g2p->Phonemize(std::string(1000001, 'a'), phonemes));
  EXPECT_EQ(status.Code(), kOrtxErrorOutOfRange);
  EXPECT_FALSE(called);

  // The tagger returns no scores, the wrong shape, or non-finite scores.
  const std::vector<std::function<void(ortc::Tensor<float>&)>> invalid{
      [](ortc::Tensor<float>&) {},
      [&](ortc::Tensor<float>& scores) { std::fill_n(scores.Allocate({count, 49}), count * 49, 0.0f); },
      [&](ortc::Tensor<float>& scores) {
        std::fill_n(scores.Allocate({count, 50}), count * 50, std::numeric_limits<float>::quiet_NaN());
      }};
  for (const auto& scores : invalid) {
    respond = scores;
    EXPECT_NO_THROW(status = g2p->Phonemize(hello.at("text").get<std::string>(), phonemes));
    EXPECT_EQ(status.Code(), kOrtxErrorInvalidArgument);
    EXPECT_TRUE(phonemes.empty());
  }
}

TEST(G2PTokenizer, MapsReferencePhonemesThroughTheVocabulary) {
  const Config config;
  G2PTokenizer tokenizer;
  const auto status = tokenizer.Init("en-US", Resources(), config.Path(), ReferenceTagger);
  ASSERT_TRUE(status.IsOk()) << status.ToString();
  for (const auto& sentence : Sentences()) {
    SCOPED_TRACE(sentence.at("text").get<std::string>());
    EXPECT_EQ(TokenIds(tokenizer, sentence.at("text").get<std::string>()),
              config.Ids(sentence.at("us").get<std::string>()));
  }
}

TEST(G2PTokenizer, InitValidatesInputsAndKeepsThePreviousInitialization) {
  const Config config;
  const auto& apple = Sentence("The apple and the banana.");
  const auto text = apple.at("text").get<std::string>();
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("EN-gb", Resources(), config.Path(), ReferenceTagger).IsOk());
  const auto british = TokenIds(tokenizer, text);
  EXPECT_EQ(british, config.Ids(apple.at("gb").get<std::string>()));
  for (const auto* locale : {"", "en", "ja-JP", "en_US"}) {
    EXPECT_EQ(tokenizer.Init(locale, Resources(), config.Path(), ReferenceTagger).Code(), kOrtxErrorNotImplemented);
  }
  EXPECT_EQ(tokenizer.Init("en-US", Resources(), config.Path()).Code(), kOrtxErrorInvalidArgument);
  EXPECT_EQ(tokenizer.Init("en-US", Resources(), config.Path().string() + ".missing", ReferenceTagger).Code(),
            kOrtxErrorInvalidFile);
  EXPECT_EQ(tokenizer.Init("en-US", Resources() / "missing", config.Path(), ReferenceTagger).Code(),
            kOrtxErrorInvalidFile);
  EXPECT_EQ(TokenIds(tokenizer, text), british);
}

TEST(G2PTokenizer, ConcurrentRequestsShareTheTagger) {
  const Config config;
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer.Init("en-US", Resources(), config.Path(), ReferenceTagger).IsOk());
  const auto& apple = Sentence("The apple and the banana.");
  const auto& hello = Sentence("Hello, world!");
  auto first = std::async(std::launch::async, [&] { return TokenIds(tokenizer, apple.at("text").get<std::string>()); });
  auto second =
      std::async(std::launch::async, [&] { return TokenIds(tokenizer, hello.at("text").get<std::string>()); });
  EXPECT_EQ(first.get(), config.Ids(apple.at("us").get<std::string>()));
  EXPECT_EQ(second.get(), config.Ids(hello.at("us").get<std::string>()));
}

TEST(G2PTokenizer, RejectsInvalidTextTaggerResultsAndOutputs) {
  const Config config;
  const auto& apple = Sentence("The apple and the banana.");
  const auto text = apple.at("text").get<std::string>();
  const auto count = static_cast<int64_t>(apple.at("tags").size());
  POSTagger respond = ReferenceTagger;
  size_t calls = 0;
  G2PTokenizer tokenizer;
  ASSERT_TRUE(tokenizer
                  .Init("en-US", Resources(), config.Path(),
                        [&](const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) {
                          ++calls;
                          return respond(features, scores);
                        })
                  .IsOk());
  auto reject = [&](const std::string& input, extError_t code) {
    ortc::Tensor<int64_t> ids(&CppAllocator::Instance());
    const auto status = tokenizer.Compute(input, ids);
    EXPECT_EQ(status.Code(), code);
    EXPECT_STRNE(status.Message(), "");
    EXPECT_FALSE(ids);
    return status;
  };

  // The tagger returns no scores, the wrong shape, or non-finite scores.
  respond = [](const ortc::Tensor<int64_t>&, ortc::Tensor<float>&) { return OrtxStatus{}; };
  reject(text, kOrtxErrorInvalidArgument);
  const std::vector<std::pair<std::vector<int64_t>, float>> invalid{
      {{count, 49}, 0.0f},
      {{count + 1, 50}, 0.0f},
      {{1, count, 50}, 0.0f},
      {{count, 50}, std::numeric_limits<float>::quiet_NaN()},
      {{count, 50}, std::numeric_limits<float>::infinity()}};
  for (const auto& scores : invalid) {
    respond = [&scores](const ortc::Tensor<int64_t>&, ortc::Tensor<float>& output) {
      auto* data = output.Allocate(scores.first);
      std::fill(data, data + output.NumberOfElement(), scores.second);
      return OrtxStatus{};
    };
    reject(text, kOrtxErrorInvalidArgument);
  }

  // The tagger's own errors, returned or thrown, come back from Compute.
  respond = [](const ortc::Tensor<int64_t>&, ortc::Tensor<float>&) {
    return OrtxStatus{kOrtxErrorInvalidFile, "tagger failed"};
  };
  EXPECT_STREQ(reject(text, kOrtxErrorInvalidFile).Message(), "tagger failed");
  respond = [](const ortc::Tensor<int64_t>&, ortc::Tensor<float>&) -> OrtxStatus {
    throw std::runtime_error("tagger threw");
  };
  EXPECT_STREQ(reject(text, kOrtxErrorInternal).Message(), "tagger threw");

  // Bad outputs and text, and empty text, never reach the tagger.
  respond = ReferenceTagger;
  const auto before = calls;
  ortc::Tensor<int64_t> allocated(&CppAllocator::Instance());
  allocated.Allocate({1});
  EXPECT_EQ(tokenizer.Compute(text, allocated).Code(), kOrtxErrorInvalidArgument);
  reject(std::string("\xc0\xaf", 2), kOrtxErrorInvalidArgument);
  EXPECT_EQ(TokenIds(tokenizer, ""), (std::vector<int64_t>{0, 0}));
  EXPECT_EQ(calls, before);

  respond = [](const ortc::Tensor<int64_t>& features, ortc::Tensor<float>& scores) {
    return WriteScores(Json(std::vector<std::string>(static_cast<size_t>(features.Shape()[0]), ".")), scores);
  };
  reject(std::string(511, '!'), kOrtxErrorOutOfRange);
  respond = ReferenceTagger;
  EXPECT_EQ(TokenIds(tokenizer, text), config.Ids(apple.at("us").get<std::string>()));
}

}  // namespace
