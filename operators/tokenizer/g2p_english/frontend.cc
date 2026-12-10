// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// spaCy/Thinc-compatible tokenization and feature extraction (MIT).

#include "frontend.h"

#include <array>
#include <stdexcept>

namespace ort_extensions::english_g2p {
namespace {

uint64_t HashBytes(std::string_view input) {
  constexpr uint64_t m = 0xc6a4a7935bd1e995ULL;
  uint64_t h = 1 ^ (static_cast<uint64_t>(input.size()) * m);
  size_t offset = 0;
  while (offset + 8 <= input.size()) {
    uint64_t k = 0;
    for (unsigned shift = 0; shift < 8; ++shift) {
      k |= static_cast<uint64_t>(static_cast<uint8_t>(input[offset + shift])) << (8 * shift);
    }
    k *= m;
    k ^= k >> 47;
    k *= m;
    h = (h ^ k) * m;
    offset += 8;
  }
  if (offset != input.size()) {
    for (unsigned shift = 0; offset + shift < input.size(); ++shift) {
      h ^= static_cast<uint64_t>(static_cast<uint8_t>(input[offset + shift])) << (8 * shift);
    }
    h *= m;
  }
  h ^= h >> 47;
  h *= m;
  return h ^ (h >> 47);
}
uint64_t Mix(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  return h ^ (h >> 33);
}
std::array<uint32_t, 4> HashFeature(uint64_t input, uint32_t seed) {
  // Thinc calls this MurmurHash3_x86_128_uint64, but uses the 64-bit mixing constants.
  uint64_t a = input * 0x87c37b91114253d5ULL;
  a = (a << 31) | (a >> 33);
  a = (a * 0x4cf5ad432745937fULL) ^ seed ^ 8;
  uint64_t b = seed ^ 8;
  a += b;
  b += a;
  a = Mix(a);
  b = Mix(b);
  a += b;
  b += a;
  return {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b),
          static_cast<uint32_t>(b >> 32)};
}
Ort::SessionOptions ModelOptions() {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  return options;
}
void CheckModel(const Ort::Session& model, bool input, size_t index, const char* name, ONNXTensorElementDataType type,
                const std::vector<int64_t>& expected) {
  Ort::AllocatorWithDefaultOptions allocator;
  const auto actual_name =
      input ? model.GetInputNameAllocated(index, allocator) : model.GetOutputNameAllocated(index, allocator);
  const auto info = input ? model.GetInputTypeInfo(index) : model.GetOutputTypeInfo(index);
  const auto tensor = info.GetTensorTypeAndShapeInfo();
  const auto shape = tensor.GetShape();
  bool compatible = shape.size() == expected.size();
  for (size_t i = 0; compatible && i < shape.size(); ++i) {
    compatible = expected[i] < 0 || shape[i] < 0 || shape[i] == expected[i];
  }
  if (std::string(actual_name.get()) != name || tensor.GetElementType() != type || !compatible) {
    throw std::invalid_argument(std::string("English G2P: incompatible model tensor ") + name);
  }
}
Text WordShape(View text, const Unicode& unicode) {
  if (text.size() >= 100) return U"LONG";
  Text result;
  char32_t previous = 0;
  unsigned repeated = 0;
  for (auto c : text) {
    const auto symbol = unicode.Alpha(c) ? (unicode.Uppercase(c) ? U'X' : U'x') : unicode.Digit(c) ? U'd' : c;
    repeated = symbol == previous ? repeated + 1 : 0;
    if (repeated < 4) result += symbol;
    previous = symbol;
  }
  return result;
}

}  // namespace

Frontend::Frontend(const std::filesystem::path& directory, const Unicode& unicode)
    : unicode_(unicode),
      config_(LoadJson(directory / "tokenizer.json")),
      prefix_(config_.at("prefix")),
      suffix_(config_.at("suffix")),
      infix_(config_.at("infix")),
      url_(config_.at("url")) {
  if (config_.at("embeddings").size() != 6 || config_.at("labels").size() != 50) {
    throw std::invalid_argument("English G2P: incompatible tagger configuration");
  }
  const std::array<uint32_t, 6> rows{5000, 1000, 2500, 2500, 50, 50};
  for (size_t i = 0; i < rows.size(); ++i) {
    if (config_.at("embeddings")[i].at("rows") != rows[i] || config_.at("embeddings")[i].at("seed") != 8 + i) {
      throw std::invalid_argument("English G2P: invalid hash-embedding parameters");
    }
  }
  auto options = ModelOptions();
  tagger_ = Ort::Session(environment_, (directory / "tagger.onnx").c_str(), options);
  if (tagger_.GetInputCount() != 1 || tagger_.GetOutputCount() != 1) {
    throw std::invalid_argument("English G2P: incompatible POS model");
  }
  CheckModel(tagger_, true, 0, "features", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {-1, 6, 4});
  CheckModel(tagger_, false, 0, "scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 50});
  for (const auto& entry : config_.at("rules").items()) {
    auto split = Tokenize(FromUtf8(entry.key()), false);
    if (split.empty()) continue;
    Exception rule;
    rule.key = entry.key();
    for (const auto& token : split) rule.pattern.push_back(token.text);
    exceptions_[rule.pattern.front()].push_back(std::move(rule));
  }
}

void Frontend::Emit(std::vector<LexicalToken>& tokens, View text, const Json* rule) const {
  const auto bytes = ToUtf8(text);
  Text norm = unicode_.Lower(text);
  const auto found = config_.at("norms").find(std::to_string(HashBytes(bytes)));
  if (found != config_.at("norms").end()) norm = FromUtf8(found->get<std::string>());
  if (rule && !rule->at("norm").is_null()) norm = FromUtf8(rule->at("norm").get<std::string>());
  tokens.push_back({Text(text), std::move(norm), {}, {}});
}

void Frontend::Segment(std::vector<LexicalToken>& tokens, std::string span, bool special_cases) const {
  const auto& rules = config_.at("rules");
  std::vector<std::string> prefixes, suffixes;
  while (!span.empty() && !(special_cases && rules.contains(span))) {
    const auto prefix = prefix_.Find(span);
    const size_t left = prefix && prefix->begin == 0 ? prefix->end : 0;
    if (left && left < span.size() && special_cases && rules.contains(span.substr(left))) {
      prefixes.push_back(span.substr(0, left));
      span.erase(0, left);
      break;
    }
    const auto suffix = suffix_.Find(std::string_view(span).substr(left));
    const size_t right = suffix && suffix->end == span.size() - left ? suffix->end - suffix->begin : 0;
    if (right && right < span.size() && special_cases && rules.contains(span.substr(0, span.size() - right))) {
      suffixes.push_back(span.substr(span.size() - right));
      span.resize(span.size() - right);
      break;
    }
    if (!left && !right) break;
    if (left) prefixes.push_back(span.substr(0, left));
    if (right) suffixes.push_back(span.substr(span.size() - right));
    span = span.substr(left, span.size() - left - right);
  }
  for (const auto& prefix : prefixes) Emit(tokens, FromUtf8(prefix));
  if (!span.empty()) {
    const auto url = url_.Find(span);
    if (special_cases && rules.contains(span)) {
      for (const auto& token : rules.at(span)) Emit(tokens, FromUtf8(token.at("text").get<std::string>()), &token);
    } else if (url && url->begin == 0) {
      Emit(tokens, FromUtf8(span));
    } else {
      size_t start = 0;
      for (const auto& match : infix_.All(span)) {
        if (match.begin == 0) continue;
        if (match.begin > start) Emit(tokens, FromUtf8(std::string_view(span).substr(start, match.begin - start)));
        if (match.end > match.begin)
          Emit(tokens, FromUtf8(std::string_view(span).substr(match.begin, match.end - match.begin)));
        start = match.end;
      }
      if (start < span.size()) Emit(tokens, FromUtf8(std::string_view(span).substr(start)));
    }
  }
  for (auto i = suffixes.rbegin(); i != suffixes.rend(); ++i) Emit(tokens, FromUtf8(*i));
}

std::vector<LexicalToken> Frontend::Tokenize(View text, bool special_cases) const {
  std::vector<LexicalToken> tokens;
  size_t offset = 0;
  while (offset < text.size()) {
    size_t start = offset++;
    const bool space = unicode_.Space(text[start]);
    while (offset < text.size() && unicode_.Space(text[offset]) == space) ++offset;
    if (space && start && text[start] == U' ' && !tokens.empty()) {
      tokens.back().whitespace = U" ";
      ++start;
    }
    if (offset > start) Segment(tokens, ToUtf8(text.substr(start, offset - start)), special_cases);
  }
  return tokens;
}

void Frontend::Retokenize(std::vector<LexicalToken>& tokens) const {
  struct Match {
    size_t begin, end;
  };
  std::vector<Match> matches;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto found = exceptions_.find(tokens[i].text);
    if (found == exceptions_.end()) continue;
    for (const auto& rule : found->second) {
      if (rule.pattern.size() > tokens.size() - i) continue;
      size_t j = 0;
      while (j < rule.pattern.size() && rule.pattern[j] == tokens[i + j].text) ++j;
      if (j == rule.pattern.size()) matches.push_back({i, i + j});
    }
  }
  std::stable_sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
    return a.end - a.begin != b.end - b.begin ? a.end - a.begin > b.end - b.begin : a.begin < b.begin;
  });
  std::vector<bool> occupied(tokens.size(), false);
  std::unordered_map<size_t, size_t> selected;
  for (const auto& match : matches) {
    if (!occupied[match.begin] && !occupied[match.end - 1]) selected.emplace(match.begin, match.end);
    std::fill(occupied.begin() + match.begin, occupied.begin() + match.end, true);
  }
  std::vector<LexicalToken> result;
  for (size_t i = 0; i < tokens.size();) {
    const auto found = selected.find(i);
    if (found == selected.end()) {
      result.push_back(std::move(tokens[i++]));
      continue;
    }
    const auto end = found->second;
    Text text;
    for (size_t j = i; j < end; ++j) text += tokens[j].text + (j + 1 < end ? tokens[j].whitespace : U"");
    const auto rule = config_.at("rules").find(ToUtf8(text));
    if (rule == config_.at("rules").end()) {
      while (i < end) result.push_back(std::move(tokens[i++]));
      continue;
    }
    size_t cursor = 0;
    for (const auto& item : *rule) {
      const auto part = FromUtf8(item.at("text").get<std::string>());
      Emit(result, part, &item);
      cursor += part.size();
      if (cursor < text.size() && text[cursor] == U' ') {
        result.back().whitespace = U" ";
        ++cursor;
      }
    }
    result.back().whitespace = tokens[end - 1].whitespace;
    i = end;
  }
  tokens = std::move(result);
}

uint64_t Frontend::StringId(View value) const {
  if (value.empty()) return 0;
  const auto bytes = ToUtf8(value);
  const auto reserved = config_.at("symbols").find(bytes);
  return reserved == config_.at("symbols").end() ? HashBytes(bytes) : reserved->get<uint64_t>();
}

std::vector<int64_t> Frontend::Features(const std::vector<LexicalToken>& tokens) const {
  std::vector<int64_t> result;
  result.reserve(tokens.size() * 24);
  for (const auto& token : tokens) {
    if (token.text.empty()) throw std::runtime_error("English G2P: empty lexical token");
    const std::array<uint64_t, 6> features{
        StringId(token.normalized),
        StringId(View(token.text).substr(0, 1)),
        StringId(View(token.text).substr(token.text.size() > 3 ? token.text.size() - 3 : 0)),
        StringId(WordShape(token.text, unicode_)),
        static_cast<uint64_t>(!token.whitespace.empty()),
        static_cast<uint64_t>(
            std::all_of(token.text.begin(), token.text.end(), [&](auto c) { return unicode_.Space(c); }))};
    for (size_t i = 0; i < features.size(); ++i) {
      const auto& embedding = config_.at("embeddings")[i];
      for (auto hash : HashFeature(features[i], embedding.at("seed").get<uint32_t>())) {
        result.push_back(hash % embedding.at("rows").get<uint32_t>());
      }
    }
  }
  return result;
}

std::vector<LexicalToken> Frontend::Analyze(View text) const {
  auto tokens = Tokenize(text, true);
  Retokenize(tokens);
  if (tokens.empty()) return tokens;
  auto features = Features(tokens);
  const std::array<int64_t, 3> shape{static_cast<int64_t>(tokens.size()), 6, 4};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<int64_t>(memory, features.data(), features.size(), shape.data(), shape.size());
  const char* inputs[] = {"features"};
  const char* outputs[] = {"scores"};
  auto predictions = tagger_.Run(Ort::RunOptions{}, inputs, &tensor, 1, outputs, 1);
  const auto labels = config_.at("labels").get<std::vector<std::string>>();
  if (predictions[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{shape[0], 50}) {
    throw std::runtime_error("English G2P: incorrect tagger output shape");
  }
  const float* scores = predictions[0].GetTensorData<float>();
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto* begin = scores + 50 * i;
    tokens[i].tag = FromUtf8(labels.at(static_cast<size_t>(std::max_element(begin, begin + 50) - begin)));
  }
  return tokens;
}

NeuralFallback::NeuralFallback(const std::filesystem::path& directory, bool british) {
  const std::string dialect = british ? "gb" : "us";
  config_ = LoadJson(directory / (dialect + ".fallback.json"));
  if (config_.at("position_limit") != 64 || config_.at("decoder_limit") != 21 || config_.at("start") != 1 ||
      config_.at("end") != 2 || config_.at("forced_end") != 2) {
    throw std::invalid_argument("English G2P: incompatible neural fallback settings");
  }
  const auto alphabet = FromUtf8(config_.at("graphemes").get<std::string>());
  for (size_t i = 0; i < alphabet.size(); ++i) characters_[alphabet[i]] = static_cast<int64_t>(i);
  alphabet_ = FromUtf8(config_.at("phonemes").get<std::string>());
  auto options = ModelOptions();
  encoder_ = Ort::Session(environment_, (directory / (dialect + ".encoder.onnx")).c_str(), options);
  decoder_ = Ort::Session(environment_, (directory / (dialect + ".decoder.onnx")).c_str(), options);
  if (encoder_.GetInputCount() != 1 || encoder_.GetOutputCount() != 1 || decoder_.GetInputCount() != 2 ||
      decoder_.GetOutputCount() != 1) {
    throw std::invalid_argument("English G2P: incompatible fallback model signature");
  }
  CheckModel(encoder_, true, 0, "input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, -1});
  CheckModel(encoder_, false, 0, "encoder_state", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, 128});
  CheckModel(decoder_, true, 0, "input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, -1});
  CheckModel(decoder_, true, 1, "encoder_state", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, 128});
  CheckModel(decoder_, false, 0, "logits", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, 63});
}

Text NeuralFallback::Pronounce(View word) const {
  if (word.size() + 2 > 64)
    throw std::out_of_range("English G2P: unknown word exceeds the fallback's 64-position limit");
  std::vector<int64_t> input{1};
  for (auto c : word) {
    const auto found = characters_.find(c);
    input.push_back(found == characters_.end() ? 3 : found->second);
  }
  input.push_back(2);
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 2> shape{1, static_cast<int64_t>(input.size())};
  auto tensor = Ort::Value::CreateTensor<int64_t>(memory, input.data(), input.size(), shape.data(), shape.size());
  const char* encoder_inputs[] = {"input_ids"};
  const char* encoder_outputs[] = {"encoder_state"};
  auto hidden = encoder_.Run(Ort::RunOptions{}, encoder_inputs, &tensor, 1, encoder_outputs, 1);
  const auto hidden_shape = hidden[0].GetTensorTypeAndShapeInfo().GetShape();
  if (hidden_shape != std::vector<int64_t>{1, shape[1], 128})
    throw std::runtime_error("English G2P: invalid encoder result");
  std::vector<int64_t> prefix{1};
  Text result;
  while (prefix.size() < 21) {
    shape[1] = static_cast<int64_t>(prefix.size());
    std::array<Ort::Value, 2> tensors{
        Ort::Value::CreateTensor<int64_t>(memory, prefix.data(), prefix.size(), shape.data(), shape.size()),
        Ort::Value::CreateTensor<float>(memory, hidden[0].GetTensorMutableData<float>(),
                                        hidden[0].GetTensorTypeAndShapeInfo().GetElementCount(), hidden_shape.data(),
                                        hidden_shape.size())};
    const char* names[] = {"input_ids", "encoder_state"};
    const char* outputs[] = {"logits"};
    auto prediction = decoder_.Run(Ort::RunOptions{}, names, tensors.data(), tensors.size(), outputs, 1);
    if (prediction[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, shape[1], 63}) {
      throw std::runtime_error("English G2P: invalid decoder result");
    }
    const auto* logits = prediction[0].GetTensorData<float>() + (prefix.size() - 1) * 63;
    const auto next =
        prefix.size() == 20 ? int64_t{2} : static_cast<int64_t>(std::max_element(logits, logits + 63) - logits);
    prefix.push_back(next);
    if (next == 2) break;
    if (next > 3 && static_cast<size_t>(next) < alphabet_.size()) result += alphabet_[static_cast<size_t>(next)];
  }
  return result;
}

}  // namespace ort_extensions::english_g2p
