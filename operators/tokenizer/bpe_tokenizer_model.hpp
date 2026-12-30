// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "ocos.h"
#include "narrow.h"
#include "ustring.h"
#include "string_utils.h"
#include "string_tensor.h"

#include <atomic>
#include <bitset>
#include <set>
#include <list>
#include <vector>
#include <memory>
#include <unordered_map>
#include <iostream>
#include <utility>
#include <charconv>
#include <limits>

#include "nlohmann/json.hpp"
#include "bpe_utils.hpp"
#include "trietree.hpp"
#include "tokenizer_common.h"

#define ORTX_JSON_RETURN_IF_NULL(node_iter, name, var) \
  auto var = (node_iter)->find(name);                  \
  if (var == (node_iter)->end() || var->is_null()) {   \
    return {};                                         \
  }

namespace ort_extensions {

class BpeModel {
  using json = nlohmann::json;
  const std::array<const char*, 12> kPreTokenizerType = {
      "BertPreTokenizer", "ByteLevel",       "CharDelimiterSplit", "Digits", "Metaspace",
      "PreTokenizer",     "Punctuation",     "Sequence",           "Split",  "UnicodeScripts",
      "Whitespace",       "WhitespaceSplit",
  };

 public:
  BpeModel()
      : pre_tokenizer_types_(kPreTokenizerType.begin(), kPreTokenizerType.end()) {};

  static void UpdateSpmByteToken(std::unordered_map<std::string, uint32_t>& vocab_map) {
    static const char* hex = "0123456789ABCDEF";
    for (char32_t ch = 0; ch < 256; ++ch) {
      std::string tok(1, ort_extensions::narrow<unsigned char>(ch));
      if (vocab_map.find(tok) != vocab_map.end()) {
        continue;
      }

      const char buf[7] = {'<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0};
      auto it = vocab_map.find(buf);
      if (it != vocab_map.end()) {
        vocab_map[tok] = it->second;
      }
    }
  }

  OrtxStatus LoadPreTokenizer(const json& bpe_model) {
    auto root_node = &bpe_model;
    ORTX_JSON_RETURN_IF_NULL(root_node, "pre_tokenizer", node_pre_tokenizer);
    auto iter_type = node_pre_tokenizer->find("type");
    if (iter_type != node_pre_tokenizer->end() && !iter_type->is_null()) {
      auto pre_token_type = iter_type->get<std::string>();
      if (pre_tokenizer_types_.count(pre_token_type) == 0) {
        return {kOrtxErrorNotImplemented, std::string("Unsupported pretokenizer type!") + pre_token_type};
      }

      if (pre_token_type == "Metaspace") {
        // older files have only add_prefix_space
        prepend_scheme_ = node_pre_tokenizer->value(
            "prepend_scheme", node_pre_tokenizer->value("add_prefix_space", true) ? "always" : "never");
        metaspace_split_ = node_pre_tokenizer->value("split", true);
      }

      // Handle top-level Split pre-tokenizer (not nested in a Sequence/pretokenizers array).
      // E.g., chatglm3 has: {"type": "Split", "pattern": {"String": "<!dummy-prefix!>"}}
      // A Split on a literal String that never appears in normal text is effectively a no-op.
      if (pre_token_type == "Split") {
        auto iter_pattern = node_pre_tokenizer->find("pattern");
        if (iter_pattern != node_pre_tokenizer->end()) {
          auto iter_regex = iter_pattern->find("Regex");
          if (iter_regex != iter_pattern->end() && !iter_regex->is_null()) {
            // Split with a Regex pattern — use it as the pre-tokenizer regex
            pre_tokenizer_regex_ = iter_regex->get<std::string>();
            bpe::PreTokenizerWithRegEx pre_tokenizer;
            auto status = pre_tokenizer.Compile(pre_tokenizer_regex_);
            if (!status.IsOk()) {
              return status;
            }
          } else {
            // Split with a String pattern (no-op for tokenization — never matches normal text)
            no_op_pretokenizer_ = true;
          }
        }
        return {};
      }
    }

    ORTX_JSON_RETURN_IF_NULL(node_pre_tokenizer, "pretokenizers", iter_node_list);

    for (const auto& node : *iter_node_list) {
      ORTX_JSON_RETURN_IF_NULL(&node, "type", iter_type);
      auto pre_type = iter_type->get<std::string>();
      if (pre_type == "Split") {
        ORTX_JSON_RETURN_IF_NULL(&node, "pattern", iter_pattern);
        ORTX_JSON_RETURN_IF_NULL(iter_pattern, "Regex", regex_str);
        auto regex = NormalizeJsonRegexEscapes(regex_str->get<std::string>());
        bpe::PreTokenizerWithRegEx pre_tokenizer;
        auto status = pre_tokenizer.Compile(regex);
        if (!status.IsOk()) {
          return status;
        }
        sequence_steps_.push_back({std::move(regex)});
      } else {
        if (pre_tokenizer_types_.count(pre_type) == 0) {
          return {kOrtxErrorNotImplemented, "Unsupported pretokenizer type!"};
        }
      }
    }

    return {};
  }

  OrtxStatus Load(std::istream& vocab_stream, std::istream& merges_stream, const char* unk_token,
                  const char* special_tokens, bool spm_converted) {
    nlohmann::json tok_json;
    vocab_stream >> tok_json;
    tok_json.get_to(vocab_map_);

    auto it = vocab_map_.find(unk_token);
    if (it != vocab_map_.end()) {
      unk_id_ = it->second;
    } else {
      auto id = ort_extensions::narrow<uint32_t>(vocab_map_.size());
      vocab_map_[unk_token] = id;
      unk_id_ = id;
    }

    if (spm_converted) {
      UpdateSpmByteToken(vocab_map_);
    }

    // "\r" can also be a part of a merge, so remove it only if most lines end with "\r\n"
    std::string line;
    size_t lines = 0, crlf_lines = 0;
    while (std::getline(merges_stream, line) && !merges_stream.eof()) {
      ++lines;
      if (!line.empty() && line.back() == '\r') ++crlf_lines;
    }
    const bool crlf = crlf_lines * 2 > lines;
    merges_stream.clear();
    merges_stream.seekg(0);

    uint32_t index = 0;
    while (std::getline(merges_stream, line)) {
      if (crlf && !merges_stream.eof() && !line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line == "\r") continue;
      if ((line[0] == '#') && (index == 0)) continue;
      auto pos = line.find(' ');
      if (pos == std::string::npos) {
        return {
            kOrtxErrorCorruptData,
            "Cannot know how to parse line: " + line,
        };
      }
      std::string w1 = line.substr(0, pos);
      std::string w2 = line.substr(pos + 1);
      int token_length = ort_extensions::narrow<int>(w1.length() + w2.length());
      if (w2.find("</w>") != std::string::npos || w1.find("</w>") != std::string::npos) {
        token_length -= 4;
      }
      auto iw1 = GetTokenId(w1);
      auto iw2 = GetTokenId(w2);
      auto iww = GetTokenId(w1 + w2);
      BpeNode value{iww, index++, token_length};
      bpe_rank_[GetRankKey(iw1, iw2)] = value;
    }

    if (special_tokens != nullptr) {
      std::istringstream istrea(special_tokens);

      while (istrea >> line) {
        if (line.empty()) continue;
        line.erase(std::remove(line.begin(), line.end(), '\r'), line.end());
        ustring line_32(line);
        auto id = ort_extensions::narrow<uint32_t>(vocab_map_.size());
        if (auto nestedIt = vocab_map_.find(line); nestedIt != vocab_map_.end()) {
          id = nestedIt->second;
        } else {
          vocab_map_[line] = id;
        }
        ORTX_RETURN_IF_ERROR(special_tokens_.Add(std::move(line_32), id));
        added_and_special_token_ids_.insert(id);
      }
    }

    id2token_map_.resize(vocab_map_.size());
    for (const auto& [t, i] : vocab_map_) {
      if (i > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) {
        continue;  // safe purpose.
      }
      if (i >= id2token_map_.size()) {
        id2token_map_.resize(static_cast<size_t>(i) + 1);
      }
      id2token_map_[i] = t;
    }

    return {};
  }

  OrtxStatus Load(const json& bpe_model, const json& tok_json, const char* /* special_tokens */, bool spm_converted) {
    ORTX_RETURN_IF_ERROR(LoadPreTokenizer(tok_json));

    const json& vocab_json = bpe_model["vocab"];
    const json& merges_json = bpe_model["merges"];
    vocab_json.get_to(vocab_map_);
    auto it = bpe_model.find("unk_token");
    if (it != bpe_model.end() && it->is_string()) {
      auto ukt = it->get<std::string>();
      auto it_word = vocab_map_.find(ukt);
      if (it_word != vocab_map_.end()) {
        unk_id_ = it_word->second;
      }
    }

    it = bpe_model.find("end_of_word_suffix");
    if (it != bpe_model.end() && it->is_string()) {
      end_of_word_suffix_ = it->get<std::string>();
    }

    if (spm_converted) {
      UpdateSpmByteToken(vocab_map_);
    }

    uint32_t index = 0;
    auto merge_item = merges_json.begin();
    while (merge_item != merges_json.end()) {
      std::string w1, w2;
      if (merge_item->is_string()) {
        std::string line = merge_item.value();
        if (line.empty()) continue;
        if ((line[0] == '#') && (index == 0)) continue;
        auto pos = line.find(' ');
        if (pos == std::string::npos) {
          return {
              kOrtxErrorCorruptData,
              "Cannot know how to parse line: " + line,
          };
        }
        w1 = line.substr(0, pos);
        w2 = line.substr(pos + 1);
      } else if (merge_item->is_array()) {
        w1 = merge_item->at(0).get<std::string>();
        w2 = merge_item->at(1).get<std::string>();
      } else {
        return {kOrtxErrorCorruptData, "Cannot know how to parse line: " + merge_item->dump()};
      }
      int token_length = ort_extensions::narrow<int>(w1.length() + w2.length());
      if (w2.find("</w>") != std::string::npos || w1.find("</w>") != std::string::npos) {
        token_length -= 4;
      }

      auto iw1 = GetTokenId(w1);
      auto iw2 = GetTokenId(w2);
      auto iww = GetTokenId(w1 + w2);
      BpeNode value{iww, index++, token_length};
      bpe_rank_[GetRankKey(iw1, iw2)] = value;

      merge_item++;
    }

    id2token_map_.resize(vocab_map_.size());
    for (const auto& [t, i] : vocab_map_) {
      if (i > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) {
        continue;  // safe purpose.
      }
      if (i >= id2token_map_.size()) {
        id2token_map_.resize(static_cast<size_t>(i) + 1);
      }
      id2token_map_[i] = t;
    }

    return {};
  }

  OrtxStatus Load(std::unordered_map<std::string, uint32_t>& vocab,
                  std::vector<std::pair<std::string, std::string>>& merges, const char* /* special_tokens */,
                  bool spm_converted) {
    vocab_map_ = vocab;

    if (spm_converted) {
      UpdateSpmByteToken(vocab_map_);
    }

    uint32_t index = 0;
    for (auto& tuple : merges) {
      std::string w1 = tuple.first;
      std::string w2 = tuple.second;
      int token_length = ort_extensions::narrow<int>(w1.length() + w2.length());
      if (w2.find("</w>") != std::string::npos || w1.find("</w>") != std::string::npos) {
        token_length -= 4;
      }
      auto iw1 = GetTokenId(w1);
      auto iw2 = GetTokenId(w2);
      auto iww = GetTokenId(w1 + w2);
      BpeNode value{iww, index++, token_length};
      bpe_rank_[GetRankKey(iw1, iw2)] = value;
    }

    id2token_map_.resize(vocab_map_.size());
    for (const auto& [t, i] : vocab_map_) {
      if (i > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) {
        continue;  // safe purpose.
      }
      if (i >= id2token_map_.size()) {
        id2token_map_.resize(static_cast<size_t>(i) + 1);
      }
      id2token_map_[i] = t;
    }

    return {};
  }

  OrtxStatus LoadAddedTokens(const char* added_tokens) {
    int id = bpe::kInvalidTokenId;
    std::istringstream strm_tokens(added_tokens);
    std::string line;
    while (!strm_tokens.eof()) {
      std::getline(strm_tokens, line);
      line.erase(std::remove(line.begin(), line.end(), '\r'), line.end());
      if (line.empty()) continue;
      // separate the key and value by =
      auto pos = line.rfind("=");
      if (pos == std::string::npos) {
        return {kOrtxErrorCorruptData, "Error on parse a added_token line: " + line};
      }
      auto token = line.substr(0, pos);
      auto id_str = line.substr(pos + 1);  // 1 is the length of "="
      auto [ptr, ec] = std::from_chars(id_str.data(), id_str.data() + id_str.length(), id);
      if (ec != std::errc()) {
        return {kOrtxErrorCorruptData, "Cannot convert to an integer from " + id_str};
      }

      added_tokens_.Add(ustring(token), 0, std::make_optional(id));
      added_and_special_token_ids_.insert(static_cast<uint32_t>(id));
    }

    return {};
  }

  void LoadAddedTokens(const AddedTokenMap& added_tokens) {
    for (const auto& [key, token] : added_tokens) {
      added_tokens_.Add(ustring(token.content_), 0, token.id_);
      added_and_special_token_ids_.insert(token.id_);
    }
  }

  std::vector<std::string> BuildDecoder() const { return id2token_map_; }

  bool IsAddedOrSpecialTokenId(uint32_t id) const { return added_and_special_token_ids_.count(id) != 0; }

  // REF:
  // https://github.com/huggingface/transformers/blob/c9e72f55b2dc4b9be4edb986dce0552582b328f2/src/transformers/tokenization_utils.py#L52
  bpe::TokenPairs SplitByAddedAndSpecial(const ustring& input, const AddedTokenMap& t_map) const {
    static const std::set<char32_t> ws_chars = {U' ', U'\n', U'\r', U'\t'};
    // split by added tokens
    bpe::TokenPairs added_result;
    bpe::TokenPairs final_result;
    added_tokens_.Split(input, added_result);

    for (size_t n = 0; n < added_result.size(); ++n) {
      auto& [token, id] = added_result[n];
      bool has_left = n > 0;
      bool has_right = n < added_result.size() - 1;

      if (id != bpe::kInvalidTokenId) {
        if (has_left || has_right) {
          auto iter_tok_extend = t_map.find(std::u32string(token));
          if (iter_tok_extend != t_map.end()) {
            if (has_right && iter_tok_extend->second.rstrip_) {
              auto& [next_token, next_id] = added_result[n + 1];
              // r-strip removes trailing characters from right side, which is equivalent to removing whitespace from left side of next token
              if (next_id == bpe::kInvalidTokenId) {
                final_result.emplace_back(token, id);
                size_t pos = 0;
                while (pos < next_token.size() && ws_chars.count(next_token[pos])) {
                  pos++;
                }
                auto stripped_token = next_token.substr(pos);
                final_result.emplace_back(stripped_token, next_id);
                n += 1;
                continue;
              }
            }
            if (has_left && iter_tok_extend->second.lstrip_) {
              auto& [prev_token, prev_id] = added_result[n - 1];
              // l-strip means remove whitespaces from right side of previous token
              if (prev_id == bpe::kInvalidTokenId) {
                size_t pos = token.size();
                while (pos > 0 && ws_chars.count(token[pos - 1])) {
                  pos--;
                }
                auto stripped_token = token.substr(0, pos);
                final_result.emplace_back(token, id);
                continue;
              }
            }
          }
        }
        // if not additional processing, just add it to final result
        final_result.emplace_back(token, id);
      } else {
        auto special_result = special_tokens_.SplitBySpecialTokens(token);
        for (const auto& [token, id] : special_result) {
          final_result.emplace_back(token, id);
        }
      }
    }

    return final_result;
  }

  void PerformBPE(std::vector<std::pair<uint32_t, uint32_t>>& vals) const {
    if (vals.size() < 2) return;

    // Flat-array linked list for cache-friendly traversal.
    // Each node stores token_id, byte_length, and prev/next indices.
    // Nodes are indexed [0..n-1]; next == -1 marks the end of the list.
    struct BpeListNode {
      uint32_t token_id;
      uint32_t byte_len;
      int32_t prev;  // -1 = no prev (head)
      int32_t next;  // -1 = no next (tail)
    };

    const size_t n = vals.size();
    // Stack buffer for common case (pre-tokens up to 128 chars); heap fallback for longer.
    constexpr size_t kStackSize = 128;
    BpeListNode stack_buf[kStackSize];
    std::unique_ptr<BpeListNode[]> heap_buf;
    BpeListNode* nodes = stack_buf;
    if (n > kStackSize) {
      heap_buf = std::make_unique<BpeListNode[]>(n);
      nodes = heap_buf.get();
    }

    // Initialize from vector (contiguous access, no linked-list traversal)
    for (size_t idx = 0; idx < n; idx++) {
      nodes[idx] = {vals[idx].first, vals[idx].second, static_cast<int32_t>(idx) - 1, static_cast<int32_t>(idx) + 1};
    }
    nodes[n - 1].next = -1;  // last node has no next

    size_t active_count = n;

    while (active_count >= 2) {
      // Find the pair with minimum merge rank
      int32_t best_idx = -1;
      uint32_t minval = (std::numeric_limits<uint32_t>::max)();
      uint32_t ori_id1 = 0, ori_id2 = 0;
      uint32_t aim_id = 0;

      for (int32_t i = 0; i != -1; i = nodes[i].next) {
        int32_t j = nodes[i].next;
        if (j == -1) break;

        auto map_it = bpe_rank_.find(GetRankKey(nodes[i].token_id, nodes[j].token_id));
        if (map_it == bpe_rank_.end()) continue;

        if (minval > map_it->second.value) {
          ori_id1 = nodes[i].token_id;
          ori_id2 = nodes[j].token_id;
          minval = map_it->second.value;
          best_idx = i;
          aim_id = map_it->second.id;
        }
      }

      if (best_idx == -1) break;

      // Merge all occurrences of (ori_id1, ori_id2) in one pass
      for (int32_t i = best_idx; i != -1;) {
        int32_t j = nodes[i].next;
        if (j == -1) break;

        if (nodes[i].token_id == ori_id1 && nodes[j].token_id == ori_id2) {
          // Merge: replace node i's token with merged token, absorb j's byte length, remove j
          nodes[i].token_id = aim_id;
          nodes[i].byte_len += nodes[j].byte_len;

          // Unlink j
          int32_t after_j = nodes[j].next;
          nodes[i].next = after_j;
          if (after_j != -1) {
            nodes[after_j].prev = i;
          }
          active_count--;

          // Continue from i (the merged node might form a new pair with its new next)
          // but don't advance — check i again with its new next
          continue;
        }
        i = nodes[i].next;
      }
    }

    // Write back to list
    vals.clear();
    for (int32_t i = 0; i != -1; i = nodes[i].next) {
      vals.emplace_back(nodes[i].token_id, nodes[i].byte_len);
    }
  }

  struct MergeBuffer {
    struct Symbol {
      uint32_t id;
      uint32_t byte_len;  // 0 after the symbol was merged into the one before it
      int32_t prev;
      int32_t next;
    };
    struct Merge {
      uint32_t rank;
      int32_t left;
      uint32_t left_id;
      uint32_t right_id;
      uint32_t merged_id;
      // std::push_heap keeps the largest element on top: the best merge is the lowest rank, then the leftmost
      bool operator<(const Merge& other) const { return rank != other.rank ? rank > other.rank : left > other.left; }
    };
    std::vector<Symbol> symbols;
    std::vector<Merge> heap;
  };

  // Applies the merges in the order of sentencepiece and Hugging Face tokenizers: lowest rank first, then leftmost.
  // O(n log n), for text without spaces, such as Japanese or a long line of dashes, where words are not short.
  void MergeByRank(std::vector<std::pair<uint32_t, uint32_t>>& vals, MergeBuffer& buffer) const {
    if (vals.size() < 2) return;

    auto& symbols = buffer.symbols;
    auto& heap = buffer.heap;
    heap.clear();
    symbols.clear();
    const auto n = static_cast<int32_t>(vals.size());
    for (int32_t i = 0; i < n; ++i) {
      symbols.push_back({vals[i].first, vals[i].second, i - 1, i + 1 < n ? i + 1 : -1});
    }

    auto push_merge = [&](int32_t left) {
      if (left < 0 || symbols[left].next < 0) return;
      const uint32_t left_id = symbols[left].id;
      const uint32_t right_id = symbols[symbols[left].next].id;
      const auto it = bpe_rank_.find(GetRankKey(left_id, right_id));
      if (it == bpe_rank_.end()) return;
      heap.push_back({it->second.value, left, left_id, right_id, it->second.id});
      std::push_heap(heap.begin(), heap.end());
    };
    for (int32_t i = 0; i < n; ++i) {
      push_merge(i);
    }

    while (!heap.empty()) {
      std::pop_heap(heap.begin(), heap.end());
      const auto merge = heap.back();
      heap.pop_back();
      auto& left = symbols[merge.left];
      if (left.byte_len == 0 || left.id != merge.left_id || left.next < 0 || symbols[left.next].id != merge.right_id) {
        continue;  // one of the two was already merged with another neighbor
      }
      auto& right = symbols[left.next];
      left.id = merge.merged_id;
      left.byte_len += right.byte_len;
      left.next = right.next;
      right.byte_len = 0;
      if (left.next >= 0) symbols[left.next].prev = merge.left;
      push_merge(left.prev);
      push_merge(merge.left);
    }

    vals.clear();
    for (int32_t i = 0; i >= 0; i = symbols[i].next) {
      vals.emplace_back(symbols[i].id, symbols[i].byte_len);
    }
  }

  uint32_t GetTokenId(const std::string& key) const {
    auto it = vocab_map_.find(key);
    if (it != vocab_map_.end()) {
      return it->second;
    } else {
      return bpe::kInvalidTokenId;
    }
  }

  uint32_t GetAddedTokenId(const std::string& key) const {
    size_t idx = 0;
    int id = added_tokens_.FindLongest(ustring(key), idx);
    if (idx == 0) {
      return bpe::kInvalidTokenId;
    }

    return static_cast<uint32_t>(id);
  }

  const std::string& GetEndOfWordSuffix() const { return end_of_word_suffix_; }

  bool IsNoOpPretokenizer() const { return no_op_pretokenizer_; }

  // Whether "▁" is added in front of a segment. The Metaspace pre-tokenizer doesn't add one where the text already has
  // it and, with "first", not after a special token either. Without Metaspace it is the Prepend normalizer, which
  // always adds it.
  bool NeedsSpacePrefix(char32_t first_char, bool at_text_start, bool add_dummy_prefix) const {
    if (prepend_scheme_.empty()) return add_dummy_prefix;
    return first_char != U'\u2581' && (prepend_scheme_ == "always" || (prepend_scheme_ == "first" && at_text_start));
  }

  // With Metaspace only the first "▁" of the text is a prefix that decoding has to remove
  bool HasMetaspace() const { return !prepend_scheme_.empty(); }

  // Records which characters are next to each other in some piece, see CanSplitBetween
  void PrepareSpmMerges() {
    known_merge_results_ = std::vector<std::atomic<bool>>(id2token_map_.size());
    for (const auto& [piece, id] : vocab_map_) {
      size_t previous = 0;
      for (size_t i = 0; i < piece.size();) {
        const size_t len = ustring::UTF8Len(piece[i]);
        const bool is_space = piece.compare(i, spm_escaped_space.size(), spm_escaped_space) == 0;
        const size_t current = is_space ? ' ' : len == 1 ? static_cast<unsigned char>(piece[i]) & 0x7F : 0x7F;
        if (i > 0) joined_chars_.set(previous * 128 + current);
        previous = current;
        i += len;
      }
    }
  }

  // No merge can join two characters that are not next to each other in any piece, and with "split" the Metaspace
  // pre-tokenizer cuts in front of every "▁"
  bool CanSplitBetween(char32_t left, char32_t right) const {
    if (metaspace_split_ && right == U'\u2581') return true;
    auto index = [](char32_t ch) -> size_t { return ch == U'\u2581' ? ' ' : ch < 0x7F ? ch : 0x7F; };
    return !joined_chars_.test(index(left) * 128 + index(right));
  }

  // Whether merging the characters of this piece is known to give the piece itself. That is true for nearly all pieces,
  // but not for all: Gemma 3 has "▁yyyy", and the merges make "▁y", "yy", "y" of it.
  bool IsKnownMergeResult(uint32_t id) const {
    return id < known_merge_results_.size() && known_merge_results_[id].load(std::memory_order_relaxed);
  }

  void SetKnownMergeResult(uint32_t id) const {
    if (id < known_merge_results_.size()) known_merge_results_[id].store(true, std::memory_order_relaxed);
  }

  struct SequencePreTokenizerStep {
    std::string regex;
  };

  bool HasSequencePreTokenizer() const { return !sequence_steps_.empty(); }

  const std::vector<SequencePreTokenizerStep>& GetSequenceSteps() const { return sequence_steps_; }

  // The pattern of a single Split pre-tokenizer in tokenizer.json, empty without one
  const std::string& GetSplitRegex() const { return pre_tokenizer_regex_; }

  std::string GetPreTokenizerRegex(const std::string& model_name) const {
    if (!pre_tokenizer_regex_.empty()) {
      return pre_tokenizer_regex_;
    }

    if (model_name == "Llama") {
      return bpe::PreTokenizerWithRegEx::LLAMA_REGEX_PATTERN;
    }

    // by default, use the GPT2 pretokenizer regex
    return bpe::PreTokenizerWithRegEx::GPT2_REGEX_PATTERN;
  }

 private:
  struct BpeNode {
    uint32_t id;
    uint32_t value;
    int length;
  };

  static uint64_t GetRankKey(uint32_t i0, uint32_t i1) {
    return (static_cast<uint64_t>(i1) << 32) | (i0 & 0xFFFFFFFFLL);
  }

 private:
  std::string end_of_word_suffix_;
  std::unordered_map<uint64_t, BpeNode> bpe_rank_;

  std::unordered_map<std::string, uint32_t> vocab_map_;
  std::vector<std::string> id2token_map_;

  uint32_t unk_id_ = (std::numeric_limits<uint32_t>::max)();
  bpe::SpecialTokenMap special_tokens_;
  TrieTree<char32_t> added_tokens_;
  std::set<uint32_t> added_and_special_token_ids_;
  std::string pre_tokenizer_regex_;
  bool no_op_pretokenizer_ = false;
  std::string prepend_scheme_;  // of the Metaspace pre-tokenizer, empty without one
  bool metaspace_split_ = false;
  std::bitset<128 * 128> joined_chars_;  // indexed by two ASCII characters, with "▁" as space and 0x7F for all others
  mutable std::vector<std::atomic<bool>> known_merge_results_;  // by token id, filled in while tokenizing
  std::vector<SequencePreTokenizerStep> sequence_steps_;

  std::set<std::string_view> pre_tokenizer_types_;

  static std::string NormalizeJsonRegexEscapes(std::string regex) {
    std::string normalized;
    normalized.reserve(regex.size());
    for (char ch : regex) {
      switch (ch) {
        case '\r': normalized += "\\r"; break;
        case '\n': normalized += "\\n"; break;
        case '\t': normalized += "\\t"; break;
        case '\f': normalized += "\\f"; break;
        case '\v': normalized += "\\v"; break;
        default:   normalized += ch;    break;
      }
    }
    return normalized;
  }
};

}  // namespace ort_extensions
