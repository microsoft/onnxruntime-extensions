// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ext_status.h"

struct OrtApi;

namespace ort_extensions {

struct EnglishG2PMetadata {
  std::optional<bool> is_head;
  std::optional<std::string> alias;
  std::optional<double> stress;
  std::optional<std::string> currency;
  std::optional<std::string> num_flags;
  std::optional<bool> prespace;
  std::optional<int> rating;
};

struct EnglishG2PToken {
  std::string text;
  std::string tag;
  std::string whitespace;
  std::optional<std::string> phonemes;
  std::optional<double> start_ts;
  std::optional<double> end_ts;
  std::optional<EnglishG2PMetadata> metadata;  // Misaki's "_" attribute.
  std::optional<int> rating;                   // Separate dynamic attribute used by upstream.
};

struct EnglishG2PResult {
  std::string phonemes;
  std::vector<EnglishG2PToken> tokens;
};

struct EnglishG2POptions {
  bool british = false;
  bool preprocess = true;
  std::string version;
  std::string unknown = "\xE2\x9D\x93";
};

// UTF-8 input/output. The host owns the ORT API and must keep it alive.
// Resources are prepared offline; inference never downloads data.
class EnglishG2P {
 public:
  EnglishG2P();
  ~EnglishG2P();
  EnglishG2P(EnglishG2P&&) noexcept;
  EnglishG2P& operator=(EnglishG2P&&) noexcept;
  EnglishG2P(const EnglishG2P&) = delete;
  EnglishG2P& operator=(const EnglishG2P&) = delete;

  OrtxStatus Init(const OrtApi& api, const std::filesystem::path& resource_directory, EnglishG2POptions options = {});
  OrtxStatus Compute(std::string_view text, EnglishG2PResult& result) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ort_extensions
