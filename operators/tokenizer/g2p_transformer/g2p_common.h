// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <ios>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ext_status.h"

namespace ort_extensions::g2p {

using Json = nlohmann::json;

char32_t NextCodePoint(std::string_view value, size_t& offset);
std::u32string FromUtf8(std::string_view value);
std::string ToUtf8(std::u32string_view value);
Json LoadJson(const std::filesystem::path& path);

template <typename Function>
OrtxStatus WithStatus(Function&& function) {
  try {
    return function();
  } catch (const Json::exception& error) {
    return {kOrtxErrorCorruptData, error.what()};
  } catch (const std::ios_base::failure& error) {
    return {kOrtxErrorInvalidFile, error.what()};
  } catch (const std::filesystem::filesystem_error& error) {
    return {kOrtxErrorInvalidFile, error.what()};
  } catch (const std::invalid_argument& error) {
    return {kOrtxErrorInvalidArgument, error.what()};
  } catch (const std::out_of_range& error) {
    return {kOrtxErrorOutOfRange, error.what()};
  } catch (const std::logic_error& error) {
    return {kOrtxErrorInternal, error.what()};
  } catch (const std::runtime_error& error) {
    return {kOrtxErrorInternal, error.what()};
  } catch (const std::bad_alloc& error) {
    return {kOrtxErrorOutOfMemory, error.what()};
  }
}

}  // namespace ort_extensions::g2p
