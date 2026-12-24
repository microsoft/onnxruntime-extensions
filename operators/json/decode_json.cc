// Copyright (c) 2026 plenonn. All rights reserved.
// Licensed under the MIT License.

#include "ocos.h"

#if ORT_API_VERSION >= 16
#include <cstring>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_set>

#include <jsoncons/json.hpp>
#include <jsoncons_ext/jsonpointer/jsonpointer.hpp>
#include <jsoncons_ext/jsonschema/jsonschema.hpp>

namespace {
using Json = jsoncons::ojson;
namespace pointer = jsoncons::jsonpointer;
namespace schema = jsoncons::jsonschema;

constexpr char kOutputSchema[] = R"({
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["outputs"],
  "additionalProperties": false,
  "properties": {
    "outputs": {
      "type": "array", "minItems": 1,
      "items": {
        "type": "object",
        "required": ["name", "path", "encoding"],
        "additionalProperties": false,
        "properties": {
          "name": {"type": "string", "minLength": 1},
          "path": {"type": "string"},
          "encoding": {"enum": ["string", "json"]},
          "array": {"type": "boolean"},
          "optional": {"type": "boolean"}
        }
      }
    }
  }
})";

struct Binding {
  pointer::json_pointer path;
  bool serialize;
  bool array;
  bool optional;
};

struct DecodeJson {
  OrtStatusPtr OnModelAttach(const OrtApi& api, const OrtKernelInfo& info) {
    api_ = &api;
    try {
      std::string input_schema, mapping;
      ORTW_RETURN_IF_ERROR(OrtW::API::GetOpAttributeString(api, info, "json_schema", input_schema));
      ORTW_RETURN_IF_ERROR(OrtW::API::GetOpAttributeString(api, info, "output_contract", mapping));
      schema_.emplace(schema::make_json_schema(Json::parse(input_schema)));
      static const auto output_schema = schema::make_json_schema(Json::parse(kOutputSchema));
      const auto contract = Json::parse(mapping);
      output_schema.validate(contract);

      size_t inputs, outputs;
      ORTW_RETURN_IF_ERROR(api.KernelInfo_GetInputCount(&info, &inputs));
      ORTW_RETURN_IF_ERROR(api.KernelInfo_GetOutputCount(&info, &outputs));
      if (inputs != 1 || outputs != contract.at("outputs").size()) {
        return api.CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson requires one input and one output per binding");
      }
      std::unordered_set<std::string> names;
      for (const auto& spec : contract.at("outputs").array_range()) {
        if (!names.insert(spec.at("name").as<std::string>()).second) {
          return api.CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson output names must be unique");
        }
        Binding rule{pointer::json_pointer{spec.at("path").as_string_view()},
                     spec.at("encoding").as_string_view() == "json",
                     spec.contains("array") && spec.at("array").as<bool>(),
                     spec.contains("optional") && spec.at("optional").as<bool>()};
        ORTW_RETURN_IF_ERROR(CheckOutput(info, bindings_.size(), rule.array));
        bindings_.push_back(std::move(rule));
      }
      return nullptr;
    } catch (const std::exception& error) {
      return api.CreateStatus(ORT_INVALID_ARGUMENT, error.what());
    }
  }

  OrtStatusPtr Compute(const ortc::Tensor<uint8_t>& bytes, ortc::Variadic&, OrtKernelContext* ctx) const {
    if (bytes.Shape().size() != 1 || bytes.NumberOfElement() == 0) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson expects a nonempty rank-one byte tensor");
    }
    try {
      const auto input = Json::parse(std::string_view{reinterpret_cast<const char*>(bytes.Data()),
                                                     static_cast<size_t>(bytes.NumberOfElement())},
                                     jsoncons::json_options{}.allow_comments(false));
      schema_->validate(input);
      for (size_t i = 0; i < bindings_.size(); ++i) {
        const auto& rule = bindings_[i];
        std::error_code ec;
        const auto& value = pointer::get(input, rule.path, ec);
        if (ec && (!rule.optional || (ec != pointer::jsonpointer_errc::key_not_found &&
                                     ec != pointer::jsonpointer_errc::index_exceeds_array_size))) {
          return api_->CreateStatus(ORT_INVALID_ARGUMENT, (rule.path.string() + ": " + ec.message()).c_str());
        }
        ORTW_RETURN_IF_ERROR(WriteOutput(ctx, i, rule, ec ? nullptr : &value));
      }
      return nullptr;
    } catch (const std::exception& error) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, error.what());
    }
  }

 private:
  // Variadic outputs do not carry a concrete element type in the custom op ABI.
  OrtStatusPtr CheckOutput(const OrtKernelInfo& info, size_t index, bool array) const {
    OrtTypeInfo* type = nullptr;
    ORTW_RETURN_IF_ERROR(api_->KernelInfo_GetOutputTypeInfo(&info, index, &type));
    std::unique_ptr<OrtTypeInfo, decltype(api_->ReleaseTypeInfo)> guard(type, api_->ReleaseTypeInfo);
    const OrtTensorTypeAndShapeInfo* tensor = nullptr;
    ORTW_RETURN_IF_ERROR(api_->CastTypeInfoToTensorInfo(type, &tensor));
    if (!tensor) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson outputs must be tensors");
    }
    ONNXTensorElementDataType element;
    size_t rank;
    ORTW_RETURN_IF_ERROR(api_->GetTensorElementType(tensor, &element));
    ORTW_RETURN_IF_ERROR(api_->GetDimensionsCount(tensor, &rank));
    if (element != ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING || rank != (array ? 1u : 0u)) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson output type or rank does not match its binding");
    }
    return nullptr;
  }

  OrtStatusPtr WriteOutput(OrtKernelContext* ctx, size_t index, const Binding& rule, const Json* value) const {
    if (rule.array && value && !value->is_array()) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson expected an array");
    }
    const size_t count = rule.array ? (value ? value->size() : 0) : 1;
    const int64_t length = static_cast<int64_t>(count);
    OrtValue* output = nullptr;
    ORTW_RETURN_IF_ERROR(api_->KernelContext_GetOutput(ctx, index, &length, rule.array ? 1 : 0, &output));
    if (!output) {
      return api_->CreateStatus(ORT_INVALID_ARGUMENT, "DecodeJson requires all output slots");
    }
    for (size_t i = 0; i < count; ++i) {
      const auto* item = rule.array ? &value->at(i) : value;
      std::string serialized;
      std::string_view text;
      if (item && rule.serialize) {
        serialized = item->to_string();
        text = serialized;
      } else if (item) {
        text = item->as_string_view();
      }
      // Copy by byte length to preserve embedded NULs.
      char* buffer = nullptr;
      ORTW_RETURN_IF_ERROR(api_->GetResizedStringTensorElementBuffer(output, i, text.size(), &buffer));
      if (!text.empty()) {
        std::memcpy(buffer, text.data(), text.size());
      }
    }
    return nullptr;
  }

  const OrtApi* api_{};
  std::optional<schema::json_schema<Json>> schema_;
  std::vector<Binding> bindings_;
};
}  // namespace

FxLoadCustomOpFactory LoadCustomOpClasses_Json = []() -> CustomOpArray& {
  if (GetActiveOrtAPIVersion() < 16) {
    return LoadCustomOpClasses<>();
  }
  static OrtOpLoader loader(CustomCpuStructV2("DecodeJson", DecodeJson));
  return loader.GetCustomOps();
};
#endif
