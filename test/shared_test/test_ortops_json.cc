// Copyright (c) 2026 plenonn. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "register_ext_ops.hpp"
#include "test_kernel.hpp"

#if defined(ENABLE_JSON) && ORT_API_VERSION >= 16
namespace {

class DecodeJsonTest : public testing::Test {
 protected:
  void Run(std::string_view json, const std::string& title = {}, const std::vector<std::string>& tags = {},
           const std::vector<std::string>& records = {}) {
    const std::vector<uint8_t> bytes(json.begin(), json.end());
    const std::vector<TestValue> inputs{
        {"request_json", bytes, {static_cast<int64_t>(bytes.size())}}};
    const std::vector<TestValue> outputs{
        {"title", std::vector<std::string>{title}, {}},
        {"tags", tags, {static_cast<int64_t>(tags.size())}},
        {"records", records, {static_cast<int64_t>(records.size())}}};

    // Read by length so an embedded NUL does not truncate the comparison.
    RunSession(session_, inputs, outputs, [](size_t, Ort::Value& actual, const TestValue& expected) {
      for (size_t i = 0; i < expected.values_string.size(); ++i) {
        EXPECT_EQ(actual.GetStringTensorElement(i), expected.values_string[i]) << expected.name << "[" << i << "]";
      }
    });
  }

 private:
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "DecodeJson"};
  Ort::SessionOptions options_;
  LibraryHandle library_ = RegisterExtOps(options_);
  Ort::Session session_{env_, ORT_TSTR("data/decode_json.onnx"), options_};
};

TEST_F(DecodeJsonTest, DecodesTextAndSerializesEachRecord) {
  Run(R"({"title":"Books","tags":["new"],"records":[{ "id": "A" },{ "id": "B" }]})",
      "Books", {"new"}, {R"({"id":"A"})", R"({"id":"B"})"});
}

TEST_F(DecodeJsonTest, PreservesUtf8AndEmbeddedNulls) {
  using namespace std::string_literals;
  Run(R"({"title":"caf\u00e9\u0000!","tags":["a\u0000b","two"]})", "caf\xc3\xa9\0!"s, {"a\0b"s, "two"});
}

TEST_F(DecodeJsonTest, ReturnsEmptyVectorsForMissingAndEmptyArrays) {
  Run(R"({"title":"only"})", "only");
  Run(R"({"title":"","tags":[],"records":[]})", "");
}

#if !defined(OCOS_NO_EXCEPTIONS) && !defined(OCOS_PREVENT_EXCEPTION_PROPAGATION)
TEST_F(DecodeJsonTest, RejectsMalformedJson) {
  EXPECT_THROW(Run(R"({/*comment*/"title":"x"})"), Ort::Exception);
  EXPECT_THROW(Run(R"({"title":"unfinished")"), Ort::Exception);
}

TEST_F(DecodeJsonTest, RejectsSchemaViolations) {
  EXPECT_THROW(Run(R"({})"), Ort::Exception);
  EXPECT_THROW(Run(R"({"title":42})"), Ort::Exception);
  EXPECT_THROW(Run(R"({"title":"x","tags":["one","two","three"]})"), Ort::Exception);
}
#endif

}  // namespace
#endif
