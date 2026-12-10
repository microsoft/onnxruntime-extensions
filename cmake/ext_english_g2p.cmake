# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(NOT OCOS_ENABLE_CPP_EXCEPTIONS)
  message(FATAL_ERROR "English G2P requires C++ exceptions.")
endif()

if(NOT nlohmann_json_SOURCE_DIR)
  include(json)
endif()

block()
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
  set(BUILD_SHARED_LIBS OFF)
  set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
  set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(PCRE2_STATIC_PIC ON CACHE BOOL "" FORCE)
  FetchContent_Declare(english_g2p_pcre
    URL https://codeload.github.com/PCRE2Project/pcre2/zip/refs/tags/pcre2-10.44
    URL_HASH SHA256=2d87bd1700bd1993ddea7c56aad2b0373ac2b3d52d9cc78842a6d061ffaf0925)
  FetchContent_Declare(english_g2p_unicode
    URL https://codeload.github.com/JuliaStrings/utf8proc/zip/refs/tags/v2.8.0
    URL_HASH SHA256=b2aec990876d1a995baf96150bb351e9724a29a936aa7b24078c531228236d3a)
  FetchContent_MakeAvailable(english_g2p_pcre english_g2p_unicode)
endblock()

if(TARGET onnxruntime)
  set(_english_g2p_ort onnxruntime)
else()
  find_library(_english_g2p_ort NAMES onnxruntime HINTS "${ONNXRUNTIME_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
endif()

add_library(ortx_english_g2p STATIC
  "${PROJECT_SOURCE_DIR}/operators/tokenizer/g2p_english/text.cc"
  "${PROJECT_SOURCE_DIR}/operators/tokenizer/g2p_english/frontend.cc"
  "${PROJECT_SOURCE_DIR}/operators/tokenizer/g2p_english/pronunciation.cc"
  "${PROJECT_SOURCE_DIR}/operators/tokenizer/g2p_english/g2p.cc")
target_include_directories(ortx_english_g2p
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${nlohmann_json_SOURCE_DIR}/include" "${ONNXRUNTIME_INCLUDE_DIR}")
target_compile_definitions(ortx_english_g2p PRIVATE PCRE2_STATIC)
target_link_libraries(ortx_english_g2p PUBLIC ${_english_g2p_ort} PRIVATE pcre2-8-static utf8proc)
if(MSVC)
  target_compile_options(ortx_english_g2p PRIVATE /utf-8)
endif()
standardize_output_folder(ortx_english_g2p)

set(ORTX_ENGLISH_G2P_TEST_DATA "" CACHE PATH "Fresh resources produced by tools/g2p/prepare.py")
