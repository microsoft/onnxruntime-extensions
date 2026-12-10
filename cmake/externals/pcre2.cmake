# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(NOT TARGET pcre2-8-static)
  block()
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_STATIC_LIBS ON)
    set(PCRE2_BUILD_PCRE2_8 ON)
    set(PCRE2_BUILD_PCRE2_16 OFF)
    set(PCRE2_BUILD_PCRE2_32 OFF)
    set(PCRE2_BUILD_PCRE2GREP OFF)
    set(PCRE2_BUILD_TESTS OFF)
    set(PCRE2_STATIC_PIC ON)
    FetchContent_Declare(pcre2
      URL https://codeload.github.com/PCRE2Project/pcre2/zip/refs/tags/pcre2-10.44
      URL_HASH SHA256=2d87bd1700bd1993ddea7c56aad2b0373ac2b3d52d9cc78842a6d061ffaf0925
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(pcre2)
  endblock()
  set_target_properties(pcre2-8-static PROPERTIES FOLDER externals/pcre2)
endif()
