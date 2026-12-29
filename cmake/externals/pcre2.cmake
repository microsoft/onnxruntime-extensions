# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(NOT TARGET pcre2-8-static)
  block()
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
      URL https://codeload.github.com/PCRE2Project/pcre2/zip/refs/tags/pcre2-10.50
      URL_HASH SHA256=d2a5fc2080e1addb859ea87b034bd153b32a65c4941903223bf7cfefbbe7a844
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(pcre2)
  endblock()
  set_target_properties(pcre2-8-static PROPERTIES FOLDER externals/pcre2)
endif()
