# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if(NOT TARGET utf8proc)
  block()
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(BUILD_SHARED_LIBS OFF)
    set(UTF8PROC_ENABLE_TESTING OFF)
    set(UTF8PROC_INSTALL OFF)
    FetchContent_Declare(utf8proc
      URL https://codeload.github.com/JuliaStrings/utf8proc/zip/refs/tags/v2.8.0
      URL_HASH SHA256=b2aec990876d1a995baf96150bb351e9724a29a936aa7b24078c531228236d3a
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(utf8proc)
  endblock()
  set_target_properties(utf8proc PROPERTIES FOLDER externals/utf8proc)
endif()
