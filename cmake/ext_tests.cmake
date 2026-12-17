# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if (OCOS_ENABLE_SELECTED_OPLIST)
  # currently the tests don't handle operator exclusion cleanly.
  message(FATAL_ERROR "Due to usage of OCOS_ENABLE_SELECTED_OPLIST excluding operators the tests are unable to be built and run")
endif()

enable_testing()

# Enable CTest
message(STATUS "Fetch CTest")
include(CTest)

set(TEST_SRC_DIR ${PROJECT_SOURCE_DIR}/test)
message(STATUS "Fetch googletest")
include(googletest)

if(IOS)
  find_package(XCTest REQUIRED)

  enable_language(OBJCXX)

  # enable ARC on Objective-C++ source files
  set_property(
      SOURCE
        "${TEST_SRC_DIR}/ios/dummy_testee_main.mm"
        "${TEST_SRC_DIR}/ios/xcgtest.mm"
      APPEND
      PROPERTY COMPILE_OPTIONS "-fobjc-arc")
endif()

function(add_test_target)
  set(optional_args)
  set(single_value_args
      # test target name
      TARGET)
  set(multi_value_args
      # test source files
      TEST_SOURCES
      # libraries to link to test target
      LIBRARIES
      # test data directories to copy to target directory
      TEST_DATA_DIRECTORIES)
  cmake_parse_arguments(ARG "${optional_args}" "${single_value_args}" "${multi_value_args}" ${ARGN})

  if(NOT IOS)
    # add a test executable

    add_executable(${ARG_TARGET})
    standardize_output_folder(${ARG_TARGET})
    add_test(NAME ${ARG_TARGET}
             COMMAND ${ARG_TARGET})
    target_sources(${ARG_TARGET} PRIVATE
                   ${ARG_TEST_SOURCES}
                   "${TEST_SRC_DIR}/unittest_main/test_main.cc")
    target_link_libraries(${ARG_TARGET} PRIVATE
                          ${ARG_LIBRARIES}
                          gtest)

    if(OCOS_USE_CUDA)
      target_link_directories(${ARG_TARGET} PRIVATE ${CUDAToolkit_LIBRARY_DIR})
    endif()

    set(test_data_destination_root_directory ${onnxruntime_extensions_BINARY_DIR})

  else()
    # add a test that can run on iOS (simulator)
    # it requires a dummy testee target

    # create a dummy app to use as the testee target in xctest_add_bundle()
    set(dummy_testee_target ${ARG_TARGET}_dummy_testee)
    add_executable(${dummy_testee_target} "${TEST_SRC_DIR}/ios/dummy_testee_main.mm")
    set(_dummy_testee_version 1)
    set_target_properties(${dummy_testee_target} PROPERTIES
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_BUNDLE_NAME dummy_testee
        MACOSX_BUNDLE_GUI_IDENTIFIER com.onnxruntime.unittest.dummy_testee
        MACOSX_BUNDLE_LONG_VERSION_STRING ${_dummy_testee_version}
        MACOSX_BUNDLE_BUNDLE_VERSION ${_dummy_testee_version}
        MACOSX_BUNDLE_SHORT_VERSION_STRING ${_dummy_testee_version}
        XCODE_ATTRIBUTE_CLANG_ENABLE_MODULES "YES"
        XCODE_ATTRIBUTE_ENABLE_BITCODE "NO"
        XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO")
    target_link_libraries(${dummy_testee_target} PRIVATE "-framework UIKit")

    xctest_add_bundle(${ARG_TARGET} ${dummy_testee_target})

    # Clear LIBRARY_OUTPUT_DIRECTORY to avoid duplicate PlugIns directory issue
    # See: https://gitlab.kitware.com/cmake/cmake/-/issues/26301
    set_property(TARGET ${ARG_TARGET} PROPERTY LIBRARY_OUTPUT_DIRECTORY)

    target_sources(${ARG_TARGET} PRIVATE
                   ${ARG_TEST_SOURCES}
                   "${TEST_SRC_DIR}/ios/xcgtest.mm")

    target_link_libraries(${ARG_TARGET} PRIVATE
                          ${ARG_LIBRARIES}
                          gtest)

    set(test_data_destination_root_directory $<TARGET_FILE_DIR:${dummy_testee_target}>)

  endif()

  # copy any test data directories to the target directory
  foreach(test_data_directory ${ARG_TEST_DATA_DIRECTORIES})
    cmake_path(GET test_data_directory FILENAME test_data_directory_filename)
    if(NOT test_data_directory_filename)
      # There's no filename if the path has a trailing directory separator.
      # In that case, try to get the filename of the parent path.
      cmake_path(GET test_data_directory PARENT_PATH test_data_directory_parent)
      cmake_path(GET test_data_directory_parent FILENAME test_data_directory_filename)
    endif()
    if(NOT test_data_directory_filename)
      message(FATAL_ERROR "Failed to get filename for test data directory: ${test_data_directory}")
    endif()

    set(destination_directory ${test_data_destination_root_directory}/${test_data_directory_filename})

    if(NOT IOS)
      # Share one copy target per destination so parallel builds don't race on copy_directory.
      string(MAKE_C_IDENTIFIER "${test_data_directory_filename}" _test_data_id)
      set(_copy_data_target "copy_test_data_${_test_data_id}")
      if(NOT TARGET ${_copy_data_target})
        add_custom_target(${_copy_data_target}
          COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${test_data_directory} ${destination_directory})
      endif()
      add_dependencies(${ARG_TARGET} ${_copy_data_target})
    else()
      add_custom_command(
        TARGET ${ARG_TARGET} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
          ${test_data_directory} ${destination_directory})
    endif()
  endforeach()

endfunction(add_test_target)

# -- static test --
file(GLOB static_TEST_SRC "${TEST_SRC_DIR}/static_test/*.cc")
set_property(SOURCE "${TEST_SRC_DIR}/static_test/test_g2p_tokenizer.cc"
  APPEND PROPERTY COMPILE_OPTIONS ${g2p_compile_options})

if(NOT OCOS_ENABLE_AUDIO)
  list(FILTER static_TEST_SRC EXCLUDE REGEX "test_nemo_mel")
endif()

add_test_target(TARGET ocos_test
                TEST_SOURCES ${static_TEST_SRC}
                LIBRARIES ortcustomops ${ocos_libraries})
target_compile_definitions(ocos_test PRIVATE ${OCOS_COMPILE_DEFINITIONS})

if (OCOS_ENABLE_C_API AND OCOS_BUILD_SHARED_LIB)
  file(GLOB pp_api_TEST_SRC
    "${TEST_SRC_DIR}/pp_api_test/*.c"
    "${TEST_SRC_DIR}/pp_api_test/*.cc"
    "${TEST_SRC_DIR}/pp_api_test/*.h")

  add_test_target(TARGET pp_api_test
    TEST_SOURCES ${pp_api_TEST_SRC}
    LIBRARIES onnxruntime_extensions ${ocos_libraries}
    TEST_DATA_DIRECTORIES ${TEST_SRC_DIR}/data)

  target_compile_definitions(pp_api_test PRIVATE ${OCOS_COMPILE_DEFINITIONS})
  target_include_directories(pp_api_test PRIVATE
    ${PROJECT_SOURCE_DIR}/
    "$<TARGET_PROPERTY:ortcustomops,INTERFACE_INCLUDE_DIRECTORIES>"
    "$<TARGET_PROPERTY:ocos_operators,INTERFACE_INCLUDE_DIRECTORIES>")

  if (NOT IOS)
    # Replaces the global operator new to fail chosen allocations, so it gets its own executable.
    add_test_target(TARGET alloc_failure_test
      TEST_SOURCES "${TEST_SRC_DIR}/alloc_failure_test/test_image_pixels_alloc.cc"
      LIBRARIES onnxruntime_extensions ${ocos_libraries}
      TEST_DATA_DIRECTORIES ${TEST_SRC_DIR}/data)
    target_compile_definitions(alloc_failure_test PRIVATE ${OCOS_COMPILE_DEFINITIONS})
    target_include_directories(alloc_failure_test PRIVATE
      ${PROJECT_SOURCE_DIR}/
      "$<TARGET_PROPERTY:ortcustomops,INTERFACE_INCLUDE_DIRECTORIES>"
      "$<TARGET_PROPERTY:ocos_operators,INTERFACE_INCLUDE_DIRECTORIES>")
  endif()

  add_test_target(TARGET tokenizer_shared_api_test
    TEST_SOURCES "${TEST_SRC_DIR}/shared_api_test/test_tokenizer_literal.cc"
    LIBRARIES extensions_shared
    TEST_DATA_DIRECTORIES ${TEST_SRC_DIR}/data)
  target_compile_definitions(tokenizer_shared_api_test PRIVATE ${OCOS_COMPILE_DEFINITIONS})

  if (ORTX_DATA_PATH)
    file(TO_NATIVE_PATH "${ORTX_DATA_PATH}/tests/data2" _TEST_DATA2)
    add_custom_command(TARGET pp_api_test POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E create_symlink ${_TEST_DATA2} ${onnxruntime_extensions_BINARY_DIR}/data2)
  endif()
endif()


# -- shared test (needs onnxruntime) --
# avoid blindling searching for onnxruntime library
# wbhich leads to a unpredictable result
if (NOT ONNXRUNTIME_LIB_DIR)  
  set(ONNXRUNTIME "ONNXRUNTIME-NOTFOUND")
else()
  SET(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
  find_library(ONNXRUNTIME onnxruntime HINTS "${ONNXRUNTIME_LIB_DIR}")
endif()

if((TARGET onnxruntime OR ONNXRUNTIME) AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/manifest.json" AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/espeak.json" AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/espeak.fixtures.json" AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/us.fixtures.json" AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/gb.fixtures.json" AND
   EXISTS "${TEST_SRC_DIR}/data/g2p_english/frontend.fixtures.json")
  block()
    if(TARGET onnxruntime)
      set(g2p_test_runtime onnxruntime)
    elseif(ONNXRUNTIME)
      set(g2p_test_runtime ${ONNXRUNTIME})
    endif()
    add_test_target(TARGET g2p_english_test
      TEST_SOURCES "${TEST_SRC_DIR}/g2p_english/test_english_g2p.cc"
                   "${TEST_SRC_DIR}/g2p_english/pos_model.cc"
      LIBRARIES ortcustomops ${g2p_test_runtime} pcre2-8-static utf8proc
      TEST_DATA_DIRECTORIES ${TEST_SRC_DIR}/data)
    target_include_directories(g2p_english_test PRIVATE
      "${PROJECT_SOURCE_DIR}/operators/tokenizer/g2p_transformer")
    target_compile_definitions(g2p_english_test PRIVATE PCRE2_STATIC)
    target_compile_options(g2p_english_test PRIVATE ${g2p_compile_options})
    if(WIN32)
      if(TARGET onnxruntime)
        set(g2p_runtime_dll "$<TARGET_FILE:onnxruntime>")
      else()
        set(g2p_runtime_dll "${ONNXRUNTIME_LIB_DIR}/onnxruntime.dll")
      endif()
      add_custom_command(TARGET g2p_english_test POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${g2p_runtime_dll}" "$<TARGET_FILE_DIR:g2p_english_test>")
    endif()
  endblock()
else()
  message(STATUS "English G2P parity tests require prepared test/data/g2p_english data and a test ONNX Runtime library.")
endif()

if (OCOS_BUILD_SHARED_LIB)
  if("${ONNXRUNTIME}" STREQUAL "ONNXRUNTIME-NOTFOUND")
    message(WARNING "The prebuilt onnxruntime library was not found, extensions_test will be skipped.")
  else()
    block()
      if(NOT IOS)
        set(use_extensions_shared_library 1)
      endif()

      set(extensions_target $<IF:$<BOOL:${use_extensions_shared_library}>,extensions_shared,ortcustomops>)

      file(GLOB shared_TEST_SRC
          "${TEST_SRC_DIR}/shared_test/*.cc"
          "${TEST_SRC_DIR}/shared_test/*.hpp")

      set(extensions_test_libraries ${extensions_target} ${ONNXRUNTIME})

      if(use_extensions_shared_library)
        list(APPEND extensions_test_libraries ${ocos_libraries})
      endif()

      # needs to link with stdc++fs in Linux
      if(LINUX)
        list(APPEND extensions_test_libraries stdc++fs -pthread)
      endif()

      if (NOT MSVC)
        list(APPEND extensions_test_libraries ${CMAKE_DL_LIBS})
      endif()

      add_test_target(TARGET extensions_test
                      TEST_SOURCES ${shared_TEST_SRC}
                      LIBRARIES ${extensions_test_libraries}
                      TEST_DATA_DIRECTORIES ${TEST_SRC_DIR}/data)

      target_include_directories(extensions_test PRIVATE ${spm_INCLUDE_DIRS})

      target_compile_definitions(extensions_test PUBLIC ${OCOS_COMPILE_DEFINITIONS})
      if(use_extensions_shared_library)
        target_compile_definitions(extensions_test PUBLIC ORT_EXTENSIONS_UNIT_TEST_USE_EXTENSIONS_SHARED_LIBRARY)
      endif()

      # FUTURE: This is required to use the ORT C++ API with delayed init which must be done conditionally using
      # ifdef OCOS_BUILD_SHARED in RegisterCustomOps and where onnxruntime_cxx_api.h is included .
      # ---
      # We have to remove the OCOS_BUILD_SHARED when building the test code. It is used to delay population of the
      # ORT api pointer until RegisterCustomOps is called, but the test code needs to create an ORT env which requires
      # the pointer to exist.
      # set(test_compile_definitions ${OCOS_COMPILE_DEFINITIONS})
      # remove(test_compile_definitions "OCOS_SHARED_LIBRARY")
      # target_compile_definitions(extensions_test PUBLIC ${test_compile_definitions})

      # Copy onnxruntime DLL files into the same directory as the test binary.
      if(WIN32)
        file(TO_CMAKE_PATH "${ONNXRUNTIME_LIB_DIR}/*" ONNXRUNTIME_LIB_FILEPATTERN)
        file(GLOB ONNXRUNTIME_LIB_FILES CONFIGURE_DEPENDS "${ONNXRUNTIME_LIB_FILEPATTERN}")
        add_custom_command(
          TARGET extensions_test POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ONNXRUNTIME_LIB_FILES} $<TARGET_FILE_DIR:extensions_test>)
      endif()

      # Copy onnxruntime shared library to known location for easy access, e.g., for adb push to emulator or device.
      if(ANDROID)
        add_custom_command(
          TARGET extensions_test POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ONNXRUNTIME} ${CMAKE_BINARY_DIR}/lib
        )
      endif()

      if (OCOS_ENABLE_C_API)
        # avoid copying the same data directory at the same time.
        add_dependencies(extensions_test pp_api_test)
      endif()
    endblock()
  endif()
endif()
