cmake_minimum_required(VERSION 3.20)
project(Bluey VERSION 0.2.0 LANGUAGES CXX)

option(BLUEY_BUILD_TESTS "Build Bluey tests" ON)
option(BLUEY_FETCH_SPDLOG "Fetch spdlog when no package is installed (requires network access)" OFF)
option(BLUEY_USE_GGML "Use GGML's authoritative tensor type/block-size definitions when available" ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(spdlog CONFIG QUIET)
if(NOT TARGET spdlog::spdlog AND BLUEY_FETCH_SPDLOG)
  include(FetchContent)
  set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
  set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(spdlog GIT_REPOSITORY https://github.com/gabime/spdlog.git GIT_TAG v1.15.3 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(spdlog)
endif()
if(TARGET spdlog::spdlog)
  set(BLUEY_HAS_SPDLOG TRUE)
else()
  set(BLUEY_HAS_SPDLOG FALSE)
  message(STATUS "Bluey: spdlog not found; building the minimal stderr fallback. Install spdlog to use the spdlog backend, or enable BLUEY_FETCH_SPDLOG with network access.")
endif()

add_library(bluey_core
  src/formats/gguf/gguf_reader.cpp
  src/formats/gguf/gguf_loader.cpp
  src/model/tensor_catalog.cpp
  src/platform/mapped_file.cpp
  src/platform/trace.cpp)
add_library(Bluey::Core ALIAS bluey_core)
target_compile_features(bluey_core PUBLIC cxx_std_20)
target_include_directories(bluey_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(BLUEY_HAS_SPDLOG)
  target_link_libraries(bluey_core PRIVATE spdlog::spdlog)
  target_compile_definitions(bluey_core PRIVATE BLUEY_HAS_SPDLOG=1)
endif()
target_compile_definitions(bluey_core PRIVATE BLUEY_BUILDING_LIBRARY=1)

if(BLUEY_USE_GGML)
  find_path(BLUEY_GGML_INCLUDE_DIR ggml.h)
  find_library(BLUEY_GGML_LIBRARY NAMES ggml-base ggml)
  if(BLUEY_GGML_INCLUDE_DIR AND BLUEY_GGML_LIBRARY)
    target_include_directories(bluey_core PRIVATE ${BLUEY_GGML_INCLUDE_DIR})
    target_link_libraries(bluey_core PRIVATE ${BLUEY_GGML_LIBRARY})
    target_compile_definitions(bluey_core PRIVATE BLUEY_HAS_GGML=1)
    message(STATUS "Bluey: using GGML type/block metadata from ${BLUEY_GGML_INCLUDE_DIR}")
  else()
    message(STATUS "Bluey: GGML not found; using Bluey's validated fallback type table. Set BLUEY_GGML_INCLUDE_DIR and BLUEY_GGML_LIBRARY to enable the GGML adapter.")
  endif()
endif()

if(MSVC)
  target_compile_options(bluey_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(bluey_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

add_executable(bluey-inspect src/tools/gguf_inspect.cpp)
target_link_libraries(bluey-inspect PRIVATE Bluey::Core)

if(BLUEY_BUILD_TESTS)
  enable_testing()
  add_executable(bluey_tests tests/bluey_tests.cpp)
  target_link_libraries(bluey_tests PRIVATE Bluey::Core)
  add_test(NAME bluey_tests COMMAND bluey_tests)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(BLUEY_CONFIG_NEEDS_SPDLOG ${BLUEY_HAS_SPDLOG})
configure_package_config_file(cmake/BlueyConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/BlueyConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Bluey)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/BlueyConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(TARGETS bluey_core EXPORT BlueyTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/bluey DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT BlueyTargets NAMESPACE Bluey:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Bluey)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/BlueyConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/BlueyConfigVersion.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Bluey)
