cmake_minimum_required(VERSION 3.20)
project(EdgeInfer VERSION 0.1.0 LANGUAGES CXX)
option(EDGEINFER_BUILD_TESTS "Build tests" ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(edgeinfer_gguf
    src/formats/gguf/gguf_reader.cpp
    src/formats/gguf/gguf_loader.cpp
    src/platform/mapped_file.cpp
    src/platform/trace.cpp)
target_include_directories(edgeinfer_gguf PUBLIC include)
target_compile_definitions(edgeinfer_gguf PRIVATE EDGEINFER_BUILDING_LIBRARY=1)
if(MSVC)
  target_compile_options(edgeinfer_gguf PRIVATE /W4 /permissive-)
else()
  target_compile_options(edgeinfer_gguf PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()

add_executable(edgeinfer-inspect src/tools/gguf_inspect.cpp)
target_link_libraries(edgeinfer-inspect PRIVATE edgeinfer_gguf)

if(EDGEINFER_BUILD_TESTS)
  enable_testing()
  add_executable(gguf_loader_tests tests/gguf_loader_tests.cpp)
  target_link_libraries(gguf_loader_tests PRIVATE edgeinfer_gguf)
  add_test(NAME gguf_loader_tests COMMAND gguf_loader_tests)
endif()
