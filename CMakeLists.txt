cmake_minimum_required(VERSION 3.20)
project(cpp_transformer VERSION 0.1.0 LANGUAGES CXX)

option(CT_BUILD_TESTS "Build the test suite" ON)
option(CT_BUILD_TOOLS "Build the CLI and benchmark tools" ON)
option(CT_ENABLE_NATIVE "Compile with -march=native where supported" OFF)
option(CT_ENABLE_OPENMP "Parallelize independent matmul output tiles with OpenMP" OFF)
option(CT_ENABLE_AVX2 "Use AVX2/FMA in the matmul inner loop (requires an AVX2 CPU)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(ct
  src/tensor.cpp
  src/ops.cpp
  src/tensor_file.cpp
  src/tokenizer.cpp
  src/model.cpp
  src/autograd.cpp
  src/train.cpp
)
target_include_directories(ct PUBLIC include)
target_compile_features(ct PUBLIC cxx_std_20)

if(CT_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(ct PUBLIC OpenMP::OpenMP_CXX)
endif()

if(CT_ENABLE_AVX2)
  if(MSVC)
    set_source_files_properties(src/ops.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/ops.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

if(MSVC)
  target_compile_options(ct PRIVATE /W4 /permissive-)
else()
  target_compile_options(ct PRIVATE -Wall -Wextra -Wpedantic)
  if(CT_ENABLE_NATIVE)
    target_compile_options(ct PRIVATE -march=native)
  endif()
endif()

if(CT_BUILD_TOOLS)
  add_executable(ct_cli tools/main.cpp)
  target_link_libraries(ct_cli PRIVATE ct)
endif()

if(CT_BUILD_TESTS)
  enable_testing()
  add_executable(ct_tests
    tests/test_main.cpp
    tests/test_tensor.cpp
    tests/test_ops.cpp
    tests/test_model.cpp
    tests/test_cache.cpp
    tests/test_train.cpp
    tests/test_numerics.cpp
  )
  target_link_libraries(ct_tests PRIVATE ct)
  target_compile_definitions(ct_tests PRIVATE CT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME ct_tests COMMAND ct_tests)
endif()

install(TARGETS ct_cli RUNTIME DESTINATION bin)
