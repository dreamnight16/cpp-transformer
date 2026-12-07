cmake_minimum_required(VERSION 3.20)
project(cpp_transformer VERSION 0.1.0 LANGUAGES CXX)

option(CT_BUILD_TESTS "Build the test suite" ON)
option(CT_BUILD_TOOLS "Build the CLI and benchmark tools" ON)
option(CT_ENABLE_NATIVE "Compile with -march=native where supported" OFF)
option(CT_ENABLE_OPENMP "Parallelize independent matmul output tiles with OpenMP" OFF)
option(CT_ENABLE_AVX2 "Build the runtime-dispatched AVX2/FMA matmul kernel" ON)
option(CT_ENABLE_BLAS "Use CBLAS for eligible contiguous matmuls" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The AVX2 kernel is a separate translation unit so the rest of the library
# stays baseline x86 and the kernel is selected at runtime. Turning this option
# ON does not require the build machine to support AVX2.
set(CT_AVX2_ACTIVE OFF)
if(CT_ENABLE_AVX2)
  if(MSVC)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|X86|i.86)$")
      set(CT_AVX2_ACTIVE ON)
    else()
      message(STATUS "CT_ENABLE_AVX2=ON ignored on processor ${CMAKE_SYSTEM_PROCESSOR}; scalar matmul only")
    endif()
  else()
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" CT_COMPILER_HAS_AVX2_FLAG)
    check_cxx_compiler_flag("-mfma" CT_COMPILER_HAS_FMA_FLAG)
    if(CT_COMPILER_HAS_AVX2_FLAG AND CT_COMPILER_HAS_FMA_FLAG)
      set(CT_AVX2_ACTIVE ON)
    else()
      message(STATUS "CT_ENABLE_AVX2=ON ignored: compiler lacks -mavx2 or -mfma; scalar matmul only")
    endif()
  endif()
endif()

set(CT_BLAS_ACTIVE OFF)
if(CT_ENABLE_BLAS)
  find_path(CT_CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas)
  find_library(CT_CBLAS_LIBRARY NAMES openblas cblas)
  if(NOT CT_CBLAS_INCLUDE_DIR OR NOT EXISTS "${CT_CBLAS_INCLUDE_DIR}/cblas.h"
     OR NOT CT_CBLAS_LIBRARY OR NOT EXISTS "${CT_CBLAS_LIBRARY}")
    message(FATAL_ERROR
      "CT_ENABLE_BLAS=ON but CBLAS was not found. Pass -DCT_CBLAS_INCLUDE_DIR=<dir containing cblas.h> and -DCT_CBLAS_LIBRARY=<cblas library>, or add the MSYS2 UCRT64 prefix to CMAKE_PREFIX_PATH.")
  endif()
  set(CT_BLAS_ACTIVE ON)
endif()

set(CT_SOURCES
  src/tensor.cpp
  src/ops.cpp
  src/tensor_file.cpp
  src/tokenizer.cpp
  src/model.cpp
  src/autograd.cpp
  src/train.cpp
)
if(CT_AVX2_ACTIVE)
  list(APPEND CT_SOURCES src/ops_avx2.cpp)
endif()
add_library(ct ${CT_SOURCES})
target_include_directories(ct PUBLIC include)
target_compile_features(ct PUBLIC cxx_std_20)

if(CT_BLAS_ACTIVE)
  target_include_directories(ct PRIVATE ${CT_CBLAS_INCLUDE_DIR})
  target_link_libraries(ct PRIVATE ${CT_CBLAS_LIBRARY})
  target_compile_definitions(ct PRIVATE CT_HAVE_BLAS=1)
endif()

if(CT_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(ct PUBLIC OpenMP::OpenMP_CXX)
endif()

if(CT_AVX2_ACTIVE)
  target_compile_definitions(ct PRIVATE CT_HAVE_AVX2=1)
  if(MSVC)
    set_source_files_properties(src/ops_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/ops_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
  set_source_files_properties(src/ops_avx2.cpp PROPERTIES COMPILE_DEFINITIONS "CT_MATMUL_AVX2=1")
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
  if(CT_AVX2_ACTIVE)
    # Exercise the same numeric suite through both dispatch branches. The
    # dispatch test asserts that the selected kernel matches the environment.
    add_test(NAME ct_tests_scalar COMMAND ct_tests)
    set_tests_properties(ct_tests_scalar PROPERTIES ENVIRONMENT "CT_DISABLE_AVX2=1")
    add_test(NAME ct_tests_invalid_avx2_env COMMAND ct_tests)
    set_tests_properties(ct_tests_invalid_avx2_env PROPERTIES ENVIRONMENT "CT_DISABLE_AVX2=maybe")
  endif()
endif()

install(TARGETS ct_cli RUNTIME DESTINATION bin)
