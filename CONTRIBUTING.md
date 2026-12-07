# Contributing

This repository is a small, readable C++ Transformer implementation. Changes should keep the code and the numerical checks understandable without a framework.

## Before you change code

Build the default configuration:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure
    ./build/ct_tests

The test binary should report 52 tests and 0 failures. If you touch the matmul path, also build with the optional backends you are changing:

    cmake -S . -B build-avx2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCT_ENABLE_AVX2=ON
    cmake --build build-avx2
    ctest --test-dir build-avx2 --output-on-failure

OpenMP is enabled with -DCT_ENABLE_OPENMP=ON. The default build must remain single-threaded and free of AVX2/FMA instructions.

## Numerical changes

- Keep the PyTorch fixtures independent of the C++ implementation. Do not share helper code that defines the operation being tested.
- State the tolerance in the test or the pull request, and report the maximum absolute and relative error.
- Do not weaken an assertion or delete a failing test to make a change pass. If the expected behavior changes, explain why and update the fixture deliberately.
- Cover non-contiguous inputs, storage offsets, and boundary shapes when the change affects tensor layout or matmul.

## Documentation

The four READMEs (README.md, README.zh-CN.md, README.zh-Hant.md, README.ja.md) must agree on build commands, test counts, benchmarks, and limitations. Update the localized text rather than copying English verbatim. docs/numerics.md and docs/architecture.md are the technical sources of truth for their subjects.

## Reporting a bug

Include:

- the command you ran and the full error output;
- the build configuration (default, AVX2, OpenMP);
- compiler and CMake versions, and the CPU model for performance issues;
- the smallest input that reproduces the problem, if you can reduce it.

Performance reports need the hardware, thread count, warm-up, iteration count, and the raw timings. A single timing without that context is not a benchmark.

## Pull requests

Keep one change per pull request. Explain the mechanism, not only the result. Do not add a dependency or an abstraction layer unless the change has a concrete consumer in this repository.

By contributing, you agree that your contribution is licensed under the repository's MIT license.