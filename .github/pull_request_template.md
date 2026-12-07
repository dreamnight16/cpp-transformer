## What changed

<!-- One or two sentences. Name the operation or module, not the file list. -->

## Why

<!-- The problem this solves. For numerical changes, name the reference and the invariant. -->

## Verification

- [ ] cmake --build build passes
- [ ] ctest --test-dir build --output-on-failure passes
- [ ] ./build/ct_tests reports 52 tests, 0 failed
- [ ] AVX2/OpenMP build tested if those paths changed

Commands and output:

    <paste the commands and their output>

## Checklist

- [ ] Default build is still single-threaded and has no AVX2/FMA requirement
- [ ] No test assertion was weakened or removed
- [ ] Four READMEs and docs/numerics.md are consistent if behavior changed
- [ ] No build directory, dataset, model weight, or credential is included