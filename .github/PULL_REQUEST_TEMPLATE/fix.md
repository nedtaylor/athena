# Support Fix Merge: <compiler/tool name>

## Summary

This pull request merges the support fix branch `<fix-branch>` into `development`.

It restores and/or extends support for:

* Brief description of the compiler/tool/platform
* Version(s) or configuration(s) affected
* What was broken or unsupported before this change
* Any important design decisions

---

## Type of Change

* [ ] Support fix (restore/repair existing support)
* [ ] New compiler/tool support
* [ ] Version compatibility update
* [ ] Configuration or flag handling
* [ ] Bug fix
* [ ] Documentation update
* [ ] Other (describe below)

---

## Affected Compiler / Tool

| Item | Details |
|------|---------|
| Name | <e.g. GCC, Clang, MSVC, NVCC> |
| Version(s) | <e.g. 12.x, 13.1+, latest> |
| Platform(s) | <e.g. Linux x86_64, Windows, macOS> |
| Configuration | <e.g. flags, build system, standard level> |

---

## Implementation Details

Describe the main technical aspects of the fix:

* What was failing and why (compiler diagnostic, misdetection, wrong flags, etc.)
* Key changes to detection, configuration, or codegen
* New modules or files added
* Major modifications to existing code
* Any assumptions or limitations

---

## Testing

Describe how the fix was validated.

* [ ] Unit tests added or updated
* [ ] Existing tests pass
* [ ] Manual build/compile performed with affected compiler
* [ ] CI matrix updated to include this compiler/version
* [ ] Example scripts verified

Testing notes:

* Which compiler versions were exercised
* Commands used (e.g. `cmake -DCMAKE_CXX_COMPILER=...`)
* Any platform-specific test runs

---

## Performance Impact

* [ ] No significant performance impact
* [ ] Performance improved
* [ ] Performance impact expected (explain below)

Explanation (if relevant):

---

## Documentation

* [ ] Documentation updated (supported compilers table, requirements)
* [ ] CI/build documentation updated
* [ ] Examples added or updated
* [ ] No documentation changes required

---

## Backwards Compatibility

* [ ] Fully backwards compatible
* [ ] Minor behaviour changes
* [ ] Breaking change (explain below)

Details:

---

## Checklist

* [ ] Code compiles successfully with the affected compiler
* [ ] All tests pass
* [ ] No regressions introduced
* [ ] Code follows project style guidelines
* [ ] Commit messages are clear
* [ ] Branch rebased on latest `development`
* [ ] CI matrix updated if a new compiler/version is added
* [ ] If branch goal is singular, consider using squash merge to keep history clean

---

## Notes for Reviewers

* Areas requiring careful review (e.g. version detection logic, flag selection)
* Potential edge cases (older versions, cross-compilation, OS-specific behaviour)
* Known limitations (unsupported flags, partially tested configurations)
