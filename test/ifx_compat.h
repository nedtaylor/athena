#ifndef ATHENA_TEST_IFX_COMPAT_H
#define ATHENA_TEST_IFX_COMPAT_H
#ifdef __INTEL_LLVM_COMPILER
#define IFX_TEST_SAVE , save
#else
#define IFX_TEST_SAVE
#endif
#endif
