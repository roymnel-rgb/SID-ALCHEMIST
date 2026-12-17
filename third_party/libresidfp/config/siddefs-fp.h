// Hand-written equivalent of the autoconf output for GCC/Clang on x86-64.
#ifndef SIDDEFS_FP_H
#define SIDDEFS_FP_H
#define RESIDFP_BRANCH_HINTS 1
#define HAVE_BUILTIN_EXPECT 1
#if RESIDFP_BRANCH_HINTS && HAVE_BUILTIN_EXPECT
#  define likely(x)      __builtin_expect(!!(x), 1)
#  define unlikely(x)    __builtin_expect(!!(x), 0)
#else
#  define likely(x)      (x)
#  define unlikely(x)    (x)
#endif
extern "C"
{
#ifndef __VERSION_CC__
extern const char* residfp_version_string;
#else
const char* residfp_version_string = "1.3.0";
#endif
}
#define RESIDFP_INLINING 1
#define RESIDFP_INLINE inline
#endif
