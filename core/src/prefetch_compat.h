#ifndef PREFETCH_COMPAT_H
#define PREFETCH_COMPAT_H

// Cross-platform memory prefetching.
//
// prefetch_t0 to prefetch_nta prefetch the cache line of an address for a
// read, with a decreasing temporal locality: T0 into all the cache levels,
// NTA with a minimal cache pollution. prefetch_hint(addr, hint) takes the
// locality as one of the PREFETCH_* constants.
//
// - GCC and Clang, on any architecture: __builtin_prefetch, whose locality
//   argument (3 to 0) matches the x86 hints T0 to NTA
// - MSVC on x86 and x64: _mm_prefetch
// - MSVC on ARM64: __prefetch, which has no locality argument
// - other compilers: no-op

#if defined(__GNUC__) || defined(__clang__)
    #define PREFETCH_T0 3
    #define PREFETCH_T1 2
    #define PREFETCH_T2 1
    #define PREFETCH_NTA 0
    #define prefetch_hint(addr, hint) \
        __builtin_prefetch((const void*)(addr), 0, (hint))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    #include <xmmintrin.h>
    #define PREFETCH_T0 _MM_HINT_T0
    #define PREFETCH_T1 _MM_HINT_T1
    #define PREFETCH_T2 _MM_HINT_T2
    #define PREFETCH_NTA _MM_HINT_NTA
    #define prefetch_hint(addr, hint) _mm_prefetch((const char*)(addr), (hint))
#elif defined(_MSC_VER) && defined(_M_ARM64)
    #include <intrin.h>
    #define PREFETCH_T0 0
    #define PREFETCH_T1 0
    #define PREFETCH_T2 0
    #define PREFETCH_NTA 0
    #define prefetch_hint(addr, hint) __prefetch((const void*)(addr))
#else
    #define PREFETCH_T0 0
    #define PREFETCH_T1 0
    #define PREFETCH_T2 0
    #define PREFETCH_NTA 0
    #define prefetch_hint(addr, hint) ((void)(addr))
#endif

#define prefetch_t0(addr) prefetch_hint((addr), PREFETCH_T0)
#define prefetch_t1(addr) prefetch_hint((addr), PREFETCH_T1)
#define prefetch_t2(addr) prefetch_hint((addr), PREFETCH_T2)
#define prefetch_nta(addr) prefetch_hint((addr), PREFETCH_NTA)

#endif // PREFETCH_COMPAT_H
