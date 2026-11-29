/*
 * Memory allocation of the large arrays of the kernels, with huge pages.
 *
 * Usage:
 *   void* ptr = thp_alloc(size);           // or thp_alloc_array(count, elsize)
 *   thp_free(ptr, size);                   // the same size
 *
 * - Small blocks (below THP_THRESHOLD) are aligned to a cache line (64 bytes),
 *   on every platform and in every build: the 4-ary heap relies on it to keep
 *   the 4 children of a node in one line.
 * - With USE_LARGE_PAGES defined, the large blocks are mapped from the OS: on
 *   Linux with mmap, aligned to 2 MB and advised to use transparent huge pages
 *   (MADV_HUGEPAGE), on Windows with VirtualAlloc and MEM_LARGE_PAGES when the
 *   process may lock memory. These reduce the TLB misses of the random
 *   accesses to the arrays of large graphs.
 *
 * The allocator of a block only depends on its size, below or above
 * THP_THRESHOLD, so that thp_free, which is given the same size, releases it
 * with the matching function. A large allocation which fails returns NULL,
 * there is no fallback to malloc: thp_free would not know which function to
 * call. thp_alloc(0) returns a valid (non-NULL) block, like a 1 byte one.
 */

#ifndef MEMORY_ALLOC_H
#define MEMORY_ALLOC_H

#include <stdint.h>
#include <stdlib.h>

/* Threshold for using huge pages (2MB) */
#define THP_THRESHOLD ((size_t)2 * 1024 * 1024)

/* Alignment of the small blocks: a cache line */
#define THP_SMALL_ALIGNMENT 64

/* ------------------------------------------------------------------------ */
/* Small blocks: cache line aligned                                         */
/* ------------------------------------------------------------------------ */

#ifdef _WIN32
#include <malloc.h>

static inline void* thp_small_alloc(size_t size) {
    return _aligned_malloc(size ? size : 1, THP_SMALL_ALIGNMENT);
}

static inline void thp_small_free(void* ptr) {
    _aligned_free(ptr);
}

#else

static inline void* thp_small_alloc(size_t size) {
    void* ptr = NULL;
    if (posix_memalign(&ptr, THP_SMALL_ALIGNMENT, size ? size : 1) != 0) {
        return NULL;
    }
    return ptr;
}

static inline void thp_small_free(void* ptr) {
    free(ptr);
}

#endif /* _WIN32 */

/* ------------------------------------------------------------------------ */
/* Large blocks                                                             */
/* ------------------------------------------------------------------------ */

#ifdef USE_LARGE_PAGES

#ifdef _WIN32
/* Windows implementation */
#include <windows.h>

/* Whether the process may allocate large pages: SeLockMemoryPrivilege is
   enabled once per process (per extension module, as each one has its own
   copy of this static state), the first time a large block is allocated. */
static INIT_ONCE thp_large_pages_once = INIT_ONCE_STATIC_INIT;
static int thp_large_pages_enabled = 0;

static BOOL CALLBACK thp_enable_large_pages(PINIT_ONCE once, PVOID param,
                                            PVOID* context) {
    HANDLE hToken;
    TOKEN_PRIVILEGES tp;
    BOOL result;
    (void)once;
    (void)param;
    (void)context;

    if (!OpenProcessToken(GetCurrentProcess(),
                          TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hToken)) {
        return TRUE;
    }
    if (!LookupPrivilegeValue(NULL, SE_LOCK_MEMORY_NAME,
                              &tp.Privileges[0].Luid)) {
        CloseHandle(hToken);
        return TRUE;
    }
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    result = AdjustTokenPrivileges(hToken, FALSE, &tp, 0, NULL, NULL);
    thp_large_pages_enabled =
        result && GetLastError() != ERROR_NOT_ALL_ASSIGNED;
    CloseHandle(hToken);
    return TRUE;
}

static inline void* thp_large_alloc(size_t size) {
    void* ptr = NULL;
    SIZE_T large_page_size;

    InitOnceExecuteOnce(&thp_large_pages_once, thp_enable_large_pages, NULL,
                        NULL);
    if (thp_large_pages_enabled) {
        large_page_size = GetLargePageMinimum();
        if (large_page_size > 0) {
            /* Round up to the large page size */
            size_t aligned_size =
                (size + large_page_size - 1) & ~(large_page_size - 1);
            ptr = VirtualAlloc(NULL, aligned_size,
                               MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                               PAGE_READWRITE);
        }
    }
    if (!ptr) {
        /* Fallback: VirtualAlloc without large pages, committed lazily */
        ptr = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE,
                           PAGE_READWRITE);
    }
    return ptr;
}

static inline void thp_large_free(void* ptr, size_t size) {
    (void)size;
    VirtualFree(ptr, 0, MEM_RELEASE);
}

#else
/* Linux and macOS implementation */
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static inline void* thp_large_alloc(size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    /* A huge page must be aligned to 2 MB: the mapping is over-allocated by
       2 MB, then trimmed to an aligned block. Otherwise, only the aligned
       interior of the block could use huge pages. */
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t used = (size + page - 1) & ~(page - 1);
    size_t length = used + THP_THRESHOLD;
    char* raw;
    char* ptr;
    size_t head, tail;

    if (length < size) {
        return NULL; /* overflow */
    }
    raw = (char*)mmap(NULL, length, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return NULL;
    }
    ptr = (char*)(((uintptr_t)raw + THP_THRESHOLD - 1) &
                  ~(uintptr_t)(THP_THRESHOLD - 1));
    head = (size_t)(ptr - raw);
    tail = length - head - used;
    if (head) {
        munmap(raw, head);
    }
    if (tail) {
        munmap(ptr + used, tail);
    }
    /* A hint: the result is ignored, the block is valid either way */
    madvise(ptr, used, MADV_HUGEPAGE);
    return ptr;
#else
    void* ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return ptr == MAP_FAILED ? NULL : ptr;
#endif
}

static inline void thp_large_free(void* ptr, size_t size) {
    munmap(ptr, size);
}

#endif /* _WIN32 */

static inline void* thp_alloc(size_t size) {
    if (size < THP_THRESHOLD) {
        return thp_small_alloc(size);
    }
    return thp_large_alloc(size);
}

static inline void thp_free(void* ptr, size_t size) {
    if (!ptr) {
        return;
    }
    if (size < THP_THRESHOLD) {
        thp_small_free(ptr);
    } else {
        thp_large_free(ptr, size);
    }
}

#else /* USE_LARGE_PAGES not defined */

static inline void* thp_alloc(size_t size) {
    return thp_small_alloc(size);
}

static inline void thp_free(void* ptr, size_t size) {
    (void)size;
    if (ptr) {
        thp_small_free(ptr);
    }
}

#endif /* USE_LARGE_PAGES */

/* Allocation of an array of count elements of elsize bytes: NULL if the size
   overflows size_t. The array is released with thp_free(ptr, count * elsize). */
static inline void* thp_alloc_array(size_t count, size_t elsize) {
    if (elsize && count > SIZE_MAX / elsize) {
        return NULL;
    }
    return thp_alloc(count * elsize);
}

#endif /* MEMORY_ALLOC_H */
