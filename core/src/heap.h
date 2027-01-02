/*
 * 4-ary min-heap, inlined into the calling file.
 *
 * This is the heap used by Dijkstra's algorithm, with or without the
 * decrease-key operation, by A* and by the bidirectional Dijkstra. It is an
 * implicit 4-ary min-heap, zero-based.
 *
 * Layout
 * ------
 *
 * - The heap is an array of HeapNode (key, vertex index). The keys live in the
 *   heap itself, so that comparing the children of a node only reads the heap
 *   array, which is small and stays in the CPU cache, and never the per-vertex
 *   arrays.
 * - With decrease-key, pos[v] is the heap index of vertex v. It is only
 *   meaningful while v is in the heap, and does not need to be initialized.
 *   Without decrease-key, the functions are given a NULL pos: the test is
 *   removed by the compiler once they are inlined.
 * - The heap pointer is offset by HEAP_OFFSET nodes from the start of the
 *   allocation, which is cache-line aligned: the 4 children of any node share
 *   a single 64-byte cache line.
 * - Sentinels: the HEAP_SENTINELS nodes that follow the last node of the heap
 *   hold a key that is not smaller than any real key. A group of children can
 *   then always be read as 4 keys, without testing how many of them exist.
 *   This is maintained when the heap size changes:
 *     after size -= 1 : heap[size].key = DBL_MAX
 *     after size += 1 : heap[size + HEAP_SENTINELS - 1].key = DBL_MAX
 * - An allocation of capacity `capacity` holds capacity + HEAP_PAD nodes. The
 *   heap grows when size == capacity.
 *
 * After inlining, the compiler keeps the fields of the MinHeap struct in
 * registers, as it would with local variables.
 *
 * Why the child selection is branch-free
 * --------------------------------------
 *
 * Which of the 4 children holds the smallest key is close to random, so a
 * compare-and-branch selection is mispredicted most of the time. The selection
 * below is written with arithmetic only (two comparisons in parallel, then a
 * final one), which the compilers turn into flag/min instructions. On the USA
 * road network this accounts for most of the speed-up over the previous heaps.
 */

#ifndef EDSGER_HEAP_H
#define EDSGER_HEAP_H

#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "memory_alloc.h"
#include "prefetch_compat.h"

/* The hot functions must be inlined: a NULL `pos` is then known at compile time,
   and the heap stays in registers. Clang does not do it by itself when they are
   called from several places, which costs up to 9% with decrease-key. */
#if defined(__GNUC__) || defined(__clang__)
#define HEAP_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define HEAP_INLINE static __forceinline
#else
#define HEAP_INLINE static inline
#endif

#define HEAP_OFFSET 3
#define HEAP_SENTINELS 3
#define HEAP_PAD 8

typedef struct {
    double key;
    uint32_t vert;
} HeapNode;

typedef struct {
    HeapNode* base;  /* start of the allocation */
    HeapNode* nodes; /* heap array: base + HEAP_OFFSET */
    size_t size;     /* number of nodes */
    size_t capacity; /* maximum number of nodes before the heap grows */
} MinHeap;

/* Allocate the nodes of a heap: NULL if it fails, or if the size overflows. The
   capacity of an allocated heap can then be doubled without overflow. */
static inline HeapNode* heap_alloc(size_t capacity) {
    if (capacity > SIZE_MAX / sizeof(HeapNode) - HEAP_PAD) {
        return NULL;
    }
    return (HeapNode*)thp_alloc_array(capacity + HEAP_PAD, sizeof(HeapNode));
}

/* Free the nodes of a heap, given its capacity at allocation time. */
static inline void heap_free(HeapNode* base, size_t capacity) {
    thp_free(base, (capacity + HEAP_PAD) * sizeof(HeapNode));
}

/* Initialize an empty heap, with a capacity of at least 1. Returns 0, or -1 if
   the allocation failed (h->base is then NULL). */
static inline int heap_init(MinHeap* h, size_t capacity) {
    size_t i;

    h->capacity = capacity > 0 ? capacity : 1;
    h->size = 0;
    h->nodes = NULL;
    h->base = heap_alloc(h->capacity);
    if (h->base == NULL) {
        return -1;
    }
    h->nodes = h->base + HEAP_OFFSET;
    for (i = 0; i < HEAP_SENTINELS; i++) {
        h->nodes[i].key = DBL_MAX;
    }
    return 0;
}

/* Free a heap initialized by heap_init, or with h->base NULL. */
static inline void heap_release(MinHeap* h) {
    if (h->base != NULL) {
        heap_free(h->base, h->capacity);
        h->base = NULL;
        h->nodes = NULL;
    }
}

/*
 * Fill the hole left at the root with the element (key, vert) and restore the
 * heap order. `size` is the number of nodes, hole included: it is not 0.
 */
HEAP_INLINE void sift_down(HeapNode* heap, uint32_t* pos, size_t size,
                           double key, uint32_t vert) {
    size_t i = 0; /* hole index */
    size_t c = 1; /* index of the first child of the hole */
    size_t m, a, b;
    const HeapNode* p;
    double k0, k1, k2, k3, ka, kb, km;

    while (c < size) {
        p = &heap[c];

        /* get the 16 grandchildren on their way (4 cache lines) */
        prefetch_t0(&heap[4 * c + 1]);
        prefetch_t0(&heap[4 * c + 5]);
        prefetch_t0(&heap[4 * c + 9]);
        prefetch_t0(&heap[4 * c + 13]);

        /* branch-free selection of the smallest child */
        k0 = p[0].key;
        k1 = p[1].key;
        k2 = p[2].key;
        k3 = p[3].key;
        a = (size_t)(k1 < k0);
        ka = k1 < k0 ? k1 : k0;
        b = 2 + (size_t)(k3 < k2);
        kb = k3 < k2 ? k3 : k2;
        km = kb < ka ? kb : ka;
        m = c + (a ^ ((a ^ b) & ((size_t)0 - (size_t)(kb < ka))));

        if (km < key) {
            /* move the smallest child up into the hole */
            heap[i] = heap[m];
            if (pos != NULL) {
                pos[heap[i].vert] = (uint32_t)i;
            }
            i = m;
            c = 4 * m + 1;
        } else {
            break;
        }
    }

    heap[i].key = key;
    heap[i].vert = vert;
    if (pos != NULL) {
        pos[vert] = (uint32_t)i;
    }
}

/*
 * Place the element (key, vert) at the heap index i, or above, and restore the
 * heap order. This is both the insert operation (i is the first free index) and
 * the decrease-key operation (i is the current index of the vertex). The key
 * must not be larger than those found below i.
 */
HEAP_INLINE void sift_up(HeapNode* heap, uint32_t* pos, size_t i, double key,
                         uint32_t vert) {
    size_t j;

    while (i > 0) {
        j = (i - 1) >> 2;
        if (heap[j].key > key) {
            /* move the parent down into the hole */
            heap[i] = heap[j];
            if (pos != NULL) {
                pos[heap[i].vert] = (uint32_t)i;
            }
            i = j;
        } else {
            break;
        }
    }

    heap[i].key = key;
    heap[i].vert = vert;
    if (pos != NULL) {
        pos[vert] = (uint32_t)i;
    }
}

/* Remove the element with the smallest key, and return it. The heap must not
   be empty. */
HEAP_INLINE HeapNode heap_pop(MinHeap* h, uint32_t* pos) {
    HeapNode root = h->nodes[0];
    HeapNode last;

    h->size -= 1;
    last = h->nodes[h->size];
    h->nodes[h->size].key = DBL_MAX;
    if (h->size > 0) {
        sift_down(h->nodes, pos, h->size, last.key, last.vert);
    }
    return root;
}

/* Insert an element, doubling the capacity of the heap if it is full. Returns
   0, or -1 if the heap could not grow, in which case it is unchanged. */
HEAP_INLINE int heap_push(MinHeap* h, uint32_t* pos, double key,
                          uint32_t vert) {
    size_t i;

    if (h->size == h->capacity) {
        HeapNode* base = heap_alloc(2 * h->capacity);
        if (base == NULL) {
            return -1;
        }
        /* sentinels included */
        memcpy(base, h->base, (h->capacity + HEAP_PAD) * sizeof(HeapNode));
        heap_free(h->base, h->capacity);
        h->base = base;
        h->nodes = base + HEAP_OFFSET;
        h->capacity *= 2;
    }
    i = h->size;
    h->size += 1;
    h->nodes[h->size + HEAP_SENTINELS - 1].key = DBL_MAX;
    sift_up(h->nodes, pos, i, key, vert);
    return 0;
}

#endif /* EDSGER_HEAP_H */
