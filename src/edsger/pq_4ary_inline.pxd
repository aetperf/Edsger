"""
4-ary min-heap, inlined into the calling module.

This is the heap used by Dijkstra's algorithm, with (`dijkstra.pyx`) or
without (`dijkstra_nodec.pyx`) the decrease-key operation. It differs from
`pq_4ary_dec_0b` in its memory layout, not in its nature: it is still an
implicit 4-ary min-heap, zero-based.

Layout
------

- The heap is an array of `HeapNode` (key, vertex index). The keys live in
  the heap itself, so that comparing the children of a node only reads the
  heap array, which is small and stays in the CPU cache, and never the
  per-vertex arrays.
- With decrease-key, `pos[v]` is the heap index of vertex `v`. It is only
  meaningful while `v` is in the heap, and does not need to be initialized.
  Without decrease-key, the sift functions are given a NULL `pos`: the test
  is removed by the C compiler once the functions are inlined.
- The heap pointer is offset by `HEAP_OFFSET` nodes from the start of the
  allocation. When the allocation is cache-line aligned, which is the case of
  the large ones, the 4 children of any node share a single 64-byte cache
  line.
- Sentinels: the `HEAP_SENTINELS` nodes that follow the last node of the heap
  hold a key that is not smaller than any real key. A group of children can
  then always be read as 4 keys, without testing how many of them exist. The
  caller maintains this invariant when the heap size changes:

  - after `size -= 1` : `heap[size].key = sentinel_key`
  - after `size += 1` : `heap[size + HEAP_SENTINELS - 1].key = sentinel_key`

- An allocation of capacity `capacity` holds `capacity + HEAP_PAD` nodes. The
  heap grows when `size == capacity`.

The kernels use the heap through a `MinHeap` struct and the `heap_*`
functions below, which maintain the sentinel invariants and grow the
allocation. After inlining, the compiler keeps the struct fields in registers,
as it would with local variables.

Why the child selection is branch-free
--------------------------------------

Which of the 4 children holds the smallest key is close to random, so a
compare-and-branch selection is mispredicted most of the time. The selection
below is written with arithmetic only (two comparisons in parallel, then a
final one), which the compilers turn into flag/min instructions. On the USA
road network this accounts for most of the speed-up over the previous heaps.

cdef inline functions:

- heap_init
    Allocate an empty MinHeap.
- heap_release
    Free a MinHeap.
- heap_pop
    Remove and return the root of a MinHeap.
- heap_push
    Insert an element into a MinHeap, growing it if needed.
- heap_alloc
    Allocate a heap.
- heap_grow
    Move a heap into a larger allocation.
- heap_free
    Free a heap.
- sift_down
    Fill the hole left at the root with a given element.
- sift_up
    Place an element at a given heap index, or above.
"""

cimport numpy as cnp
from libc.string cimport memcpy

from edsger.commons cimport DTYPE_INF, DTYPE_t

# large pages / THP memory allocation support
cdef extern from "memory_alloc.h":
    void* thp_alloc(size_t size) nogil
    void* thp_alloc_array(size_t count, size_t elsize) nogil
    void thp_free(void* ptr, size_t size) nogil

# memory prefetching support
cdef extern from "prefetch_compat.h":
    void prefetch_t0(void*) nogil


cdef struct HeapNode:
    DTYPE_t key
    cnp.uint32_t vert

cdef enum:
    HEAP_OFFSET = 3
    HEAP_SENTINELS = 3
    HEAP_PAD = 8


cdef struct MinHeap:
    HeapNode* base  # start of the allocation
    HeapNode* nodes  # heap array: base + HEAP_OFFSET
    size_t size  # number of nodes
    size_t capacity  # maximum number of nodes before the heap grows


cdef inline HeapNode* heap_alloc(size_t capacity) noexcept nogil:
    """
    Allocate a heap.

    input
    =====
    * size_t capacity : maximum number of nodes in the heap

    output
    ======
    * HeapNode* : start of the allocation, or NULL. The heap array starts
      HEAP_OFFSET nodes further.
    """
    return <HeapNode*> thp_alloc_array(capacity + HEAP_PAD, sizeof(HeapNode))


cdef inline void heap_free(HeapNode* heap_base, size_t capacity) noexcept nogil:
    """
    Free a heap.

    input
    =====
    * HeapNode* heap_base : start of the allocation
    * size_t capacity : capacity given at allocation time
    """
    thp_free(heap_base, (capacity + HEAP_PAD) * sizeof(HeapNode))


cdef inline HeapNode* heap_grow(
        HeapNode* heap_base,
        size_t capacity,
        size_t capacity_new) noexcept nogil:
    """
    Move a heap into a larger allocation, sentinels included.

    input
    =====
    * HeapNode* heap_base : start of the current allocation
    * size_t capacity : current capacity
    * size_t capacity_new : new capacity

    output
    ======
    * HeapNode* : start of the new allocation, or NULL if the allocation
      failed, in which case the current one is left untouched.

    assumption
    ==========
    * capacity_new > capacity
    """
    cdef HeapNode* heap_base_new = heap_alloc(capacity_new)

    if heap_base_new != NULL:
        memcpy(heap_base_new, heap_base, (capacity + HEAP_PAD) * sizeof(HeapNode))
        heap_free(heap_base, capacity)

    return heap_base_new


cdef inline int heap_init(MinHeap* h, size_t capacity) noexcept nogil:
    """
    Allocate an empty heap, sentinels set.

    input
    =====
    * MinHeap* h : heap to initialize
    * size_t capacity : initial capacity, at least 1 is used

    output
    ======
    * int : 0 on success, -1 if the allocation failed (h.base is then NULL)
    """
    cdef size_t i

    h.capacity = capacity if capacity > 0 else 1
    h.size = 0
    h.base = heap_alloc(h.capacity)
    if h.base == NULL:
        h.nodes = NULL
        return -1
    h.nodes = h.base + HEAP_OFFSET
    for i in range(HEAP_SENTINELS):
        h.nodes[i].key = DTYPE_INF
    return 0


cdef inline void heap_release(MinHeap* h) noexcept nogil:
    """
    Free a heap, if it is allocated.

    input
    =====
    * MinHeap* h : heap, initialized by heap_init, or with h.base NULL
    """
    if h.base != NULL:
        heap_free(h.base, h.capacity)
        h.base = NULL
        h.nodes = NULL


cdef inline HeapNode heap_pop(MinHeap* h, cnp.uint32_t* pos) noexcept nogil:
    """
    Remove the root of the heap, the element with the smallest key, and
    return it.

    input
    =====
    * MinHeap* h : heap
    * cnp.uint32_t* pos : heap index of each vertex, or NULL if it is not
      tracked (no decrease-key)

    output
    ======
    * HeapNode : the removed root

    assumption
    ==========
    * h.size > 0
    """
    cdef HeapNode root = h.nodes[0], last

    h.size -= 1
    last = h.nodes[h.size]
    h.nodes[h.size].key = DTYPE_INF
    if h.size > 0:
        sift_down(h.nodes, pos, h.size, last.key, last.vert)
    return root


cdef inline int heap_push(
        MinHeap* h,
        cnp.uint32_t* pos,
        DTYPE_t key,
        cnp.uint32_t vert) noexcept nogil:
    """
    Insert the element (key, vert), doubling the capacity of the heap if it
    is full.

    input
    =====
    * MinHeap* h : heap
    * cnp.uint32_t* pos : heap index of each vertex, or NULL if it is not
      tracked (no decrease-key)
    * DTYPE_t key : key of the element
    * cnp.uint32_t vert : vertex index of the element

    output
    ======
    * int : 0 on success, -1 if the heap could not grow, in which case it is
      left unchanged
    """
    cdef:
        HeapNode* base_new
        size_t i

    if h.size == h.capacity:
        base_new = heap_grow(h.base, h.capacity, 2 * h.capacity)
        if base_new == NULL:
            return -1
        h.base = base_new
        h.nodes = base_new + HEAP_OFFSET
        h.capacity = 2 * h.capacity
    i = h.size
    h.size += 1
    h.nodes[h.size + HEAP_SENTINELS - 1].key = DTYPE_INF
    sift_up(h.nodes, pos, i, key, vert)
    return 0


cdef inline void sift_down(
        HeapNode* heap,
        cnp.uint32_t* pos,
        size_t size,
        DTYPE_t key,
        cnp.uint32_t vert) noexcept nogil:
    """
    Fill the hole left at the root with the element (key, vert) and restore
    the heap order, keeping track of the heap index of each vertex if pos is
    not NULL.

    input
    =====
    * HeapNode* heap : heap array
    * cnp.uint32_t* pos : heap index of each vertex, or NULL if it is not
      tracked (no decrease-key)
    * size_t size : number of nodes in the heap, hole included
    * DTYPE_t key : key of the element to place
    * cnp.uint32_t vert : vertex index of the element to place

    assumptions
    ===========
    * size > 0
    * heap[size], ..., heap[size + HEAP_SENTINELS - 1] hold sentinel keys
    """
    cdef:
        size_t i = 0  # hole index
        size_t c = 1  # index of the first child of the hole
        size_t m, a, b
        HeapNode* p
        DTYPE_t k0, k1, k2, k3, ka, kb, km

    while c < size:
        p = &heap[c]

        # get the 16 grandchildren on their way (4 cache lines)
        prefetch_t0(&heap[4 * c + 1])
        prefetch_t0(&heap[4 * c + 5])
        prefetch_t0(&heap[4 * c + 9])
        prefetch_t0(&heap[4 * c + 13])

        # branch-free selection of the smallest child
        k0 = p[0].key
        k1 = p[1].key
        k2 = p[2].key
        k3 = p[3].key
        a = <size_t>(k1 < k0)
        ka = k1 if k1 < k0 else k0
        b = 2 + <size_t>(k3 < k2)
        kb = k3 if k3 < k2 else k2
        km = kb if kb < ka else ka
        m = c + (a ^ ((a ^ b) & (-<size_t>(kb < ka))))

        if km < key:
            # move the smallest child up into the hole
            heap[i] = heap[m]
            if pos != NULL:
                pos[heap[i].vert] = <cnp.uint32_t>i
            i = m
            c = 4 * m + 1
        else:
            break

    heap[i].key = key
    heap[i].vert = vert
    if pos != NULL:
        pos[vert] = <cnp.uint32_t>i


cdef inline void sift_up(
        HeapNode* heap,
        cnp.uint32_t* pos,
        size_t node_idx,
        DTYPE_t key,
        cnp.uint32_t vert) noexcept nogil:
    """
    Place the element (key, vert) at the heap index node_idx, or above, and
    restore the heap order, keeping track of the heap index of each vertex if
    pos is not NULL. This is both the insert operation (node_idx is the first
    free index) and the decrease-key operation (node_idx is the current index
    of the vertex).

    input
    =====
    * HeapNode* heap : heap array
    * cnp.uint32_t* pos : heap index of each vertex, or NULL if it is not
      tracked (no decrease-key)
    * size_t node_idx : heap index of the hole
    * DTYPE_t key : key of the element to place
    * cnp.uint32_t vert : vertex index of the element to place

    assumption
    ==========
    * key is not larger than the keys found below node_idx
    """
    cdef:
        size_t i = node_idx, j

    while i > 0:
        j = (i - 1) >> 2
        if heap[j].key > key:
            # move the parent down into the hole
            heap[i] = heap[j]
            if pos != NULL:
                pos[heap[i].vert] = <cnp.uint32_t>i
            i = j
        else:
            break

    heap[i].key = key
    heap[i].vert = vert
    if pos != NULL:
        pos[vert] = <cnp.uint32_t>i


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
