"""
4-ary min-heap, inlined into the calling module: declarations.

The code is in the C core, core/src/heap.h, where the layout of the heap is
described. It is used by Dijkstra's algorithm, which is in the C core too, by
A* and by the bidirectional Dijkstra.
"""

from libc.stdint cimport uint32_t


cdef extern from "heap.h" nogil:

    ctypedef struct HeapNode:
        double key
        uint32_t vert

    ctypedef struct MinHeap:
        HeapNode* base  # start of the allocation
        HeapNode* nodes  # heap array
        size_t size  # number of nodes
        size_t capacity  # maximum number of nodes before the heap grows

    # Allocate an empty heap. Returns 0, or -1 if the allocation failed
    int heap_init(MinHeap* h, size_t capacity)

    # Free a heap, if it is allocated
    void heap_release(MinHeap* h)

    # Remove and return the element with the smallest key. `pos` is the heap
    # index of each vertex, or NULL if it is not tracked (no decrease-key)
    HeapNode heap_pop(MinHeap* h, uint32_t* pos)

    # Insert an element. Returns 0, or -1 if the heap could not grow
    int heap_push(MinHeap* h, uint32_t* pos, double key, uint32_t vert)

    # memory prefetching
    void prefetch_t0(const void*)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
