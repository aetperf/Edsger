"""
Union-find (disjoint set) helpers, inlined into the calling module.

The forest is an array of parents, a root being its own parent.

cdef inline functions:

- uf_find
    Root of the tree of an element, with path halving.
"""

cimport numpy as cnp


cdef inline size_t uf_find(cnp.uint32_t* parent, size_t x) noexcept nogil:
    """
    Root of the tree of x, with path halving: each visited element is linked
    to its grandparent, which halves the path length at each call.

    input
    =====
    * cnp.uint32_t* parent : parent of each element
    * size_t x : element

    output
    ======
    * size_t : root of the tree of x
    """
    while <size_t>parent[x] != x:
        parent[x] = parent[parent[x]]
        x = <size_t>parent[x]
    return x


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
