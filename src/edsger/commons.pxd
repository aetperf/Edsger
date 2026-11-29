"""
Common definitions. Header file.
"""

cimport numpy as cnp

# priority queue
# --------------

ctypedef cnp.float64_t DTYPE_t

# The largest float64 value, the path length of the vertices that are not
# reached and the sentinel key of the heaps. A C constant (DBL_MAX), not a
# module global: the compiler can keep it in a register in the hot loops.
cdef extern from "float.h":
    const DTYPE_t DTYPE_INF "DBL_MAX"

cdef DTYPE_t INF_FREQ
cdef DTYPE_t MIN_FREQ
cdef DTYPE_t A_VERY_SMALL_TIME_INTERVAL

cdef enum ElementState:
    SCANNED
    UNLABELED
    LABELED


# argument checking
# -----------------

cdef int check_graph_arguments(
    cnp.uint32_t[::1] indptr,
    cnp.uint32_t[::1] indices,
    Py_ssize_t data_length,
    int vert_idx,
    int vertex_count) except -1

cdef int check_pointers(
    cnp.uint32_t[::1] indptr,
    Py_ssize_t edge_count) except -1

cdef int check_indices(
    cnp.uint32_t[::1] indices,
    Py_ssize_t bound,
    str name,
    str bound_name) except -1


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
