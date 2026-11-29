# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Path tracking module.

cpdef functions:

- compute_path
    Compute path from predecessors or successors.

cdef functions:

- _compute_path_first_pass
    Returns the path length.
- _compute_path_second_pass
    Compute the sequence of vertices forming a path.
"""

import numpy as np
cimport numpy as cnp


cpdef cnp.ndarray compute_path(cnp.uint32_t[::1] path_links, Py_ssize_t vertex_idx):
    """Compute path from predecessors or successors.

    Parameters
    ----------
    path_links : cnp.uint32_t[::1]
        predecessors or successors.
    vertex_idx : int
        source or target vertex index.

    Returns
    -------
    path : cnp.ndarray
        The vertices of the path (uint32), from vertex_idx to the origin of
        the path tree.
    """

    cdef Py_ssize_t path_length

    # bounds checking is disabled in this module
    if vertex_idx < 0 or vertex_idx >= path_links.shape[0]:
        raise IndexError(
            f"vertex index {vertex_idx} is out of bounds for {path_links.shape[0]} "
            "vertices"
        )

    path_length = _compute_path_first_pass(path_links, <size_t>vertex_idx)
    if path_length == -1:
        raise IndexError(
            f"the path from vertex {vertex_idx} goes through a vertex index that is "
            f"out of bounds for {path_links.shape[0]} vertices"
        )
    if path_length == -2:
        raise ValueError(
            f"the path from vertex {vertex_idx} does not end: the path links "
            "have a cycle"
        )
    path_vertices = np.empty(path_length, dtype=np.uint32)
    _compute_path_second_pass(path_links, path_vertices, <size_t>vertex_idx)

    return path_vertices


cdef Py_ssize_t _compute_path_first_pass(
    cnp.uint32_t[::1] path_links,
    size_t vertex_idx
) noexcept nogil:
    """Returns the path length, -1 if a link is out of bounds, or -2 if the
    links have a cycle: a path has at most vertex_count vertices.
    """

    cdef:
        size_t i, j
        size_t vertex_count = <size_t>path_links.shape[0]
        Py_ssize_t k

    # initialization
    j = vertex_idx
    i = j + 1
    k = 0

    # loop
    while i != j:
        i = j
        j = <size_t>path_links[j]
        if j >= vertex_count:
            return -1
        k += 1
        if <size_t>k > vertex_count:
            return -2

    return k


cdef void _compute_path_second_pass(
    cnp.uint32_t[::1] path_links,
    cnp.uint32_t[::1] path_vertices,
    size_t vertex_idx
) noexcept nogil:
    """Compute the sequence of vertices forming a path.
    """
    cdef size_t i, j, k

    # initialization
    j = vertex_idx
    i = j + 1
    k = 0

    # loop
    while i != j:
        i = j
        path_vertices[k] = j
        j = <size_t>path_links[j]
        k += 1


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
