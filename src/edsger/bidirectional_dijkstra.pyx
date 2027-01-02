# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
Bidirectional Dijkstra's algorithm, for the shortest path between two
vertices.

The algorithm is in the C core (core/src/bidirectional_dijkstra.c).

The per-vertex arrays live in a `Workspace`, which is reused from one run to
the next: the path lengths are kept at infinity between the runs, and only the
vertices reached by a run are reset at its end. The cost of a run does not
depend on the vertex count, only on the part of the graph that is explored.

cdef classes:

- Workspace
    Per-vertex arrays reused by successive runs.

cpdef functions:

- compute_bidirectional
    Shortest path length between two vertices, and the vertex where the two
    half paths meet.
"""

cimport cython
cimport numpy as cnp
import numpy as np

from edsger.commons import DTYPE_PY
from edsger.commons cimport DTYPE_INF, DTYPE_t, check_graph_arguments
from edsger.core cimport (
    EDSGER_ERROR_MEMORY, EDSGER_ERROR_NEGATIVE_WEIGHT, EDSGER_OK,
    edsger_bidirectional_arrays, edsger_bidirectional_dijkstra, edsger_graph)
from libc.stdint cimport UINT32_MAX, uint32_t


cdef class Workspace:
    """
    Per-vertex arrays of the bidirectional Dijkstra's algorithm, reused by
    successive runs on the same graph.

    The path lengths are infinite between two runs: a run only resets the
    vertices it has reached. A workspace cannot be used by two runs at the
    same time: a run started while another one uses the workspace raises a
    RuntimeError.

    Parameters
    ----------
    vertex_count : int
        Vertex count of the graph.
    """
    cdef:
        readonly int vertex_count
        # whether a run is using the workspace
        readonly bint busy
        DTYPE_t[::1] dist_fwd
        DTYPE_t[::1] dist_bwd
        cnp.uint32_t[::1] touched_fwd
        cnp.uint32_t[::1] touched_bwd
        cnp.uint32_t[::1] predecessor
        cnp.uint32_t[::1] successor

    def __init__(self, int vertex_count):
        if vertex_count < 1:
            raise ValueError(f"the vertex count should be positive, got {vertex_count}")
        self.vertex_count = vertex_count
        self.busy = False
        self.dist_fwd = np.full(vertex_count, DTYPE_INF, dtype=DTYPE_PY)
        self.dist_bwd = np.full(vertex_count, DTYPE_INF, dtype=DTYPE_PY)
        self.touched_fwd = np.empty(vertex_count, dtype=np.uint32)
        self.touched_bwd = np.empty(vertex_count, dtype=np.uint32)
        # allocated when needed
        self.predecessor = None
        self.successor = None

    def get_path_links(self):
        """Predecessor (forward search) and successor (backward search) arrays
        of the last run with path tracking, or None. Only the vertices of the
        shortest path are meaningful: from the meeting vertex, the
        predecessors lead to the source and the successors to the target."""
        if self.predecessor is None:
            return None
        return np.asarray(self.predecessor), np.asarray(self.successor)


cpdef tuple compute_bidirectional(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        bint path_tracking=False,
        Workspace workspace=None,
        int heap_length=1024):
    """
    Compute the shortest path length from a source to a target vertex with
    the bidirectional Dijkstra's algorithm.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    csc_indptr : cnp.uint32_t[::1]
        pointers in the CSC format, same graph
    csc_indices : cnp.uint32_t[::1]
        indices in the CSC format
    csc_data : DTYPE_t[::1]
        data (edge weights) in the CSC format
    source_vert_idx : int
        source vertex index
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    path_tracking : bool, optional
        whether to store the predecessors and the successors in the workspace
    workspace : Workspace, optional
        per-vertex arrays, reused from one run to the next. A temporary one is
        allocated if None.
    heap_length : int, optional
        initial capacity of each heap, which grows if needed

    Returns
    -------
    (length, meet) : (float, int)
        shortest path length, DTYPE_INF if the target cannot be reached, and
        the vertex of the shortest path where the two searches meet, -1 if the
        target cannot be reached
    """
    # bounds checking is disabled in this module
    check_graph_arguments(
        csr_indptr, csr_indices, csr_data.shape[0], source_vert_idx, vertex_count)
    check_graph_arguments(
        csc_indptr, csc_indices, csc_data.shape[0], target_vert_idx, vertex_count)
    if heap_length < 0:
        raise ValueError(f"the heap length should not be negative, got {heap_length}")
    if workspace is None:
        workspace = Workspace(vertex_count)
    elif workspace.vertex_count != vertex_count:
        raise ValueError(
            f"the workspace is for {workspace.vertex_count} vertices, the graph has "
            f"{vertex_count}"
        )

    _acquire(workspace)
    try:
        return _run_acquired(
            csr_indptr, csr_indices, csr_data, csc_indptr, csc_indices,
            csc_data, source_vert_idx, target_vert_idx, vertex_count,
            path_tracking, workspace, heap_length)
    finally:
        workspace.busy = False


cdef int _acquire(Workspace workspace) except -1:
    """Mark the workspace as used by a run, or raise a RuntimeError if another
    run is using it. The test and the update are atomic, also without the GIL
    (free-threaded Python)."""
    with cython.critical_section(workspace):
        if workspace.busy:
            raise RuntimeError(
                "the workspace is used by another run: each thread needs its "
                "own workspace"
            )
        workspace.busy = True
    return 0


cdef tuple _run_acquired(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        cnp.uint32_t[::1] csc_indptr,
        cnp.uint32_t[::1] csc_indices,
        DTYPE_t[::1] csc_data,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        bint path_tracking,
        Workspace workspace,
        int heap_length):
    """
    Run the bidirectional Dijkstra's algorithm, the arguments being checked
    and the workspace acquired by the caller.
    """
    cdef:
        edsger_graph csr, csc
        edsger_bidirectional_arrays arrays
        DTYPE_t length = DTYPE_INF
        uint32_t meet = UINT32_MAX
        int status

    csr.vertex_count = <uint32_t>vertex_count
    csr.edge_count = <uint32_t>csr_indices.shape[0]
    csr.indptr = <const uint32_t*>&csr_indptr[0]
    csr.indices = <const uint32_t*>&csr_indices[0]
    csr.weights = &csr_data[0]
    csc.vertex_count = <uint32_t>vertex_count
    csc.edge_count = <uint32_t>csc_indices.shape[0]
    csc.indptr = <const uint32_t*>&csc_indptr[0]
    csc.indices = <const uint32_t*>&csc_indices[0]
    csc.weights = &csc_data[0]
    arrays.dist_forward = &workspace.dist_fwd[0]
    arrays.dist_backward = &workspace.dist_bwd[0]
    arrays.touched_forward = <uint32_t*>&workspace.touched_fwd[0]
    arrays.touched_backward = <uint32_t*>&workspace.touched_bwd[0]
    arrays.pred = NULL
    arrays.succ = NULL
    if path_tracking:
        if workspace.predecessor is None:
            workspace.predecessor = np.empty(vertex_count, dtype=np.uint32)
            workspace.successor = np.empty(vertex_count, dtype=np.uint32)
        arrays.pred = <uint32_t*>&workspace.predecessor[0]
        arrays.succ = <uint32_t*>&workspace.successor[0]

    with nogil:
        status = edsger_bidirectional_dijkstra(
            &csr, &csc, <uint32_t>source_vert_idx, <uint32_t>target_vert_idx,
            <size_t>heap_length, &arrays, &length, &meet)

    if status == EDSGER_ERROR_NEGATIVE_WEIGHT:
        raise ValueError(
            "negative edge weights are not supported by Dijkstra's algorithm"
        )
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the priority queue")
    if status != EDSGER_OK:
        raise ValueError("the CSR or CSC arrays are not consistent")

    return length, -1 if meet == UINT32_MAX else <int>meet


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
