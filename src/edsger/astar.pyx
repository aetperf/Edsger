# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: embedsignature=False
# cython: cdivision=True
# cython: initializedcheck=False

"""
A* algorithm, for the shortest path between two vertices.

The algorithm is in the C core (core/src/astar.c).

The heuristic is either given as an array, or computed on the fly from vertex
coordinates (Euclidean or great-circle distance times a factor), only for the
vertices reached by the search.

The per-vertex arrays live in a `Workspace`, which is reused from one run to
the next: the path lengths are kept at infinity between the runs, and only the
vertices reached by a run are reset at its end. The cost of a run does not
depend on the vertex count, only on the part of the graph that is explored.

cdef classes:

- Workspace
    Per-vertex arrays reused by successive runs.

cpdef functions:

- compute_astar
    Shortest path length between two vertices, heuristic given as an array
    (or zero).
- compute_astar_coordinates
    Shortest path length between two vertices, heuristic computed from vertex
    coordinates.
"""

cimport cython
cimport numpy as cnp
import numpy as np

from edsger.commons import DTYPE_PY
from edsger.commons cimport DTYPE_INF, DTYPE_t, check_graph_arguments
from edsger.core cimport (
    EDSGER_EARTH_RADIUS, EDSGER_ERROR_MEMORY, EDSGER_ERROR_NEGATIVE_WEIGHT,
    EDSGER_HEURISTIC_ARRAY, EDSGER_HEURISTIC_EUCLIDEAN,
    EDSGER_HEURISTIC_HAVERSINE, EDSGER_HEURISTIC_ZERO, EDSGER_OK, edsger_astar,
    edsger_graph, edsger_heuristic)
from libc.stdint cimport uint32_t


# mean Earth radius in meters: the great-circle distances are in meters
EARTH_RADIUS = EDSGER_EARTH_RADIUS

# names of the coordinate metrics
METRICS = ("euclidean", "haversine")


cdef class Workspace:
    """
    Per-vertex arrays of the A* algorithm, reused by successive runs on the
    same graph.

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
        DTYPE_t[::1] dist
        cnp.uint32_t[::1] touched
        DTYPE_t[::1] h_cache
        cnp.uint32_t[::1] predecessor

    def __init__(self, int vertex_count):
        if vertex_count < 1:
            raise ValueError(f"the vertex count should be positive, got {vertex_count}")
        self.vertex_count = vertex_count
        self.busy = False
        self.dist = np.full(vertex_count, DTYPE_INF, dtype=DTYPE_PY)
        self.touched = np.empty(vertex_count, dtype=np.uint32)
        # allocated when needed
        self.h_cache = None
        self.predecessor = None

    def get_predecessor(self):
        """Predecessor array of the last run with path tracking, or None. Only
        the vertices of the shortest path to the target are meaningful."""
        if self.predecessor is None:
            return None
        return np.asarray(self.predecessor)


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


cdef DTYPE_t _run(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        edsger_heuristic* heur,
        bint path_tracking,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        Workspace workspace,
        int heap_length) except? -1.0:
    """
    Check the arguments, run the A* algorithm and return the path length.
    """
    # bounds checking is disabled in this module
    check_graph_arguments(
        indptr, indices, data.shape[0], source_vert_idx, vertex_count)
    if target_vert_idx < 0 or target_vert_idx >= vertex_count:
        raise IndexError(
            f"vertex index {target_vert_idx} is out of bounds for {vertex_count} "
            "vertices"
        )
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
            indptr, indices, data, heur, path_tracking, source_vert_idx,
            target_vert_idx, vertex_count, workspace, heap_length)
    finally:
        workspace.busy = False


cdef DTYPE_t _run_acquired(
        cnp.uint32_t[::1] indptr,
        cnp.uint32_t[::1] indices,
        DTYPE_t[::1] data,
        edsger_heuristic* heur,
        bint path_tracking,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        Workspace workspace,
        int heap_length) except? -1.0:
    """
    Run the A* algorithm, the arguments being checked and the workspace
    acquired by the caller.
    """
    cdef:
        edsger_graph graph
        DTYPE_t length = DTYPE_INF
        uint32_t* pred_ptr = NULL
        DTYPE_t* h_cache_ptr = NULL
        int status

    graph.vertex_count = <uint32_t>vertex_count
    graph.edge_count = <uint32_t>indices.shape[0]
    graph.indptr = <const uint32_t*>&indptr[0]
    graph.indices = <const uint32_t*>&indices[0]
    graph.weights = &data[0]
    if heur.kind != EDSGER_HEURISTIC_ARRAY:
        if workspace.h_cache is None:
            workspace.h_cache = np.empty(vertex_count, dtype=DTYPE_PY)
        h_cache_ptr = &workspace.h_cache[0]
    if path_tracking:
        if workspace.predecessor is None:
            workspace.predecessor = np.empty(vertex_count, dtype=np.uint32)
        pred_ptr = <uint32_t*>&workspace.predecessor[0]

    with nogil:
        status = edsger_astar(
            &graph, heur, <uint32_t>source_vert_idx, <uint32_t>target_vert_idx,
            <size_t>heap_length, &workspace.dist[0],
            <uint32_t*>&workspace.touched[0], h_cache_ptr, pred_ptr, &length)

    if status == EDSGER_ERROR_NEGATIVE_WEIGHT:
        raise ValueError("negative edge weights are not supported by the A* algorithm")
    if status == EDSGER_ERROR_MEMORY:
        raise MemoryError("unable to allocate the priority queue")
    if status != EDSGER_OK:
        raise ValueError("the CSR arrays are not consistent")

    return length


cpdef DTYPE_t compute_astar(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        const DTYPE_t[::1] heuristic=None,
        bint path_tracking=False,
        Workspace workspace=None,
        int heap_length=1024) except? -1.0:
    """
    Compute the shortest path length from a source to a target vertex with
    the A* algorithm, the heuristic being given for each vertex.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    source_vert_idx : int
        source vertex index
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    heuristic : DTYPE_t[::1], optional
        lower bound of the path length from each vertex to the target: finite
        and non-negative. None for a zero heuristic (Dijkstra's algorithm
        stopped at the target).
    path_tracking : bool, optional
        whether to store the predecessors in the workspace
    workspace : Workspace, optional
        per-vertex arrays, reused from one run to the next. A temporary one is
        allocated if None.
    heap_length : int, optional
        initial capacity of the heap, which grows if needed

    Returns
    -------
    length : float
        shortest path length, DTYPE_INF if the target cannot be reached
    """
    cdef edsger_heuristic heur

    heur.kind = EDSGER_HEURISTIC_ZERO
    heur.values = NULL
    heur.x = NULL
    heur.y = NULL
    heur.factor = 0.0
    if heuristic is not None:
        if heuristic.shape[0] != vertex_count:
            raise ValueError(
                f"the heuristic array has {heuristic.shape[0]} elements for "
                f"{vertex_count} vertices"
            )
        heur.kind = EDSGER_HEURISTIC_ARRAY
        heur.values = &heuristic[0]

    return _run(
        csr_indptr, csr_indices, csr_data, &heur, path_tracking,
        source_vert_idx, target_vert_idx, vertex_count, workspace, heap_length)


cpdef DTYPE_t compute_astar_coordinates(
        cnp.uint32_t[::1] csr_indptr,
        cnp.uint32_t[::1] csr_indices,
        DTYPE_t[::1] csr_data,
        int source_vert_idx,
        int target_vert_idx,
        int vertex_count,
        const DTYPE_t[::1] x,
        const DTYPE_t[::1] y,
        str metric,
        factor,
        bint path_tracking=False,
        Workspace workspace=None,
        int heap_length=1024) except? -1.0:
    """
    Compute the shortest path length from a source to a target vertex with
    the A* algorithm, the heuristic being computed from the vertex
    coordinates: `factor` times the distance between the vertex and the
    target.

    Parameters
    ----------
    csr_indptr : cnp.uint32_t[::1]
        pointers in the CSR format
    csr_indices : cnp.uint32_t[::1]
        indices in the CSR format
    csr_data : DTYPE_t[::1]
        data (edge weights) in the CSR format, non-negative
    source_vert_idx : int
        source vertex index
    target_vert_idx : int
        target vertex index
    vertex_count : int
        vertex count
    x : DTYPE_t[::1]
        first coordinate of each vertex: longitude in radians for
        'haversine'
    y : DTYPE_t[::1]
        second coordinate of each vertex: latitude in radians for
        'haversine'
    metric : str
        'euclidean' or 'haversine' (great-circle distance, in meters)
    factor : float
        the distance is multiplied by this factor, non-negative
    path_tracking : bool, optional
        whether to store the predecessors in the workspace
    workspace : Workspace, optional
        per-vertex arrays, reused from one run to the next. A temporary one is
        allocated if None.
    heap_length : int, optional
        initial capacity of the heap, which grows if needed

    Returns
    -------
    length : float
        shortest path length, DTYPE_INF if the target cannot be reached
    """
    cdef edsger_heuristic heur

    if x is None or y is None:
        raise ValueError("the coordinates should not be None")
    if x.shape[0] != vertex_count or y.shape[0] != vertex_count:
        raise ValueError(
            f"the coordinate arrays have {x.shape[0]} and {y.shape[0]} elements for "
            f"{vertex_count} vertices"
        )
    if metric not in METRICS:
        raise ValueError(f"metric should be one of {METRICS}, got {metric!r}")
    # checked with NumPy, away from the fast-math flags of this module
    if not (np.isfinite(factor) and factor >= 0.0):
        raise ValueError(f"the factor should be finite and non-negative, got {factor}")

    heur.kind = (
        EDSGER_HEURISTIC_EUCLIDEAN if metric == "euclidean"
        else EDSGER_HEURISTIC_HAVERSINE)
    heur.values = NULL
    heur.x = &x[0]
    heur.y = &y[0]
    heur.factor = <DTYPE_t>factor

    return _run(
        csr_indptr, csr_indices, csr_data, &heur, path_tracking,
        source_vert_idx, target_vert_idx, vertex_count, workspace, heap_length)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
