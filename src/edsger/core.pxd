"""
Declarations of the C core of Edsger, see core/include/edsger.h.

The arrays are `uint32_t` here, and `cnp.uint32_t` in the Cython modules: these
may be two different C types (unsigned int and unsigned long, on Windows and in
WebAssembly), of the same size. The pointers are cast explicitly.
"""

from libc.stdint cimport int64_t, uint8_t, uint32_t


cdef extern from "edsger.h" nogil:

    const int EDSGER_OK
    const int EDSGER_ERROR_MEMORY
    const int EDSGER_ERROR_NEGATIVE_WEIGHT
    const int EDSGER_ERROR_ARGUMENT
    const int EDSGER_ERROR_POINTER_BOUNDS
    const int EDSGER_ERROR_POINTER_ORDER
    const int EDSGER_ERROR_INDEX
    const int EDSGER_ERROR_NAN_WEIGHT
    const int EDSGER_ERROR_CONVERGENCE
    const int EDSGER_HEURISTIC_ARRAY
    const int EDSGER_HEURISTIC_ZERO
    const int EDSGER_HEURISTIC_EUCLIDEAN
    const int EDSGER_HEURISTIC_HAVERSINE
    const double EDSGER_EARTH_RADIUS

    ctypedef struct edsger_graph:
        uint32_t vertex_count
        uint32_t edge_count
        const uint32_t* indptr
        const uint32_t* indices
        const double* weights

    int edsger_check_graph(const edsger_graph* g, int nonnegative)

    int edsger_dijkstra(
        const edsger_graph* g, uint32_t origin,
        const uint32_t* targets, size_t target_count,
        size_t heap_capacity, double* dist, uint32_t* pred)

    int edsger_dijkstra_deckey(
        const edsger_graph* g, uint32_t origin,
        const uint32_t* targets, size_t target_count,
        size_t heap_capacity, double* dist, uint32_t* pred)

    int edsger_bfs(
        const edsger_graph* g, uint32_t origin, uint32_t* order,
        uint8_t* visited, uint32_t* pred, uint32_t* visited_count)

    ctypedef int (*edsger_stop_fn)(void* data) noexcept nogil

    int edsger_bellman_ford(
        const edsger_graph* g, uint32_t origin,
        edsger_stop_fn stop, void* stop_data, double* dist, uint32_t* pred)

    int edsger_has_negative_cycle(
        const edsger_graph* g, const double* dist, int* found)

    int edsger_weak_components(
        const edsger_graph* g, uint32_t* labels, uint32_t* component_count)

    int edsger_strong_components(
        const edsger_graph* g, uint32_t* labels, uint32_t* component_count)

    int edsger_pagerank(
        const edsger_graph* csc, const double* inv_out_weight,
        const double* teleport, const double* dangling, const double* start,
        double damping, double tol, uint32_t max_iterations,
        edsger_stop_fn stop, void* stop_data, double* rank,
        uint32_t* iterations)

    int edsger_hits(
        const edsger_graph* csr, const edsger_graph* csc, const double* start,
        double tol, uint32_t max_iterations, edsger_stop_fn stop,
        void* stop_data, double* hubs, double* authorities,
        uint32_t* iterations)

    int edsger_katz(
        const edsger_graph* csc, double alpha, const double* beta, double tol,
        uint32_t max_iterations, edsger_stop_fn stop, void* stop_data,
        double* centrality, uint32_t* iterations)

    int edsger_kruskal(
        uint32_t vertex_count, size_t edge_count, const uint32_t* tails,
        const uint32_t* heads, const int64_t* order, int64_t* selected,
        uint32_t* selected_count)

    ctypedef struct edsger_bidirectional_arrays:
        double* dist_forward
        double* dist_backward
        uint32_t* touched_forward
        uint32_t* touched_backward
        uint32_t* pred
        uint32_t* succ

    int edsger_bidirectional_dijkstra(
        const edsger_graph* csr, const edsger_graph* csc, uint32_t source,
        uint32_t target, size_t heap_capacity,
        const edsger_bidirectional_arrays* arrays, double* length,
        uint32_t* meet)

    ctypedef struct edsger_heuristic:
        int kind
        const double* values
        const double* x
        const double* y
        double factor

    int edsger_astar(
        const edsger_graph* g, const edsger_heuristic* heuristic,
        uint32_t source, uint32_t target, size_t heap_capacity, double* dist,
        uint32_t* touched, double* h_cache, uint32_t* pred, double* length)


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
