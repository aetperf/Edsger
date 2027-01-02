/*
 * Edsger core: graph algorithms in C99, without any dependency.
 *
 * Conventions
 * -----------
 *
 * - The functions return EDSGER_OK, or a negative EDSGER_ERROR_* code.
 * - The caller allocates the results. The core keeps no global state and no
 *   pointer to the arguments: several threads can use the same graph.
 * - The functions check their arguments in constant time. They read the graph
 *   arrays without bounds checking: a graph that was not built by a trusted
 *   code must go through edsger_check_graph, once, before any other call.
 *
 * Compiler options
 * ----------------
 *
 * GCC needs -ffinite-math-only and -fno-signed-zeros, in addition to -O2 or
 * -O3, to compile the heap without branches: Dijkstra is about 25% slower
 * without them. They are part of -Ofast. Clang does not need them.
 *
 * centrality.c must be compiled with -fno-finite-math-only if -Ofast or
 * -ffast-math is used (/fp:precise with MSVC): it detects NaN values. astar.c
 * too, since some glibc versions do not have the functions called otherwise.
 */

#ifndef EDSGER_H
#define EDSGER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EDSGER_OK 0
/* a memory allocation failed */
#define EDSGER_ERROR_MEMORY (-1)
/* an edge has a negative weight */
#define EDSGER_ERROR_NEGATIVE_WEIGHT (-2)
/* NULL array, empty graph, or vertex out of bounds */
#define EDSGER_ERROR_ARGUMENT (-3)
/* the pointers do not start at 0, or do not end at the edge count */
#define EDSGER_ERROR_POINTER_BOUNDS (-4)
/* the pointers are not in non-decreasing order */
#define EDSGER_ERROR_POINTER_ORDER (-5)
/* an index is not smaller than the vertex count */
#define EDSGER_ERROR_INDEX (-6)
/* an edge weight is NaN */
#define EDSGER_ERROR_NAN_WEIGHT (-7)
/* the computation was stopped by the function of the caller */
#define EDSGER_ERROR_STOPPED (-8)
/* the iterations have not converged, or diverge */
#define EDSGER_ERROR_CONVERGENCE (-9)

/*
 * Graph in a compressed sparse format: CSR (the edges are grouped by tail
 * vertex, and the indices are the head vertices) or CSC (the reverse).
 */
typedef struct {
    uint32_t vertex_count;
    uint32_t edge_count;
    const uint32_t* indptr;  /* vertex_count + 1 elements */
    const uint32_t* indices; /* edge_count elements */
    const double* weights;   /* edge_count elements, NULL if there are none */
} edsger_graph;

/* Description of a status code, a static string. */
const char* edsger_status_message(int status);

/*
 * Check the content of the graph arrays, in linear time: pointers, indices
 * and, if g->weights is not NULL, weights. They must not be NaN nor, if
 * nonnegative is not 0, negative.
 */
int edsger_check_graph(const edsger_graph* g, int nonnegative);

/*
 * Dijkstra's algorithm: shortest path lengths from one vertex to all the
 * others with the CSR arrays, from all the vertices to this one with the CSC
 * arrays. The weights must be non-negative.
 *
 * - origin: the source vertex (CSR) or the target vertex (CSC).
 * - targets, target_count: the search stops once the path lengths of these
 *   vertices are final, the other ones may then not be. NULL and 0 for a
 *   complete search.
 * - heap_capacity: initial capacity of the heap, which grows if needed.
 * - dist: path length of each vertex (output, vertex_count elements), DBL_MAX
 *   for the vertices that are not reached.
 * - pred: predecessor (CSR) or successor (CSC) of each vertex on its shortest
 *   path (output, vertex_count elements), or NULL. The elements of the origin
 *   and of the vertices that are not reached are left unchanged.
 *
 * A negative weight is reported if its edge is met by the search. After an
 * error, the content of dist and pred is undefined.
 *
 * edsger_dijkstra inserts a new heap entry when a path length is improved.
 * edsger_dijkstra_deckey decreases the key of the existing one: its heap never
 * has more than vertex_count elements, and it needs one more array. Which one is
 * faster depends on the graph: the first one on large road networks, the
 * second one on graphs with high degree vertices and real-valued weights.
 */
int edsger_dijkstra(const edsger_graph* g, uint32_t origin,
                    const uint32_t* targets, size_t target_count,
                    size_t heap_capacity, double* dist, uint32_t* pred);

int edsger_dijkstra_deckey(const edsger_graph* g, uint32_t origin,
                           const uint32_t* targets, size_t target_count,
                           size_t heap_capacity, double* dist, uint32_t* pred);

/*
 * Breadth-first search: forward from the origin with the CSR arrays, backward
 * with the CSC arrays. The weights are not used.
 *
 * - order: the visited vertices, in the order of the search (output, array of
 *   vertex_count elements, of which the first *visited_count are written).
 * - visited: 1 for the visited vertices, 0 for the other ones (output,
 *   vertex_count elements).
 * - pred: predecessor (CSR) or successor (CSC) of each vertex in the search
 *   tree (output, vertex_count elements), or NULL. The elements of the origin
 *   and of the vertices that are not visited are left unchanged.
 * - visited_count: number of visited vertices, origin included (output).
 */
int edsger_bfs(const edsger_graph* g, uint32_t origin, uint32_t* order,
               uint8_t* visited, uint32_t* pred, uint32_t* visited_count);

/* Called from time to time with the pointer given by the caller: a value other
   than 0 stops the computation, which returns EDSGER_ERROR_STOPPED. */
typedef int (*edsger_stop_fn)(void* data);

/*
 * Bellman-Ford algorithm: like edsger_dijkstra for the arguments origin, dist
 * and pred, but the weights may be negative.
 *
 * - stop, stop_data: called before each round, that is at most vertex_count
 *   times, or NULL. There are usually a few rounds, but vertex_count - 1 with a
 *   negative cycle, which is very long on a large graph.
 *
 * If a negative cycle can be reached from the origin, the result is not
 * meaningful: see edsger_has_negative_cycle.
 */
int edsger_bellman_ford(const edsger_graph* g, uint32_t origin,
                        edsger_stop_fn stop, void* stop_data, double* dist,
                        uint32_t* pred);

/*
 * Whether there is a negative cycle, from the path lengths computed by
 * edsger_bellman_ford on the same graph: *found is set to 1 or 0.
 */
int edsger_has_negative_cycle(const edsger_graph* g, const double* dist,
                              int* found);

/*
 * Connected components, with the CSR or the CSC arrays. The weights are not
 * used.
 *
 * - labels: component of each vertex (output, vertex_count elements). The
 *   components are numbered from 0 in the order of their smallest vertex.
 * - component_count: number of components (output).
 *
 * Two vertices are in the same weak component if there is a path between them
 * when the edge directions are ignored, and in the same strong component if
 * there is a path from each one to the other.
 */
int edsger_weak_components(const edsger_graph* g, uint32_t* labels,
                           uint32_t* component_count);

int edsger_strong_components(const edsger_graph* g, uint32_t* labels,
                             uint32_t* component_count);

/*
 * Centrality measures by power iteration. The graph is given by its CSC
 * arrays, and also by its CSR arrays for HITS. All the weights are 1 if
 * g->weights is NULL. They should be non-negative and finite.
 *
 * - tol: the iterations stop when the L1 norm of the change of the vector is
 *   below it, positive.
 * - max_iterations: at least 1.
 * - stop, stop_data: called before each iteration, or NULL.
 * - iterations: number of iterations (output), only set if they converge.
 *
 * The result is EDSGER_ERROR_CONVERGENCE if they do not converge within
 * max_iterations, or stop before because they diverge: the output vectors are
 * then those of the last iteration.
 */

/*
 * PageRank:
 *   x[v] <- damping * (sum over the edges u -> v of x[u] w(u, v) / W(u)
 *                      + dangling_sum * dangling[v])
 *           + (1 - damping) * teleport[v]
 *
 * - inv_out_weight: 1 / W(u), W(u) being the sum of the weights of the edges
 *   from u, or 0 for the vertices where it is 0: the dangling vertices, and
 *   dangling_sum is the sum of their values.
 * - teleport, dangling, start: distributions over the vertices. start is the
 *   initial vector.
 * - damping: between 0 and 1.
 */
int edsger_pagerank(const edsger_graph* csc, const double* inv_out_weight,
                    const double* teleport, const double* dangling,
                    const double* start, double damping, double tol,
                    uint32_t max_iterations, edsger_stop_fn stop,
                    void* stop_data, double* rank, uint32_t* iterations);

/*
 * HITS: the authority of a vertex is the sum of the hubs of its predecessors,
 * its hub is the sum of the authorities of its successors. The largest element
 * of each vector is 1. start is the initial vector of the hubs, and tol is for
 * the hubs.
 */
int edsger_hits(const edsger_graph* csr, const edsger_graph* csc,
                const double* start, double tol, uint32_t max_iterations,
                edsger_stop_fn stop, void* stop_data, double* hubs,
                double* authorities, uint32_t* iterations);

/*
 * Katz centrality, from 0:
 *   x[v] <- alpha * (sum over the edges u -> v of x[u] w(u, v)) + beta[v]
 * It converges if alpha is smaller than the inverse of the spectral radius of
 * the adjacency matrix.
 */
int edsger_katz(const edsger_graph* csc, double alpha, const double* beta,
                double tol, uint32_t max_iterations, edsger_stop_fn stop,
                void* stop_data, double* centrality, uint32_t* iterations);

/*
 * Minimum spanning forest of a graph seen as undirected, with Kruskal's
 * algorithm. The graph is given by its edges, which must be read by increasing
 * weight. The weights themselves are not needed.
 *
 * - tails, heads: vertices of each edge, smaller than vertex_count. They are
 *   not checked.
 * - order: positions of the edge_count edges to read in tails and heads, by
 *   increasing weight, or NULL if the edges are already in this order.
 * - selected: positions in tails and heads of the edges of the forest, by
 *   increasing weight (output, array of vertex_count - 1 elements, of which the
 *   first *selected_count are written).
 * - selected_count: number of edges of the forest (output). The number of
 *   trees is vertex_count - *selected_count.
 */
int edsger_kruskal(uint32_t vertex_count, size_t edge_count,
                   const uint32_t* tails, const uint32_t* heads,
                   const int64_t* order, int64_t* selected,
                   uint32_t* selected_count);

/*
 * Shortest path between two vertices.
 *
 * The work arrays have vertex_count elements and are given by the caller, who
 * can use them for several searches on the same graph: the cost of a search
 * then only depends on the part of the graph that is explored. All the elements
 * of the dist arrays must be DBL_MAX before the first search. They are again
 * after each search, also in case of error. The other arrays do not need to be
 * initialized. Two searches at the same time need different arrays.
 *
 * - g: graph in the CSR format, with non-negative weights. A negative weight is
 *   reported if the search meets it.
 * - heap_capacity: initial capacity of each heap, which grows if needed.
 * - length: length of the shortest path (output), DBL_MAX if there is no path.
 */

/* Work arrays of edsger_bidirectional_dijkstra. pred and succ may be NULL. */
typedef struct {
    double* dist_forward;
    double* dist_backward;
    uint32_t* touched_forward;
    uint32_t* touched_backward;
    uint32_t* pred;
    uint32_t* succ;
} edsger_bidirectional_arrays;

/*
 * Bidirectional Dijkstra's algorithm, on the same graph in both formats.
 *
 * meet is the vertex of the shortest path where the two searches meet (output),
 * UINT32_MAX if there is no path. From there, pred leads to the source and succ
 * to the target, which are their own predecessor and successor. The other
 * elements of these two arrays are undefined.
 */
int edsger_bidirectional_dijkstra(const edsger_graph* csr,
                                  const edsger_graph* csc, uint32_t source,
                                  uint32_t target, size_t heap_capacity,
                                  const edsger_bidirectional_arrays* arrays,
                                  double* length, uint32_t* meet);

/* Mean Earth radius, in meters */
#define EDSGER_EARTH_RADIUS 6371008.8

/* Kinds of heuristics of the A* algorithm */
#define EDSGER_HEURISTIC_ARRAY 0
#define EDSGER_HEURISTIC_ZERO 1
#define EDSGER_HEURISTIC_EUCLIDEAN 2
#define EDSGER_HEURISTIC_HAVERSINE 3

/*
 * Heuristic of the A* algorithm: a lower bound of the path length from each
 * vertex to the target, finite and non-negative. The result may not be the
 * shortest path if it is not a lower bound.
 *
 * - EDSGER_HEURISTIC_ARRAY: the elements of values.
 * - EDSGER_HEURISTIC_ZERO: 0, this is Dijkstra's algorithm.
 * - EDSGER_HEURISTIC_EUCLIDEAN: factor times the distance to the target, from
 *   the coordinates x and y.
 * - EDSGER_HEURISTIC_HAVERSINE: factor times the great-circle distance to the
 *   target in meters, from the longitudes x and the latitudes y in radians.
 *
 * The fields that the kind does not need are not read.
 */
typedef struct {
    int kind;
    const double* values;
    const double* x;
    const double* y;
    double factor;
} edsger_heuristic;

/*
 * A* algorithm.
 *
 * - dist, touched: work arrays.
 * - h_cache: work array, or NULL with EDSGER_HEURISTIC_ARRAY.
 * - pred: predecessor of each vertex of the shortest path (output), or NULL.
 *   The source is its own predecessor. The other elements are undefined.
 */
int edsger_astar(const edsger_graph* g, const edsger_heuristic* heuristic,
                 uint32_t source, uint32_t target, size_t heap_capacity,
                 double* dist, uint32_t* touched, double* h_cache,
                 uint32_t* pred, double* length);

#ifdef __cplusplus
}
#endif

#endif /* EDSGER_H */
