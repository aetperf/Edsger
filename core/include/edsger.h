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

#ifdef __cplusplus
}
#endif

#endif /* EDSGER_H */
