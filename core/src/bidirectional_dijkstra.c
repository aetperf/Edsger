/*
 * Bidirectional Dijkstra's algorithm: see edsger.h.
 *
 * Two searches are run alternately: a forward search from the source on the
 * outgoing edges (CSR), and a backward search from the target on the incoming
 * edges (CSC). At each step, the search whose smallest key is the smallest
 * scans one vertex. Each time an edge (u, v) is relaxed by one search and v has
 * a finite path length in the other one, the length of the path through v is a
 * candidate for the shortest path length mu. The searches stop as soon as the
 * sum of their smallest keys is not smaller than mu, or as soon as one of them
 * has no vertex left to scan: no path can be shorter than mu.
 *
 * There is no decrease-key: a vertex is inserted again each time its path
 * length is improved, and the stale entries are skipped. They are removed from
 * the top of the heaps before the stopping test, so that the test uses the
 * exact smallest path lengths of the vertices left to scan.
 */

/* posix_memalign and madvise, with -std=c99 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <float.h>

#include "edsger.h"
#include "heap.h"

typedef struct {
    const uint32_t* indptr;
    const uint32_t* indices;
    const double* weights;
    double* dist;      /* DBL_MAX on entry and on exit */
    uint32_t* touched; /* vertices reached by the search */
    size_t touched_count;
    uint32_t* link; /* predecessor or successor of each vertex, or NULL */
    MinHeap heap;
} Search;

/* Allocate the heap and insert the origin */
static int search_init(Search* s, uint32_t origin, size_t heap_capacity) {
    if (heap_init(&s->heap, heap_capacity) != 0) {
        return EDSGER_ERROR_MEMORY;
    }
    s->dist[origin] = 0.0;
    s->touched[0] = origin;
    s->touched_count = 1;
    if (s->link != NULL) {
        s->link[origin] = origin;
    }
    /* the heap has room for at least one node: the insertion cannot fail */
    heap_push(&s->heap, NULL, 0.0, origin);
    return EDSGER_OK;
}

/* Reset the path lengths of the reached vertices, and free the heap */
static void search_free(Search* s) {
    size_t i;
    for (i = 0; i < s->touched_count; i++) {
        s->dist[s->touched[i]] = DBL_MAX;
    }
    s->touched_count = 0;
    heap_release(&s->heap);
}

/* Remove the stale entries from the top of the heap: their key is larger than
   the path length of their vertex, improved since they were inserted */
static inline void skip_stale(Search* s) {
    while (s->heap.size > 0 &&
           s->heap.nodes[0].key > s->dist[s->heap.nodes[0].vert]) {
        heap_pop(&s->heap, NULL);
    }
}

/* Scan the vertex at the root of the heap, which is not stale, and update the
   shortest path length mu and the meeting vertex */
static inline int scan(Search* s, const double* dist_other, double* mu,
                       uint32_t* meet) {
    const HeapNode top = heap_pop(&s->heap, NULL);
    const uint32_t tail = top.vert;
    const double tail_val = top.key;
    size_t idx, edge_end;

    if (s->heap.size > 0) {
        /* adjacency of the next vertex to be scanned, most likely */
        size_t next = s->heap.nodes[0].vert;
        size_t next_idx = s->indptr[next];
        if (next_idx < s->indptr[next + 1]) {
            prefetch_t0(&s->weights[next_idx]);
            prefetch_t0(&s->dist[s->indices[next_idx]]);
        }
    }

    edge_end = s->indptr[(size_t)tail + 1];
    for (idx = s->indptr[tail]; idx < edge_end; idx++) {
        const uint32_t head = s->indices[idx];
        const double head_val = tail_val + s->weights[idx];

        if (head_val < s->dist[head]) {
            if (head_val < tail_val) {
                return EDSGER_ERROR_NEGATIVE_WEIGHT;
            }
            if (s->dist[head] == DBL_MAX) {
                /* first visit of the vertex */
                s->touched[s->touched_count] = head;
                s->touched_count += 1;
                prefetch_t0(&s->indptr[head]);
            }
            s->dist[head] = head_val;
            if (s->link != NULL) {
                s->link[head] = tail;
            }
            if (heap_push(&s->heap, NULL, head_val, head) != 0) {
                return EDSGER_ERROR_MEMORY;
            }
            /* path through the head vertex, reached by the other search */
            if (dist_other[head] != DBL_MAX) {
                double candidate = head_val + dist_other[head];
                if (candidate < *mu) {
                    *mu = candidate;
                    *meet = head;
                }
            }
        }
    }
    return EDSGER_OK;
}

static int valid_graph(const edsger_graph* g) {
    return g != NULL && g->indptr != NULL &&
           g->indptr[g->vertex_count] <= g->edge_count &&
           (g->edge_count == 0 || (g->indices != NULL && g->weights != NULL));
}

static void search_graph(Search* s, const edsger_graph* g) {
    s->indptr = g->indptr;
    s->indices = g->indices;
    s->weights = g->weights;
    s->touched_count = 0;
    s->heap.base = NULL;
}

int edsger_bidirectional_dijkstra(const edsger_graph* csr,
                                  const edsger_graph* csc, uint32_t source,
                                  uint32_t target, size_t heap_capacity,
                                  const edsger_bidirectional_arrays* arrays,
                                  double* length, uint32_t* meet) {
    Search fwd, bwd;
    double mu = DBL_MAX;
    uint32_t meeting = UINT32_MAX;
    int status;

    if (!valid_graph(csr) || !valid_graph(csc) ||
        csr->vertex_count != csc->vertex_count ||
        source >= csr->vertex_count || target >= csr->vertex_count ||
        arrays == NULL || arrays->dist_forward == NULL ||
        arrays->dist_backward == NULL || arrays->touched_forward == NULL ||
        arrays->touched_backward == NULL || length == NULL || meet == NULL) {
        return EDSGER_ERROR_ARGUMENT;
    }
    *length = DBL_MAX;
    *meet = UINT32_MAX;

    if (source == target) {
        *length = 0.0;
        *meet = source;
        if (arrays->pred != NULL) {
            arrays->pred[source] = source;
        }
        if (arrays->succ != NULL) {
            arrays->succ[target] = target;
        }
        return EDSGER_OK;
    }

    search_graph(&fwd, csr);
    fwd.dist = arrays->dist_forward;
    fwd.touched = arrays->touched_forward;
    fwd.link = arrays->pred;
    search_graph(&bwd, csc);
    bwd.dist = arrays->dist_backward;
    bwd.touched = arrays->touched_backward;
    bwd.link = arrays->succ;

    status = search_init(&fwd, source, heap_capacity);
    if (status == EDSGER_OK) {
        status = search_init(&bwd, target, heap_capacity);
    }
    while (status == EDSGER_OK) {
        skip_stale(&fwd);
        skip_stale(&bwd);
        /* an empty heap has an infinite smallest key: stop */
        if (fwd.heap.size == 0 || bwd.heap.size == 0 ||
            fwd.heap.nodes[0].key + bwd.heap.nodes[0].key >= mu) {
            break;
        }
        if (fwd.heap.nodes[0].key <= bwd.heap.nodes[0].key) {
            status = scan(&fwd, bwd.dist, &mu, &meeting);
        } else {
            status = scan(&bwd, fwd.dist, &mu, &meeting);
        }
    }
    if (status == EDSGER_OK) {
        *length = mu;
        *meet = meeting;
    }
    search_free(&fwd);
    search_free(&bwd);
    return status;
}
