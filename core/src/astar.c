/*
 * A* algorithm: see edsger.h.
 *
 * The search is Dijkstra's algorithm on the reduced keys g(v) + h(v), where
 * g(v) is the tentative path length from the source and h(v) the heuristic. It
 * stops as soon as the target is extracted from the priority queue.
 *
 * There is no decrease-key: a vertex is inserted again each time its path
 * length is improved, and the stale entries are skipped. A vertex whose path
 * length is improved after it has been scanned is scanned again, which is what
 * makes the result optimal with an admissible but inconsistent heuristic. With
 * a consistent heuristic, each vertex is scanned at most once.
 */

/* posix_memalign and madvise, with -std=c99 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include <float.h>
#include <math.h>

#include "edsger.h"
#include "heap.h"

typedef struct {
    int kind;
    const double* x;
    const double* y;
    /* coordinates of the target */
    double x_t;
    double y_t;
    double cos_y_t;
    double factor;
} Coordinates;

/* Heuristic of a vertex computed from the coordinates, or zero */
static inline double coordinate_heuristic(const Coordinates* c, size_t v) {
    double dx, dy, a;
    if (c->kind == EDSGER_HEURISTIC_EUCLIDEAN) {
        dx = c->x[v] - c->x_t;
        dy = c->y[v] - c->y_t;
        return c->factor * sqrt(dx * dx + dy * dy);
    }
    if (c->kind == EDSGER_HEURISTIC_HAVERSINE) {
        dx = sin(0.5 * (c->x[v] - c->x_t));
        dy = sin(0.5 * (c->y[v] - c->y_t));
        a = dy * dy + cos(c->y[v]) * c->cos_y_t * dx * dx;
        if (a > 1.0) {
            a = 1.0;
        }
        return c->factor * 2.0 * EDSGER_EARTH_RADIUS * asin(sqrt(a));
    }
    return 0.0;
}

static int valid_heuristic(const edsger_heuristic* h, const double* h_cache) {
    if (h == NULL) {
        return 0;
    }
    switch (h->kind) {
        case EDSGER_HEURISTIC_ARRAY:
            return h->values != NULL;
        case EDSGER_HEURISTIC_ZERO:
            return h_cache != NULL;
        case EDSGER_HEURISTIC_EUCLIDEAN:
        case EDSGER_HEURISTIC_HAVERSINE:
            return h_cache != NULL && h->x != NULL && h->y != NULL;
        default:
            return 0;
    }
}

int edsger_astar(const edsger_graph* g, const edsger_heuristic* heuristic,
                 uint32_t source, uint32_t target, size_t heap_capacity,
                 double* dist, uint32_t* touched, double* h_cache,
                 uint32_t* pred, double* length) {
    const uint32_t *indptr, *indices;
    const double *weights, *hval;
    Coordinates c = {0, NULL, NULL, 0.0, 0.0, 0.0, 0.0};
    size_t touched_count, i, idx, edge_end;
    MinHeap heap;
    int status = EDSGER_OK;
    int cached;

    if (g == NULL || g->indptr == NULL || source >= g->vertex_count ||
        target >= g->vertex_count ||
        g->indptr[g->vertex_count] > g->edge_count ||
        (g->edge_count > 0 && (g->indices == NULL || g->weights == NULL)) ||
        !valid_heuristic(heuristic, h_cache) || dist == NULL ||
        touched == NULL || length == NULL) {
        return EDSGER_ERROR_ARGUMENT;
    }
    indptr = g->indptr;
    indices = g->indices;
    weights = g->weights;

    cached = heuristic->kind != EDSGER_HEURISTIC_ARRAY;
    hval = cached ? h_cache : heuristic->values;
    c.kind = heuristic->kind;
    if (c.kind == EDSGER_HEURISTIC_EUCLIDEAN ||
        c.kind == EDSGER_HEURISTIC_HAVERSINE) {
        c.x = heuristic->x;
        c.y = heuristic->y;
        c.x_t = c.x[target];
        c.y_t = c.y[target];
        c.cos_y_t = cos(c.y_t);
        c.factor = heuristic->factor;
    }

    *length = DBL_MAX;
    if (heap_init(&heap, heap_capacity) != 0) {
        return EDSGER_ERROR_MEMORY;
    }

    /* the heap has room for at least one node: the insertion cannot fail */
    dist[source] = 0.0;
    touched[0] = source;
    touched_count = 1;
    if (cached) {
        h_cache[source] = coordinate_heuristic(&c, source);
    }
    if (pred != NULL) {
        pred[source] = source;
    }
    heap_push(&heap, NULL, hval[source], source);

    while (heap.size > 0) {
        const HeapNode top = heap_pop(&heap, NULL);
        const uint32_t tail = top.vert;
        const double tail_val = dist[tail];

        if (heap.size > 0) {
            /* adjacency of the next vertex to be scanned, most likely */
            size_t next = heap.nodes[0].vert;
            size_t next_idx = indptr[next];
            prefetch_t0(&dist[next]);
            if (next_idx < indptr[next + 1]) {
                prefetch_t0(&weights[next_idx]);
                prefetch_t0(&dist[indices[next_idx]]);
            }
        }

        /* skip the stale entries: the key of a vertex is g + h, computed again
           with the same operation as when the entry was inserted */
        if (top.key > tail_val + hval[tail]) {
            continue;
        }
        /* the target is extracted: its path length is final */
        if (tail == target) {
            *length = tail_val;
            break;
        }

        edge_end = indptr[(size_t)tail + 1];
        for (idx = indptr[tail]; idx < edge_end; idx++) {
            const uint32_t head = indices[idx];
            const double head_val = tail_val + weights[idx];

            if (head_val < dist[head]) {
                if (head_val < tail_val) {
                    /* the search could otherwise loop forever */
                    status = EDSGER_ERROR_NEGATIVE_WEIGHT;
                    goto cleanup;
                }
                if (dist[head] == DBL_MAX) {
                    /* first visit of the vertex */
                    touched[touched_count] = head;
                    touched_count += 1;
                    if (cached) {
                        h_cache[head] = coordinate_heuristic(&c, head);
                    }
                    prefetch_t0(&indptr[head]);
                }
                dist[head] = head_val;
                if (pred != NULL) {
                    pred[head] = tail;
                }
                if (heap_push(&heap, NULL, head_val + hval[head], head) != 0) {
                    status = EDSGER_ERROR_MEMORY;
                    goto cleanup;
                }
            }
        }
    }

cleanup:
    for (i = 0; i < touched_count; i++) {
        dist[touched[i]] = DBL_MAX;
    }
    heap_release(&heap);
    return status;
}
