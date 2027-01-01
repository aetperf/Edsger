/*
 * Dijkstra's algorithm: code shared by dijkstra.c and dijkstra_deckey.c.
 *
 * It is included once by each of them, after they have defined the constants:
 *
 * - DIJKSTRA_NAME: name of the function
 * - LAZY: 1 without decrease-key, a new entry is inserted into the heap each
 *   time the path length of a vertex is improved, and the stale entries are
 *   skipped when they are extracted; 0 with decrease-key
 *
 * The branches that depend on LAZY are removed by the compiler.
 *
 * The tentative path lengths are stored in `dist`, which is also the output:
 * DBL_MAX means that the vertex has not been reached. Since the edge weights
 * are non-negative, the path length of a scanned vertex cannot be improved, so
 * that no vertex state is needed: an edge is relaxed if and only if it
 * improves the path length of its head vertex.
 *
 * With decrease-key, the head vertex is then inserted into the heap if its path
 * length was DBL_MAX, or has its key decreased otherwise.
 *
 * Without decrease-key, a new entry is inserted in both cases. The keys
 * inserted for a given vertex are strictly decreasing, so that an extracted
 * entry is stale, and skipped, if and only if its key is larger than the path
 * length of its vertex. Each vertex is scanned once and each edge is relaxed
 * at most once.
 *
 * A negative edge weight is detected when the edge is relaxed: the path length
 * of its head vertex is then smaller than the one of the vertex being scanned.
 * The algorithm stops with an error: it would otherwise corrupt the heap
 * (decrease-key) or possibly loop forever (lazy).
 *
 * With targets, the algorithm stops once all of them have been scanned: their
 * path lengths are then final.
 */

#include <float.h>
#include <stdlib.h>

#include "edsger.h"
#include "heap.h"

int DIJKSTRA_NAME(const edsger_graph* g, uint32_t origin,
                  const uint32_t* targets, size_t target_count,
                  size_t heap_capacity, double* dist, uint32_t* pred) {
    const uint32_t* indptr;
    const uint32_t* indices;
    const double* weights;
    size_t vertex_count, i, idx, edge_end, tail, head, next, next_idx;
    /* early termination: number of distinct targets not scanned yet, and a flag
       for each vertex telling whether it is one of them */
    size_t targets_left = 0;
    unsigned char* is_target = NULL;
    double tail_val, head_val, head_val_old;
    uint32_t* pos = NULL;
    MinHeap heap;
    HeapNode top;
    int status = EDSGER_OK;

    if (g == NULL || g->indptr == NULL || dist == NULL || origin >= g->vertex_count ||
        g->indptr[g->vertex_count] > g->edge_count ||
        (g->edge_count > 0 && (g->indices == NULL || g->weights == NULL)) ||
        (target_count > 0 && targets == NULL)) {
        return EDSGER_ERROR_ARGUMENT;
    }
    vertex_count = g->vertex_count;
    indptr = g->indptr;
    indices = g->indices;
    weights = g->weights;
    for (i = 0; i < target_count; i++) {
        if (targets[i] >= vertex_count) {
            return EDSGER_ERROR_ARGUMENT;
        }
    }

    heap.base = NULL;
    if (!LAZY) {
        /* heap index of each vertex: it does not need to be initialized */
        pos = (uint32_t*)thp_alloc_array(vertex_count, sizeof(uint32_t));
        if (pos == NULL) {
            status = EDSGER_ERROR_MEMORY;
            goto cleanup;
        }
    }
    if (heap_init(&heap, heap_capacity) != 0) {
        status = EDSGER_ERROR_MEMORY;
        goto cleanup;
    }
    if (target_count > 0) {
        is_target = (unsigned char*)calloc(vertex_count, 1);
        if (is_target == NULL) {
            status = EDSGER_ERROR_MEMORY;
            goto cleanup;
        }
        for (i = 0; i < target_count; i++) {
            if (!is_target[targets[i]]) {
                is_target[targets[i]] = 1;
                targets_left += 1;
            }
        }
    }

    for (i = 0; i < vertex_count; i++) {
        dist[i] = DBL_MAX;
    }

    /* the heap has room for at least one node: the insertion cannot fail */
    dist[origin] = 0.0;
    heap_push(&heap, pos, 0.0, origin);

    while (heap.size > 0) {
        /* extract the entry with the smallest key */
        top = heap_pop(&heap, pos);
        tail = top.vert;
        tail_val = top.key;
        if (heap.size > 0) {
            /* The new root is most likely the next vertex to be scanned, and
               its children the ones after that. Their adjacency data is
               requested now, so that it is in the cache when it is needed, as
               well as the path length read by the stale entry test. */
            next = heap.nodes[0].vert;
            if (LAZY) {
                prefetch_t0(&dist[next]);
            }
            next_idx = indptr[next];
            if (next_idx < indptr[next + 1]) {
                prefetch_t0(&weights[next_idx]);
                prefetch_t0(&dist[indices[next_idx]]);
            }
            if (heap.size > 4) {
                for (i = 1; i < 5; i++) {
                    next_idx = indptr[heap.nodes[i].vert];
                    prefetch_t0(&indices[next_idx]);
                    prefetch_t0(&weights[next_idx]);
                }
            }
        }

        /* skip the stale entries: the path length of the vertex has been
           improved since this entry was inserted */
        if (LAZY && tail_val > dist[tail]) {
            continue;
        }

        /* the path length of a vertex is final when it is scanned */
        if (is_target != NULL && is_target[tail]) {
            targets_left -= 1;
            if (targets_left == 0) {
                break;
            }
        }

        edge_end = indptr[tail + 1];
        for (idx = indptr[tail]; idx < edge_end; idx++) {
            head = indices[idx];
            head_val = tail_val + weights[idx];
            if (head_val < tail_val) {
                status = EDSGER_ERROR_NEGATIVE_WEIGHT;
                goto cleanup;
            }
            head_val_old = dist[head];

            if (head_val < head_val_old) {
                dist[head] = head_val;
                if (LAZY || head_val_old == DBL_MAX) {
                    prefetch_t0(&indptr[head]);
                    if (heap_push(&heap, pos, head_val, (uint32_t)head) != 0) {
                        status = EDSGER_ERROR_MEMORY;
                        goto cleanup;
                    }
                } else {
                    /* already in the heap: decrease its key */
                    sift_up(heap.nodes, pos, pos[head], head_val,
                            (uint32_t)head);
                }
                if (pred != NULL) {
                    pred[head] = (uint32_t)tail;
                }
            }
        }
    }

cleanup:
    free(is_target);
    if (!LAZY) {
        thp_free(pos, vertex_count * sizeof(uint32_t));
    }
    heap_release(&heap);
    return status;
}
