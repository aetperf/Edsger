/* Bellman-Ford algorithm: see edsger.h. */

#include <float.h>
#include <stdlib.h>

#include "edsger.h"

static int valid_graph(const edsger_graph* g) {
    return g != NULL && g->vertex_count > 0 && g->indptr != NULL &&
           (g->edge_count == 0 || (g->indices != NULL && g->weights != NULL));
}

/* One round: scan the active vertices in index order and relax their edges.
   Returns whether a path length has changed. */
static int relax_edges(const edsger_graph* g, uint8_t* active, double* dist,
                       uint32_t* pred) {
    const size_t vertex_count = g->vertex_count;
    const uint32_t* indptr = g->indptr;
    const uint32_t* indices = g->indices;
    const double* weights = g->weights;
    int changed = 0;
    size_t i, k;

    for (i = 0; i < vertex_count; i++) {
        size_t end;
        double length;
        if (!active[i]) {
            continue;
        }
        active[i] = 0;
        length = dist[i];
        end = indptr[i + 1];
        for (k = indptr[i]; k < end; k++) {
            size_t other = indices[k];
            double candidate = length + weights[k];
            if (dist[other] > candidate) {
                dist[other] = candidate;
                active[other] = 1;
                if (pred != NULL) {
                    pred[other] = (uint32_t)i;
                }
                changed = 1;
            }
        }
    }
    return changed;
}

int edsger_bellman_ford(const edsger_graph* g, uint32_t origin,
                        edsger_stop_fn stop, void* stop_data, double* dist,
                        uint32_t* pred) {
    size_t vertex_count, round, i;
    uint8_t* active;
    int status = EDSGER_OK;

    if (!valid_graph(g) || origin >= g->vertex_count || dist == NULL) {
        return EDSGER_ERROR_ARGUMENT;
    }
    vertex_count = g->vertex_count;

    /* The active vertices are the ones whose path length has improved since
       they were last scanned. The other ones would relax their edges with the
       same value again, which changes nothing: the path lengths after each
       round are those of the plain algorithm, which scans all the vertices. */
    active = (uint8_t*)calloc(vertex_count, 1);
    if (active == NULL) {
        return EDSGER_ERROR_MEMORY;
    }
    for (i = 0; i < vertex_count; i++) {
        dist[i] = DBL_MAX;
    }
    dist[origin] = 0.0;
    active[origin] = 1;

    for (round = 1; round < vertex_count; round++) {
        if (stop != NULL && stop(stop_data)) {
            status = EDSGER_ERROR_STOPPED;
            break;
        }
        if (!relax_edges(g, active, dist, pred)) {
            break;
        }
    }
    free(active);
    return status;
}

int edsger_has_negative_cycle(const edsger_graph* g, const double* dist,
                              int* found) {
    size_t i, k;

    if (!valid_graph(g) || dist == NULL || found == NULL) {
        return EDSGER_ERROR_ARGUMENT;
    }
    *found = 0;
    for (i = 0; i < g->vertex_count; i++) {
        if (dist[i] == DBL_MAX) {
            continue; /* not reached */
        }
        for (k = g->indptr[i]; k < g->indptr[i + 1]; k++) {
            if (dist[g->indices[k]] > dist[i] + g->weights[k]) {
                *found = 1;
                return EDSGER_OK;
            }
        }
    }
    return EDSGER_OK;
}
