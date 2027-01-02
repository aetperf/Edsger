/* Checks of the graph arrays, and status messages: see edsger.h. */

#include <string.h>

#include "edsger.h"

const char* edsger_status_message(int status) {
    switch (status) {
        case EDSGER_OK:
            return "success";
        case EDSGER_ERROR_MEMORY:
            return "a memory allocation failed";
        case EDSGER_ERROR_NEGATIVE_WEIGHT:
            return "an edge weight is negative";
        case EDSGER_ERROR_ARGUMENT:
            return "invalid argument: missing array, empty graph, or vertex "
                   "out of bounds";
        case EDSGER_ERROR_POINTER_BOUNDS:
            return "the pointers should start at 0 and end at the edge count";
        case EDSGER_ERROR_POINTER_ORDER:
            return "the pointers should be non-decreasing";
        case EDSGER_ERROR_INDEX:
            return "the indices should be smaller than the vertex count";
        case EDSGER_ERROR_NAN_WEIGHT:
            return "an edge weight is NaN";
        case EDSGER_ERROR_STOPPED:
            return "the computation was stopped";
        case EDSGER_ERROR_CONVERGENCE:
            return "the iterations have not converged";
        default:
            return "unknown status";
    }
}

int edsger_check_graph(const edsger_graph* g, int nonnegative) {
    size_t i, vertex_count, edge_count;
    int invalid = 0, negative = 0;

    if (g == NULL || g->vertex_count == 0 || g->indptr == NULL ||
        (g->edge_count > 0 && g->indices == NULL)) {
        return EDSGER_ERROR_ARGUMENT;
    }
    vertex_count = g->vertex_count;
    edge_count = g->edge_count;

    if (g->indptr[0] != 0 || g->indptr[vertex_count] != edge_count) {
        return EDSGER_ERROR_POINTER_BOUNDS;
    }
    for (i = 0; i < vertex_count; i++) {
        invalid |= g->indptr[i] > g->indptr[i + 1];
    }
    if (invalid) {
        return EDSGER_ERROR_POINTER_ORDER;
    }

    for (i = 0; i < edge_count; i++) {
        invalid |= g->indices[i] >= vertex_count;
    }
    if (invalid) {
        return EDSGER_ERROR_INDEX;
    }

    if (g->weights != NULL) {
        /* The bits are tested, not the values: with -ffinite-math-only, the
           compiler may assume that there is no NaN, and remove the test. -0.0
           is not a negative weight. */
        for (i = 0; i < edge_count; i++) {
            uint64_t bits, magnitude;
            memcpy(&bits, &g->weights[i], sizeof(bits));
            magnitude = bits & UINT64_C(0x7fffffffffffffff);
            invalid |= magnitude > UINT64_C(0x7ff0000000000000);
            negative |= (bits != magnitude) & (magnitude != 0);
        }
        if (invalid) {
            return EDSGER_ERROR_NAN_WEIGHT;
        }
        if (negative && nonnegative) {
            return EDSGER_ERROR_NEGATIVE_WEIGHT;
        }
    }
    return EDSGER_OK;
}
