/* Breadth-first search: see edsger.h. */

#include <string.h>

#include "edsger.h"

int edsger_bfs(const edsger_graph* g, uint32_t origin, uint32_t* order,
               uint8_t* visited, uint32_t* pred, uint32_t* visited_count) {
    size_t head = 0, tail = 1;
    const uint32_t* indptr;
    const uint32_t* indices;

    if (g == NULL || g->indptr == NULL || order == NULL || visited == NULL ||
        visited_count == NULL || origin >= g->vertex_count ||
        (g->edge_count > 0 && g->indices == NULL)) {
        return EDSGER_ERROR_ARGUMENT;
    }
    indptr = g->indptr;
    indices = g->indices;

    memset(visited, 0, g->vertex_count);
    visited[origin] = 1;
    order[0] = origin;

    /* order is also the queue */
    while (head < tail) {
        uint32_t vertex = order[head++];
        size_t k, end = indptr[(size_t)vertex + 1];
        for (k = indptr[vertex]; k < end; k++) {
            uint32_t other = indices[k];
            if (!visited[other]) {
                visited[other] = 1;
                if (pred != NULL) {
                    pred[other] = vertex;
                }
                order[tail++] = other;
            }
        }
    }
    *visited_count = (uint32_t)tail;
    return EDSGER_OK;
}
