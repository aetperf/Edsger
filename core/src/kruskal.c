/* Kruskal's algorithm: see edsger.h. */

#include <stdlib.h>

#include "edsger.h"
#include "union_find.h"

int edsger_kruskal(uint32_t vertex_count, size_t edge_count,
                   const uint32_t* tails, const uint32_t* heads,
                   const int64_t* order, int64_t* selected,
                   uint32_t* selected_count) {
    const size_t n = vertex_count;
    uint32_t *parent, *tree_size;
    uint32_t count = 0;
    size_t i;

    if (vertex_count == 0 ||
        (edge_count > 0 && (tails == NULL || heads == NULL)) ||
        (vertex_count > 1 && selected == NULL) || selected_count == NULL) {
        return EDSGER_ERROR_ARGUMENT;
    }
    if (n > SIZE_MAX / sizeof(uint32_t)) {
        return EDSGER_ERROR_MEMORY;
    }
    parent = (uint32_t*)malloc(n * sizeof(uint32_t));
    tree_size = (uint32_t*)malloc(n * sizeof(uint32_t));
    if (parent == NULL || tree_size == NULL) {
        free(parent);
        free(tree_size);
        return EDSGER_ERROR_MEMORY;
    }
    for (i = 0; i < n; i++) {
        parent[i] = (uint32_t)i;
        tree_size[i] = 1;
    }

    /* a single tree has vertex_count - 1 edges: the search stops there */
    for (i = 0; i < edge_count && count < vertex_count - 1; i++) {
        int64_t edge = order != NULL ? order[i] : (int64_t)i;
        uint32_t larger = find_root(parent, tails[edge]);
        uint32_t smaller = find_root(parent, heads[edge]);
        if (larger == smaller) {
            continue;
        }
        /* union by size: the smaller tree goes under the larger one */
        if (tree_size[larger] < tree_size[smaller]) {
            uint32_t swap = larger;
            larger = smaller;
            smaller = swap;
        }
        parent[smaller] = larger;
        tree_size[larger] += tree_size[smaller];
        selected[count++] = edge;
    }
    *selected_count = count;
    free(parent);
    free(tree_size);
    return EDSGER_OK;
}
