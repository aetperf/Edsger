/* Connected components: see edsger.h. */

#include <stdlib.h>
#include <string.h>

#include "edsger.h"

#define UNSET UINT32_MAX

static int valid_arguments(const edsger_graph* g, const uint32_t* labels,
                           const uint32_t* component_count) {
    return g != NULL && g->vertex_count > 0 && g->indptr != NULL &&
           (g->edge_count == 0 || g->indices != NULL) && labels != NULL &&
           component_count != NULL;
}

/* Root of the tree of x in a union-find forest, a root being its own parent,
   with path halving: each visited vertex is linked to its grandparent. */
static inline uint32_t find_root(uint32_t* parent, uint32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

int edsger_weak_components(const edsger_graph* g, uint32_t* labels,
                           uint32_t* component_count) {
    /* the forest, where the root of each tree is its smallest vertex */
    uint32_t* parent = labels;
    uint32_t vertex, count = 0;

    if (!valid_arguments(g, labels, component_count)) {
        return EDSGER_ERROR_ARGUMENT;
    }
    for (vertex = 0; vertex < g->vertex_count; vertex++) {
        parent[vertex] = vertex;
    }
    for (vertex = 0; vertex < g->vertex_count; vertex++) {
        uint32_t root = find_root(parent, vertex);
        size_t k, end = g->indptr[(size_t)vertex + 1];
        for (k = g->indptr[vertex]; k < end; k++) {
            uint32_t other = find_root(parent, g->indices[k]);
            if (other == root) {
                continue;
            }
            if (other < root) {
                parent[root] = other;
                root = other;
            } else {
                parent[other] = root;
            }
        }
    }
    /* The parents are replaced by the labels, in place: the parent of a vertex
       is smaller, so that it already has its label. */
    for (vertex = 0; vertex < g->vertex_count; vertex++) {
        if (parent[vertex] == vertex) {
            labels[vertex] = count++;
        } else {
            labels[vertex] = labels[parent[vertex]];
        }
    }
    *component_count = count;
    return EDSGER_OK;
}

/* Work arrays of edsger_strong_components, of vertex_count elements */
typedef struct {
    /* The depth-first search stack is at the start of the array, and the
       stack of the visited vertices that wait for their component at its end:
       a vertex is in one of them at most. */
    uint32_t* stack;
    /* next edge of each vertex of the depth-first search stack */
    uint32_t* next_edge;
    uint8_t* is_root;
} scc_arrays;

/* Pearce's algorithm. rindex is 0 for the vertices that are not discovered,
   then the visit index of the vertex or of an older one that it can reach,
   from 1, and at last the label of its component: these decrease from
   vertex_count, and are always larger than the indices in use. Returns the
   next label. */
static size_t pearce(const edsger_graph* g, uint32_t* rindex, scc_arrays work) {
    const uint32_t* indptr = g->indptr;
    const uint32_t* indices = g->indices;
    uint32_t* stack = work.stack;
    uint32_t* next_edge = work.next_edge;
    uint8_t* is_root = work.is_root;
    const size_t n = g->vertex_count;
    size_t start, index = 1, component = n, waiting = n;

    for (start = 0; start < n; start++) {
        size_t depth;
        if (rindex[start] != 0) {
            continue;
        }
        stack[0] = (uint32_t)start;
        next_edge[0] = indptr[start];
        depth = 1;
        rindex[start] = (uint32_t)index++;
        is_root[start] = 1;

        while (depth > 0) {
            size_t vertex = stack[depth - 1];
            size_t k = next_edge[depth - 1];
            size_t end = indptr[vertex + 1];
            int descended = 0;

            while (k < end) {
                size_t other = indices[k++];
                if (rindex[other] == 0) {
                    /* visit this vertex, then resume from the next edge */
                    next_edge[depth - 1] = (uint32_t)k;
                    stack[depth] = (uint32_t)other;
                    next_edge[depth] = indptr[other];
                    depth++;
                    rindex[other] = (uint32_t)index++;
                    is_root[other] = 1;
                    descended = 1;
                    break;
                }
                if (rindex[other] < rindex[vertex]) {
                    rindex[vertex] = rindex[other];
                    is_root[vertex] = 0;
                }
            }
            if (descended) {
                continue;
            }

            /* all the edges of the vertex are scanned */
            depth--;
            if (is_root[vertex]) {
                /* it forms a component with the vertices that were visited
                   after it and are still waiting */
                index--;
                while (waiting < n && rindex[vertex] <= rindex[stack[waiting]]) {
                    rindex[stack[waiting++]] = (uint32_t)component;
                    index--;
                }
                rindex[vertex] = (uint32_t)component--;
            } else {
                stack[--waiting] = (uint32_t)vertex;
            }

            /* back to the parent vertex */
            if (depth > 0) {
                size_t parent = stack[depth - 1];
                if (rindex[vertex] < rindex[parent]) {
                    rindex[parent] = rindex[vertex];
                    is_root[parent] = 0;
                }
            }
        }
    }
    return component;
}

int edsger_strong_components(const edsger_graph* g, uint32_t* labels,
                             uint32_t* component_count) {
    scc_arrays work;
    size_t n, i, component, count, size;
    uint32_t new_label = 0;
    int status = EDSGER_OK;

    if (!valid_arguments(g, labels, component_count)) {
        return EDSGER_ERROR_ARGUMENT;
    }
    n = g->vertex_count;
    if (n > SIZE_MAX / sizeof(uint32_t)) {
        return EDSGER_ERROR_MEMORY;
    }
    size = n * sizeof(uint32_t);
    work.stack = (uint32_t*)malloc(size);
    work.next_edge = (uint32_t*)malloc(size);
    work.is_root = (uint8_t*)malloc(n);

    if (work.stack == NULL || work.next_edge == NULL || work.is_root == NULL) {
        status = EDSGER_ERROR_MEMORY;
    } else {
        uint32_t* renumbered = work.next_edge;
        memset(labels, 0, size);
        component = pearce(g, labels, work);
        count = n - component;

        /* the labels are in [component + 1, n]: renumber them in the order of
           the smallest vertex of each component */
        for (i = 0; i < count; i++) {
            renumbered[i] = UNSET;
        }
        for (i = 0; i < n; i++) {
            size_t label = labels[i] - component - 1;
            if (renumbered[label] == UNSET) {
                renumbered[label] = new_label++;
            }
            labels[i] = renumbered[label];
        }
        *component_count = (uint32_t)count;
    }
    free(work.stack);
    free(work.next_edge);
    free(work.is_root);
    return status;
}
