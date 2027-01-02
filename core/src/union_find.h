/* Union-find (disjoint set) forest: an array of parents, a root being its own
   parent. */

#ifndef UNION_FIND_H
#define UNION_FIND_H

#include <stdint.h>

/* Root of the tree of x, with path halving: each visited element is linked to
   its grandparent, which halves the path length at each call. */
static inline uint32_t find_root(uint32_t* parent, uint32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

#endif /* UNION_FIND_H */
