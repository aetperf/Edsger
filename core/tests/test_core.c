/* Tests of the C core, without Python: see the Makefile of core/. */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "edsger.h"

static int failures = 0;

#define CHECK(condition)                                               \
    do {                                                               \
        if (!(condition)) {                                            \
            printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
            failures++;                                                \
        }                                                              \
    } while (0)

typedef int (*dijkstra_fn)(const edsger_graph*, uint32_t, const uint32_t*,
                           size_t, size_t, double*, uint32_t*);

#define NONE UINT32_MAX

/* 0 -> 1 (4), 0 -> 2 (1), 2 -> 1 (2), 1 -> 3 (5), and 4 alone */
static const uint32_t INDPTR[] = {0, 2, 3, 4, 4, 4};
static const uint32_t INDICES[] = {1, 2, 3, 1};
static const double WEIGHTS[] = {4.0, 1.0, 5.0, 2.0};
static const edsger_graph SMALL = {5, 4, INDPTR, INDICES, WEIGHTS};

static void test_small_graph(dijkstra_fn dijkstra) {
    const double expected[] = {0.0, 3.0, 1.0, 8.0, DBL_MAX};
    const uint32_t expected_pred[] = {NONE, 2, 0, 1, NONE};
    double dist[5];
    uint32_t pred[5] = {NONE, NONE, NONE, NONE, NONE};

    CHECK(dijkstra(&SMALL, 0, NULL, 0, 5, dist, pred) == EDSGER_OK);
    CHECK(memcmp(dist, expected, sizeof(dist)) == 0);
    CHECK(memcmp(pred, expected_pred, sizeof(pred)) == 0);
    /* without the predecessors, and from a vertex without edge */
    CHECK(dijkstra(&SMALL, 0, NULL, 0, 0, dist, NULL) == EDSGER_OK);
    CHECK(memcmp(dist, expected, sizeof(dist)) == 0);
    CHECK(dijkstra(&SMALL, 4, NULL, 0, 1, dist, NULL) == EDSGER_OK);
    CHECK(dist[4] == 0.0 && dist[0] == DBL_MAX);
}

static void test_targets(dijkstra_fn dijkstra) {
    const uint32_t targets[] = {1, 2, 1}; /* with a duplicate */
    const uint32_t unreachable[] = {4};
    double dist[5];

    CHECK(dijkstra(&SMALL, 0, targets, 3, 5, dist, NULL) == EDSGER_OK);
    CHECK(dist[1] == 3.0 && dist[2] == 1.0);
    CHECK(dist[3] == DBL_MAX); /* the search has stopped before */
    CHECK(dijkstra(&SMALL, 0, unreachable, 1, 5, dist, NULL) == EDSGER_OK);
    CHECK(dist[4] == DBL_MAX && dist[3] == 8.0);
}

static void test_no_edge(dijkstra_fn dijkstra) {
    const uint32_t indptr[] = {0, 0};
    const edsger_graph g = {1, 0, indptr, NULL, NULL};
    double dist[1];

    CHECK(edsger_check_graph(&g, 1) == EDSGER_OK);
    CHECK(dijkstra(&g, 0, NULL, 0, 1, dist, NULL) == EDSGER_OK);
    CHECK(dist[0] == 0.0);
}

static uint32_t next_random(uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return *state >> 8;
}

/* Against Bellman-Ford, on random graphs. The heap starts with a capacity of 1
   and grows, past the 2 MB from which the large pages are used. */
static void test_random_graph(dijkstra_fn dijkstra, uint32_t n, uint32_t degree) {
    uint32_t m = n * degree, i, k, state = n;
    uint32_t* indptr = malloc((n + 1) * sizeof(uint32_t));
    uint32_t* indices = malloc(m * sizeof(uint32_t));
    double* weights = malloc(m * sizeof(double));
    double* dist = malloc(n * sizeof(double));
    double* expected = malloc(n * sizeof(double));
    uint32_t* pred = malloc(n * sizeof(uint32_t));
    edsger_graph g;
    int changed = 1;

    if (!indptr || !indices || !weights || !dist || !expected || !pred) {
        printf("out of memory\n");
        exit(1);
    }
    for (i = 0; i <= n; i++) {
        indptr[i] = i * degree;
    }
    for (k = 0; k < m; k++) {
        indices[k] = next_random(&state) % n;
        weights[k] = next_random(&state) % 1000;
    }
    g.vertex_count = n;
    g.edge_count = m;
    g.indptr = indptr;
    g.indices = indices;
    g.weights = weights;
    for (i = 0; i < n; i++) {
        expected[i] = DBL_MAX;
        pred[i] = NONE;
    }
    expected[0] = 0.0;
    while (changed) {
        changed = 0;
        for (i = 0; i < n; i++) {
            for (k = indptr[i]; expected[i] < DBL_MAX && k < indptr[i + 1]; k++) {
                if (expected[i] + weights[k] < expected[indices[k]]) {
                    expected[indices[k]] = expected[i] + weights[k];
                    changed = 1;
                }
            }
        }
    }

    CHECK(edsger_check_graph(&g, 1) == EDSGER_OK);
    CHECK(dijkstra(&g, 0, NULL, 0, 1, dist, pred) == EDSGER_OK);
    CHECK(memcmp(dist, expected, n * sizeof(double)) == 0);
    for (i = 1; i < n; i++) {
        CHECK((pred[i] == NONE) == (dist[i] == DBL_MAX));
        CHECK(pred[i] == NONE || dist[pred[i]] <= dist[i]);
    }
    free(indptr);
    free(indices);
    free(weights);
    free(dist);
    free(expected);
    free(pred);
}

static void test_errors(dijkstra_fn dijkstra) {
    const double negative[] = {4.0, 1.0, 5.0, -2.0};
    const uint32_t outside[] = {1, 5};
    edsger_graph g = SMALL;
    double dist[5];

    CHECK(dijkstra(NULL, 0, NULL, 0, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    CHECK(dijkstra(&g, 5, NULL, 0, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    CHECK(dijkstra(&g, 0, NULL, 0, 5, NULL, NULL) == EDSGER_ERROR_ARGUMENT);
    CHECK(dijkstra(&g, 0, NULL, 1, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    CHECK(dijkstra(&g, 0, outside, 2, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    CHECK(dijkstra(&g, 0, NULL, 0, SIZE_MAX / 8, dist, NULL) ==
          EDSGER_ERROR_MEMORY);
    /* the capacity plus the padding of the heap overflows */
    CHECK(dijkstra(&g, 0, NULL, 0, SIZE_MAX, dist, NULL) ==
          EDSGER_ERROR_MEMORY);
    CHECK(dijkstra(&g, 0, NULL, 0, SIZE_MAX - 7, dist, NULL) ==
          EDSGER_ERROR_MEMORY);
    g.weights = negative;
    CHECK(dijkstra(&g, 0, NULL, 0, 5, dist, NULL) ==
          EDSGER_ERROR_NEGATIVE_WEIGHT);
    g.weights = NULL;
    CHECK(dijkstra(&g, 0, NULL, 0, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    g = SMALL;
    g.edge_count = 3;
    CHECK(dijkstra(&g, 0, NULL, 0, 5, dist, NULL) == EDSGER_ERROR_ARGUMENT);
}

static int check_with(const uint32_t* indptr, const uint32_t* indices,
                      const double* weights, int nonnegative) {
    edsger_graph g = {2, 2, NULL, NULL, NULL};
    g.indptr = indptr;
    g.indices = indices;
    g.weights = weights;
    return edsger_check_graph(&g, nonnegative);
}

static void test_check_graph(void) {
    const uint32_t indptr[] = {0, 1, 2};
    const uint32_t start[] = {1, 1, 2};
    const uint32_t end[] = {0, 1, 1};
    const uint32_t order[] = {0, 3, 2};
    const uint32_t indices[] = {1, 0};
    const uint32_t outside[] = {1, 2};
    const double valid[] = {0.0, INFINITY};
    const double negative[] = {1.0, -1e-300};
    const double negative_zero[] = {-0.0, 1.0};
    double nan_weight[] = {1.0, 0.0};
    const uint64_t nan_bits[] = {UINT64_C(0x7ff8000000000000),
                                 UINT64_C(0xfff0000000000001)};
    const edsger_graph empty = {0, 0, indptr, NULL, NULL};
    int i;

    CHECK(edsger_check_graph(&SMALL, 1) == EDSGER_OK);
    CHECK(edsger_check_graph(NULL, 1) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_check_graph(&empty, 1) == EDSGER_ERROR_ARGUMENT);
    CHECK(check_with(indptr, NULL, NULL, 1) == EDSGER_ERROR_ARGUMENT);
    CHECK(check_with(indptr, indices, NULL, 1) == EDSGER_OK);
    CHECK(check_with(indptr, indices, valid, 1) == EDSGER_OK);
    CHECK(check_with(start, indices, valid, 1) == EDSGER_ERROR_POINTER_BOUNDS);
    CHECK(check_with(end, indices, valid, 1) == EDSGER_ERROR_POINTER_BOUNDS);
    CHECK(check_with(order, indices, valid, 1) == EDSGER_ERROR_POINTER_ORDER);
    CHECK(check_with(indptr, outside, valid, 1) == EDSGER_ERROR_INDEX);
    CHECK(check_with(indptr, indices, negative, 1) ==
          EDSGER_ERROR_NEGATIVE_WEIGHT);
    CHECK(check_with(indptr, indices, negative, 0) == EDSGER_OK);
    CHECK(check_with(indptr, indices, negative_zero, 1) == EDSGER_OK);
    for (i = 0; i < 2; i++) {
        memcpy(&nan_weight[1], &nan_bits[i], sizeof(double));
        CHECK(check_with(indptr, indices, nan_weight, 1) ==
              EDSGER_ERROR_NAN_WEIGHT);
        CHECK(check_with(indptr, indices, nan_weight, 0) ==
              EDSGER_ERROR_NAN_WEIGHT);
    }
}

static void test_status_message(void) {
    int status;
    for (status = EDSGER_ERROR_CONVERGENCE; status <= EDSGER_OK; status++) {
        CHECK(strcmp(edsger_status_message(status), "unknown status") != 0);
    }
    CHECK(strcmp(edsger_status_message(1), "unknown status") == 0);
}

static void test_bfs(void) {
    const uint32_t expected_order[] = {0, 1, 2, 3};
    const uint32_t expected_pred[] = {NONE, 0, 0, 1, NONE};
    const uint8_t expected_visited[] = {1, 1, 1, 1, 0};
    const uint32_t indptr[] = {0, 0};
    const edsger_graph no_edge = {1, 0, indptr, NULL, NULL};
    edsger_graph g = SMALL;
    uint32_t order[5], count = 0;
    uint32_t pred[5] = {NONE, NONE, NONE, NONE, NONE};
    uint8_t visited[5] = {7, 7, 7, 7, 7};

    g.weights = NULL;
    CHECK(edsger_bfs(&g, 0, order, visited, pred, &count) == EDSGER_OK);
    CHECK(count == 4);
    CHECK(memcmp(order, expected_order, sizeof(expected_order)) == 0);
    CHECK(memcmp(pred, expected_pred, sizeof(pred)) == 0);
    CHECK(memcmp(visited, expected_visited, sizeof(visited)) == 0);
    CHECK(edsger_bfs(&g, 4, order, visited, NULL, &count) == EDSGER_OK);
    CHECK(count == 1 && order[0] == 4 && visited[4] && !visited[0]);
    CHECK(edsger_bfs(&no_edge, 0, order, visited, NULL, &count) == EDSGER_OK);
    CHECK(count == 1);

    CHECK(edsger_bfs(NULL, 0, order, visited, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bfs(&g, 5, order, visited, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bfs(&g, 0, NULL, visited, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bfs(&g, 0, order, NULL, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bfs(&g, 0, order, visited, NULL, NULL) ==
          EDSGER_ERROR_ARGUMENT);
}

static int bellman_ford(const edsger_graph* g, uint32_t origin,
                        const uint32_t* targets, size_t target_count,
                        size_t heap_capacity, double* dist, uint32_t* pred) {
    (void)targets;
    (void)target_count;
    (void)heap_capacity;
    return edsger_bellman_ford(g, origin, NULL, NULL, dist, pred);
}

static int countdown(void* data) {
    int* calls = data;
    return --*calls < 0;
}

static void test_bellman_ford(void) {
    /* the edge 1 -> 3 is negative; the second graph has a cycle 1 -> 2 -> 1 */
    const double negative[] = {4.0, 1.0, -5.0, 2.0};
    const double expected[] = {0.0, 3.0, 1.0, -2.0, DBL_MAX};
    const uint32_t cycle_indptr[] = {0, 1, 2, 3, 3};
    const uint32_t cycle_indices[] = {1, 2, 1};
    const double cycle_weights[] = {1.0, 1.0, -2.0};
    const edsger_graph cycle = {4, 3, cycle_indptr, cycle_indices,
                                cycle_weights};
    edsger_graph g = SMALL;
    double dist[5];
    int found = 7, calls;

    test_small_graph(bellman_ford);
    test_no_edge(bellman_ford);
    test_random_graph(bellman_ford, 1000, 10);

    g.weights = negative;
    CHECK(edsger_bellman_ford(&g, 0, NULL, NULL, dist, NULL) == EDSGER_OK);
    CHECK(memcmp(dist, expected, sizeof(dist)) == 0);
    CHECK(edsger_has_negative_cycle(&g, dist, &found) == EDSGER_OK);
    CHECK(found == 0);

    CHECK(edsger_bellman_ford(&cycle, 0, NULL, NULL, dist, NULL) == EDSGER_OK);
    CHECK(edsger_has_negative_cycle(&cycle, dist, &found) == EDSGER_OK);
    CHECK(found == 1);
    /* the cycle cannot be reached from this vertex */
    CHECK(edsger_bellman_ford(&cycle, 3, NULL, NULL, dist, NULL) == EDSGER_OK);
    CHECK(edsger_has_negative_cycle(&cycle, dist, &found) == EDSGER_OK);
    CHECK(found == 0);

    calls = 1;
    CHECK(edsger_bellman_ford(&cycle, 0, countdown, &calls, dist, NULL) ==
          EDSGER_ERROR_STOPPED);
    calls = 10;
    CHECK(edsger_bellman_ford(&cycle, 0, countdown, &calls, dist, NULL) ==
          EDSGER_OK);
    CHECK(calls == 7);

    CHECK(edsger_bellman_ford(NULL, 0, NULL, NULL, dist, NULL) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bellman_ford(&g, 5, NULL, NULL, dist, NULL) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bellman_ford(&g, 0, NULL, NULL, NULL, NULL) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_has_negative_cycle(&g, NULL, &found) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_has_negative_cycle(&g, dist, NULL) == EDSGER_ERROR_ARGUMENT);
    g.weights = NULL;
    CHECK(edsger_bellman_ford(&g, 0, NULL, NULL, dist, NULL) ==
          EDSGER_ERROR_ARGUMENT);
}

typedef int (*components_fn)(const edsger_graph*, uint32_t*, uint32_t*);

/* Against the reachability matrix, on small random graphs */
static void test_random_components(components_fn components, int strong) {
    enum { N = 40 };
    static uint8_t reach[N][N];
    uint32_t seed;

    for (seed = 1; seed <= 200; seed++) {
        uint32_t m = seed % 80, state = seed, count = 0, expected_count = 0;
        uint32_t indptr[N + 1] = {0}, indices[80], tails[80];
        uint32_t labels[N], expected[N];
        edsger_graph g = {N, 0, NULL, NULL, NULL};
        uint32_t i, j, k, position = 0;

        memset(reach, 0, sizeof(reach));
        for (k = 0; k < m; k++) {
            tails[k] = next_random(&state) % N;
        }
        for (i = 0; i < N; i++) {
            reach[i][i] = 1;
            for (k = 0; k < m; k++) {
                if (tails[k] == i) {
                    j = next_random(&state) % N;
                    indices[position++] = j;
                    reach[i][j] = 1;
                    if (!strong) {
                        reach[j][i] = 1;
                    }
                }
            }
            indptr[i + 1] = position;
        }
        for (k = 0; k < N; k++) {
            for (i = 0; i < N; i++) {
                for (j = 0; j < N; j++) {
                    reach[i][j] |= reach[i][k] & reach[k][j];
                }
            }
        }
        for (i = 0; i < N; i++) {
            for (j = 0; j < i && !(reach[i][j] && reach[j][i]); j++) {
            }
            expected[i] = j < i ? expected[j] : expected_count++;
        }
        g.edge_count = m;
        g.indptr = indptr;
        g.indices = indices;
        CHECK(components(&g, labels, &count) == EDSGER_OK);
        CHECK(count == expected_count);
        CHECK(memcmp(labels, expected, sizeof(labels)) == 0);
    }
}

static void test_components(components_fn components, int strong) {
    enum { LARGE = 1000000 };
    uint32_t* indptr = malloc((LARGE + 1) * sizeof(uint32_t));
    uint32_t* indices = malloc(LARGE * sizeof(uint32_t));
    uint32_t* labels = malloc(LARGE * sizeof(uint32_t));
    edsger_graph g = {LARGE, LARGE, NULL, NULL, NULL};
    uint32_t i, count = 0;

    if (!indptr || !indices || !labels) {
        printf("out of memory\n");
        exit(1);
    }
    test_random_components(components, strong);

    /* a cycle, then a path: as deep as the graph is large */
    for (i = 0; i < LARGE; i++) {
        indptr[i] = i;
        indices[i] = (i + 1) % LARGE;
    }
    indptr[LARGE] = LARGE;
    g.indptr = indptr;
    g.indices = indices;
    CHECK(components(&g, labels, &count) == EDSGER_OK);
    CHECK(count == 1 && labels[0] == 0 && labels[LARGE - 1] == 0);
    indptr[LARGE] = g.edge_count = LARGE - 1;
    CHECK(components(&g, labels, &count) == EDSGER_OK);
    CHECK(count == (strong ? LARGE : 1));
    CHECK(labels[LARGE - 1] == (strong ? LARGE - 1 : 0));

    CHECK(components(NULL, labels, &count) == EDSGER_ERROR_ARGUMENT);
    CHECK(components(&g, NULL, &count) == EDSGER_ERROR_ARGUMENT);
    CHECK(components(&g, labels, NULL) == EDSGER_ERROR_ARGUMENT);
    g.indices = NULL;
    CHECK(components(&g, labels, &count) == EDSGER_ERROR_ARGUMENT);
    free(indptr);
    free(indices);
    free(labels);
}

static int close_to(const double* x, const double* expected, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (!(x[i] - expected[i] < 1e-9 && expected[i] - x[i] < 1e-9)) {
            return 0;
        }
    }
    return 1;
}

static void test_centrality(void) {
    /* 0 -> 1, 1 -> 2, 2 -> 0, 2 -> 1, then 3 alone */
    const uint32_t csr_indptr[] = {0, 1, 2, 4, 4};
    const uint32_t csr_indices[] = {1, 2, 0, 1};
    const uint32_t csc_indptr[] = {0, 1, 3, 4, 4};
    const uint32_t csc_indices[] = {2, 0, 2, 1};
    const double ones[] = {1.0, 1.0, 1.0, 1.0};
    const double third[] = {1.0 / 3, 1.0 / 3, 1.0 / 3, 0.0};
    const double inverse[] = {1.0, 1.0, 0.5, 0.0};
    const double beta[] = {1.0, 1.0, 1.0, 0.0};
    edsger_graph csr = {4, 4, NULL, NULL, NULL};
    edsger_graph csc = {4, 4, NULL, NULL, NULL};
    double x[4], y[4], expected[4], residual[4], nan_start[4], bad_weights[4];
    const uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
    uint32_t count = 0;
    int weighted, calls;

    csr.indptr = csr_indptr;
    csr.indices = csr_indices;
    csc.indptr = csc_indptr;
    csc.indices = csc_indices;
    for (weighted = 0; weighted < 2; weighted++) {
        csr.weights = csc.weights = weighted ? ones : NULL;

        /* fixed point of each iteration */
        CHECK(edsger_pagerank(&csc, inverse, third, third, third, 0.85, 1e-12,
                              1000, NULL, NULL, x, &count) == EDSGER_OK);
        CHECK(count > 1 && count < 1000);
        residual[0] = 0.85 * x[2] / 2 + 0.05;
        residual[1] = 0.85 * (x[0] + x[2] / 2) + 0.05;
        residual[2] = 0.85 * x[1] + 0.05;
        residual[3] = 0.0;
        CHECK(close_to(x, residual, 4));
        expected[0] = x[0] + x[1] + x[2];
        residual[0] = 1.0;
        CHECK(close_to(expected, residual, 1));

        CHECK(edsger_katz(&csc, 0.1, beta, 1e-12, 1000, NULL, NULL, x,
                          &count) == EDSGER_OK);
        residual[0] = 0.1 * x[2] + 1;
        residual[1] = 0.1 * (x[0] + x[2]) + 1;
        residual[2] = 0.1 * x[1] + 1;
        residual[3] = 0.0;
        CHECK(close_to(x, residual, 4));
        /* alpha is too large */
        CHECK(edsger_katz(&csc, 5.0, beta, 1e-12, 100000, NULL, NULL, x,
                          &count) == EDSGER_ERROR_CONVERGENCE);

        /* the hubs are 1/golden ratio for 0, 0 for 1 and 1 for 2 */
        CHECK(edsger_hits(&csr, &csc, third, 1e-12, 1000, NULL, NULL, x, y,
                          &count) == EDSGER_OK);
        expected[0] = 0.6180339887498949;
        expected[1] = 0.0;
        expected[2] = 1.0;
        expected[3] = 0.0;
        CHECK(close_to(x, expected, 4));
        expected[1] = 1.0;
        expected[2] = 0.0;
        CHECK(close_to(y, expected, 4));
    }

    /* not enough iterations, NaN values, interruption */
    CHECK(edsger_pagerank(&csc, inverse, third, third, third, 0.85, 1e-12, 3,
                          NULL, NULL, x, &count) == EDSGER_ERROR_CONVERGENCE);
    memcpy(nan_start, third, sizeof(third));
    memcpy(&nan_start[1], &nan_bits, sizeof(double));
    calls = 1000;
    CHECK(edsger_pagerank(&csc, inverse, third, third, nan_start, 0.85, 1e-6,
                          1000, countdown, &calls, x, &count) ==
          EDSGER_ERROR_CONVERGENCE);
    CHECK(calls == 999);
    memcpy(bad_weights, ones, sizeof(ones));
    memcpy(&bad_weights[1], &nan_bits, sizeof(double));
    csc.weights = bad_weights;
    calls = 1000;
    CHECK(edsger_katz(&csc, 0.1, beta, 1e-6, 1000, countdown, &calls, x,
                      &count) == EDSGER_ERROR_CONVERGENCE);
    CHECK(calls > 990);
    csc.weights = ones;
    calls = 2;
    CHECK(edsger_pagerank(&csc, inverse, third, third, third, 0.85, 1e-12, 1000,
                          countdown, &calls, x, &count) == EDSGER_ERROR_STOPPED);
    calls = 2;
    CHECK(edsger_katz(&csc, 0.1, beta, 1e-12, 1000, countdown, &calls, x,
                      &count) == EDSGER_ERROR_STOPPED);
    calls = 2;
    CHECK(edsger_hits(&csr, &csc, third, 1e-12, 1000, countdown, &calls, x, y,
                      &count) == EDSGER_ERROR_STOPPED);

    CHECK(edsger_pagerank(NULL, inverse, third, third, third, 0.85, 1e-6, 10,
                          NULL, NULL, x, &count) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_pagerank(&csc, inverse, third, third, third, 1.5, 1e-6, 10,
                          NULL, NULL, x, &count) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_katz(&csc, 0.1, beta, 0.0, 10, NULL, NULL, x, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_katz(&csc, 0.1, beta, 1e-6, 0, NULL, NULL, x, &count) ==
          EDSGER_ERROR_ARGUMENT);
    csr.edge_count = 3;
    CHECK(edsger_hits(&csr, &csc, third, 1e-6, 10, NULL, NULL, x, y, &count) ==
          EDSGER_ERROR_ARGUMENT);
}

static void test_kruskal(void) {
    /* the edges by weight: 2-1, 0-1, 1-0, 3-3, 0-2, 2-3, and 4 alone */
    const uint32_t tails[] = {2, 0, 1, 3, 0, 2};
    const uint32_t heads[] = {1, 1, 0, 3, 2, 3};
    const int64_t reverse[] = {5, 4, 3, 2, 1, 0};
    int64_t selected[4];
    uint32_t count = 7;

    CHECK(edsger_kruskal(5, 6, tails, heads, NULL, selected, &count) ==
          EDSGER_OK);
    CHECK(count == 3);
    CHECK(selected[0] == 0 && selected[1] == 1 && selected[2] == 5);
    CHECK(edsger_kruskal(5, 6, tails, heads, reverse, selected, &count) ==
          EDSGER_OK);
    CHECK(count == 3);
    CHECK(selected[0] == 5 && selected[1] == 4 && selected[2] == 2);
    /* the forest is complete before the last edge */
    CHECK(edsger_kruskal(3, 3, tails, heads, NULL, selected, &count) ==
          EDSGER_OK);
    CHECK(count == 2);
    CHECK(edsger_kruskal(2, 0, NULL, NULL, NULL, selected, &count) == EDSGER_OK);
    CHECK(count == 0);
    CHECK(edsger_kruskal(1, 0, NULL, NULL, NULL, NULL, &count) == EDSGER_OK);

    CHECK(edsger_kruskal(0, 0, NULL, NULL, NULL, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_kruskal(5, 6, NULL, heads, NULL, selected, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_kruskal(5, 6, tails, heads, NULL, NULL, &count) ==
          EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_kruskal(5, 6, tails, heads, NULL, selected, NULL) ==
          EDSGER_ERROR_ARGUMENT);
}

/* Shortest path length between each pair of vertices, with the two algorithms and
   the same work arrays, against Dijkstra's algorithm */
static void test_pair(void) {
    /* vertex v of a 5x5 grid is at (v % 5, v / 5), one-way streets, and 25
       alone. The weights are at least the distance, which is 1 */
    enum { SIDE = 5, N = SIDE * SIDE + 1, M = 4 * N };
    uint32_t indptr[N + 1], indices[M], r_indptr[N + 2], r_indices[M];
    double weights[M], r_weights[M], x[N], y[N], exact[N], values[N];
    double dist_f[N], dist_b[N], h_cache[N], length;
    uint32_t touched_f[N], touched_b[N], pred[N], succ[N], meet, v, u, k = 0;
    edsger_graph csr = {N, 0, NULL, NULL, NULL};
    edsger_graph csc = {N, 0, NULL, NULL, NULL};
    edsger_bidirectional_arrays arrays;
    edsger_heuristic h = {EDSGER_HEURISTIC_ZERO, NULL, NULL, NULL, 1.0};
    unsigned state = 7;
    int kind, steps;

    for (v = 0; v < N; v++) {
        const int column = (int)(v % SIDE), row = (int)(v / SIDE);
        const int step[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        int i;
        indptr[v] = k;
        x[v] = 0.01 * column;
        y[v] = 0.01 * row;
        for (i = 0; i < 4 && v < N - 1; i++) {
            int c = column + step[i][0], r = row + step[i][1];
            state = state * 1103515245u + 12345u;
            if (c >= 0 && c < SIDE && r >= 0 && r < SIDE &&
                (state >> 16) % 5 != 0) {
                indices[k] = (uint32_t)(r * SIDE + c);
                weights[k++] = 0.01 * (1 + (state >> 20) % 8);
            }
        }
    }
    indptr[N] = k;
    memset(r_indptr, 0, sizeof(r_indptr));
    for (u = 0; u < k; u++) {
        r_indptr[indices[u] + 2]++;
    }
    for (v = 2; v < N + 2; v++) {
        r_indptr[v] += r_indptr[v - 1];
    }
    for (v = 0; v < N; v++) {
        for (u = indptr[v]; u < indptr[v + 1]; u++) {
            uint32_t position = r_indptr[indices[u] + 1]++;
            r_indices[position] = v;
            r_weights[position] = weights[u];
        }
    }
    csr.edge_count = csc.edge_count = k;
    csr.indptr = indptr;
    csr.indices = indices;
    csr.weights = weights;
    csc.indptr = r_indptr;
    csc.indices = r_indices;
    csc.weights = r_weights;
    arrays.dist_forward = dist_f;
    arrays.dist_backward = dist_b;
    arrays.touched_forward = touched_f;
    arrays.touched_backward = touched_b;
    arrays.pred = pred;
    arrays.succ = succ;
    h.x = x;
    h.y = y;
    for (v = 0; v < N; v++) {
        dist_f[v] = dist_b[v] = DBL_MAX;
    }

    for (v = 0; v < N; v++) {
        for (u = 0; u < N; u++) {
            CHECK(edsger_dijkstra(&csr, v, NULL, 0, 4, exact, NULL) == EDSGER_OK);
            CHECK(edsger_bidirectional_dijkstra(&csr, &csc, v, u, 1, &arrays,
                                                &length, &meet) == EDSGER_OK);
            CHECK(close_to(&length, &exact[u], 1) || length == exact[u]);
            CHECK((meet == UINT32_MAX) == (exact[u] == DBL_MAX));
            if (meet != UINT32_MAX) {
                uint32_t w = meet;
                for (steps = 0; w != v && steps < N; steps++) {
                    w = pred[w];
                }
                CHECK(w == v);
                w = meet;
                for (steps = 0; w != u && steps < N; steps++) {
                    w = succ[w];
                }
                CHECK(w == u);
            }
            /* exact path lengths to the target, if they are finite */
            CHECK(edsger_dijkstra(&csc, u, NULL, 0, 4, values, NULL) ==
                  EDSGER_OK);
            for (steps = 0; steps < N; steps++) {
                values[steps] = values[steps] == DBL_MAX ? 0.0 : values[steps];
            }
            h.values = values;
            for (kind = EDSGER_HEURISTIC_ARRAY;
                 kind <= EDSGER_HEURISTIC_HAVERSINE; kind++) {
                h.kind = kind;
                /* radians to meters: the same scale as the weights */
                h.factor = kind == EDSGER_HEURISTIC_HAVERSINE
                               ? 1.0 / EDSGER_EARTH_RADIUS
                               : 1.0;
                CHECK(edsger_astar(&csr, &h, v, u, 1, dist_f, touched_f,
                                   h_cache, pred, &length) == EDSGER_OK);
                CHECK(close_to(&length, &exact[u], 1) || length == exact[u]);
                if (length != DBL_MAX) {
                    uint32_t w = u;
                    for (steps = 0; w != v && steps < N; steps++) {
                        w = pred[w];
                    }
                    CHECK(w == v);
                }
            }
        }
    }

    /* negative weight, met from both sides: the arrays are clean after that */
    weights[indptr[0]] = -1.0;
    h.kind = EDSGER_HEURISTIC_ZERO;
    CHECK(edsger_astar(&csr, &h, 0, N - 1, 1, dist_f, touched_f, h_cache, NULL,
                       &length) == EDSGER_ERROR_NEGATIVE_WEIGHT);
    CHECK(edsger_bidirectional_dijkstra(&csr, &csc, 0, N - 2, 1, &arrays,
                                        &length, &meet) ==
          EDSGER_ERROR_NEGATIVE_WEIGHT);
    CHECK(length == DBL_MAX && meet == UINT32_MAX);
    for (v = 0; v < N; v++) {
        CHECK(dist_f[v] == DBL_MAX && dist_b[v] == DBL_MAX);
    }

    CHECK(edsger_astar(&csr, &h, 0, N, 1, dist_f, touched_f, h_cache, NULL,
                       &length) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_astar(&csr, &h, 0, 1, 1, dist_f, touched_f, NULL, NULL,
                       &length) == EDSGER_ERROR_ARGUMENT);
    h.kind = 4;
    CHECK(edsger_astar(&csr, &h, 0, 1, 1, dist_f, touched_f, h_cache, NULL,
                       &length) == EDSGER_ERROR_ARGUMENT);
    h.kind = EDSGER_HEURISTIC_EUCLIDEAN;
    h.x = NULL;
    CHECK(edsger_astar(&csr, &h, 0, 1, 1, dist_f, touched_f, h_cache, NULL,
                       &length) == EDSGER_ERROR_ARGUMENT);
    CHECK(edsger_bidirectional_dijkstra(&csr, NULL, 0, 1, 1, &arrays, &length,
                                        &meet) == EDSGER_ERROR_ARGUMENT);
    arrays.dist_backward = NULL;
    CHECK(edsger_bidirectional_dijkstra(&csr, &csc, 0, 1, 1, &arrays, &length,
                                        &meet) == EDSGER_ERROR_ARGUMENT);
}

int main(void) {
    const dijkstra_fn variants[] = {edsger_dijkstra, edsger_dijkstra_deckey};
    int i;

    for (i = 0; i < 2; i++) {
        test_small_graph(variants[i]);
        test_targets(variants[i]);
        test_no_edge(variants[i]);
        test_random_graph(variants[i], 50, 3);
        test_random_graph(variants[i], 1000, 10);
        test_random_graph(variants[i], 400000, 4);
        test_errors(variants[i]);
    }
    test_bfs();
    test_bellman_ford();
    test_components(edsger_weak_components, 0);
    test_components(edsger_strong_components, 1);
    test_centrality();
    test_kruskal();
    test_pair();
    test_check_graph();
    test_status_message();
    if (failures == 0) {
        printf("all the tests of the C core pass\n");
    }
    return failures != 0;
}
