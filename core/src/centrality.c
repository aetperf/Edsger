/* PageRank, HITS and Katz centrality by power iteration: see edsger.h. */

#include <stdlib.h>
#include <string.h>

#include "edsger.h"

/* above this change between two iterations, they are diverging */
#define DIVERGENCE 1.0e300

static int valid_graph(const edsger_graph* g) {
    return g != NULL && g->vertex_count > 0 && g->indptr != NULL &&
           (g->edge_count == 0 || g->indices != NULL);
}

/* Size in bytes of a vector over the vertices, 0 if it overflows */
static size_t vector_size(const edsger_graph* g) {
    const size_t n = g->vertex_count;
    return n > SIZE_MAX / sizeof(double) ? 0 : n * sizeof(double);
}

/* Whether x is neither infinite nor NaN. The bits are tested, not the value:
   with -ffinite-math-only, the compiler may remove a test like isfinite. */
static int is_finite(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & UINT64_C(0x7ff0000000000000)) !=
           UINT64_C(0x7ff0000000000000);
}

/* What to do after an iteration which changed the vector by `change` */
typedef enum { CONVERGED, CONTINUE, DIVERGED } step;

static step next_step(double change, double tol) {
    /* first: a comparison with NaN is not reliable with -ffinite-math-only */
    if (!is_finite(change)) {
        return DIVERGED;
    }
    if (change < tol) {
        return CONVERGED;
    }
    return change > DIVERGENCE ? DIVERGED : CONTINUE;
}

static double absolute(double x) {
    return x >= 0.0 ? x : -x;
}

/* Sum of the values of the neighbors of a vertex, times the edge weights */
static inline double pull(const edsger_graph* g, size_t vertex,
                          const double* values) {
    const uint32_t* indices = g->indices;
    const double* weights = g->weights;
    size_t k, end = g->indptr[vertex + 1];
    double sum = 0.0;

    if (weights != NULL) {
        for (k = g->indptr[vertex]; k < end; k++) {
            sum += values[indices[k]] * weights[k];
        }
    } else {
        for (k = g->indptr[vertex]; k < end; k++) {
            sum += values[indices[k]];
        }
    }
    return sum;
}

/* One iteration of PageRank, from x to x_new: returns the L1 change. share is
   a work array. */
static double pagerank_step(const edsger_graph* g, const double* inv_out_weight,
                            const double* teleport, const double* dangling,
                            double damping, const double* x, double* share,
                            double* x_new) {
    const size_t n = g->vertex_count;
    double dangling_sum = 0.0, change = 0.0;
    size_t i;

    /* contribution of each vertex to its successors */
    for (i = 0; i < n; i++) {
        share[i] = x[i] * inv_out_weight[i];
        if (inv_out_weight[i] == 0.0) {
            dangling_sum += x[i];
        }
    }
    for (i = 0; i < n; i++) {
        double value = damping * (pull(g, i, share) + dangling_sum * dangling[i]) +
                       (1.0 - damping) * teleport[i];
        change += absolute(value - x[i]);
        x_new[i] = value;
    }
    return change;
}

int edsger_pagerank(const edsger_graph* csc, const double* inv_out_weight,
                    const double* teleport, const double* dangling,
                    const double* start, double damping, double tol,
                    uint32_t max_iterations, edsger_stop_fn stop,
                    void* stop_data, double* rank, uint32_t* iterations) {
    int status = EDSGER_ERROR_CONVERGENCE;
    double *x = rank, *x_new, *other, *share;
    size_t size;
    uint32_t i;

    if (!valid_graph(csc) || inv_out_weight == NULL || teleport == NULL ||
        dangling == NULL || start == NULL || rank == NULL ||
        iterations == NULL || !(damping >= 0.0 && damping <= 1.0) ||
        !(tol > 0.0) || max_iterations == 0) {
        return EDSGER_ERROR_ARGUMENT;
    }
    size = vector_size(csc);
    if (size == 0) {
        return EDSGER_ERROR_MEMORY;
    }
    other = (double*)malloc(size);
    share = (double*)malloc(size);
    if (other == NULL || share == NULL) {
        free(other);
        free(share);
        return EDSGER_ERROR_MEMORY;
    }
    memmove(x, start, size);
    x_new = other;

    for (i = 0; i < max_iterations; i++) {
        double* previous = x;
        step next;
        if (stop != NULL && stop(stop_data)) {
            status = EDSGER_ERROR_STOPPED;
            break;
        }
        next = next_step(pagerank_step(csc, inv_out_weight, teleport, dangling,
                                       damping, x, share, x_new),
                         tol);
        x = x_new;
        x_new = previous;
        if (next == CONVERGED) {
            *iterations = i + 1;
            status = EDSGER_OK;
        }
        if (next != CONTINUE) {
            break;
        }
    }
    if (x != rank) {
        memcpy(rank, x, size);
    }
    free(other);
    free(share);
    return status;
}

/* Divide x by its largest element, if it is positive */
static void scale_by_max(double* x, size_t n) {
    double largest = 0.0;
    size_t i;
    for (i = 0; i < n; i++) {
        if (x[i] > largest) {
            largest = x[i];
        }
    }
    if (largest > 0.0) {
        double factor = 1.0 / largest;
        for (i = 0; i < n; i++) {
            x[i] *= factor;
        }
    }
}

/* One iteration of HITS, from the hubs h to h_new: returns the L1 change */
static double hits_step(const edsger_graph* csr, const edsger_graph* csc,
                        const double* h, double* a, double* h_new) {
    const size_t n = csr->vertex_count;
    double change = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        a[i] = pull(csc, i, h);
    }
    for (i = 0; i < n; i++) {
        h_new[i] = pull(csr, i, a);
    }
    scale_by_max(h_new, n);
    scale_by_max(a, n);
    for (i = 0; i < n; i++) {
        change += absolute(h_new[i] - h[i]);
    }
    return change;
}

int edsger_hits(const edsger_graph* csr, const edsger_graph* csc,
                const double* start, double tol, uint32_t max_iterations,
                edsger_stop_fn stop, void* stop_data, double* hubs,
                double* authorities, uint32_t* iterations) {
    int status = EDSGER_ERROR_CONVERGENCE;
    double *h = hubs, *h_new, *other;
    size_t size;
    uint32_t i;

    if (!valid_graph(csr) || !valid_graph(csc) ||
        csr->vertex_count != csc->vertex_count ||
        csr->edge_count != csc->edge_count || start == NULL || hubs == NULL ||
        authorities == NULL || iterations == NULL || !(tol > 0.0) ||
        max_iterations == 0) {
        return EDSGER_ERROR_ARGUMENT;
    }
    size = vector_size(csr);
    if (size == 0) {
        return EDSGER_ERROR_MEMORY;
    }
    other = (double*)malloc(size);
    if (other == NULL) {
        return EDSGER_ERROR_MEMORY;
    }
    memmove(h, start, size);
    h_new = other;

    for (i = 0; i < max_iterations; i++) {
        double* previous = h;
        step next;
        if (stop != NULL && stop(stop_data)) {
            status = EDSGER_ERROR_STOPPED;
            break;
        }
        next = next_step(hits_step(csr, csc, h, authorities, h_new), tol);
        h = h_new;
        h_new = previous;
        if (next == CONVERGED) {
            *iterations = i + 1;
            status = EDSGER_OK;
        }
        if (next != CONTINUE) {
            break;
        }
    }
    if (h != hubs) {
        memcpy(hubs, h, size);
    }
    free(other);
    return status;
}

/* One iteration of Katz, from x to x_new: returns the L1 change */
static double katz_step(const edsger_graph* g, double alpha, const double* beta,
                        const double* x, double* x_new) {
    const size_t n = g->vertex_count;
    double change = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        double value = alpha * pull(g, i, x) + beta[i];
        change += absolute(value - x[i]);
        x_new[i] = value;
    }
    return change;
}

int edsger_katz(const edsger_graph* csc, double alpha, const double* beta,
                double tol, uint32_t max_iterations, edsger_stop_fn stop,
                void* stop_data, double* centrality, uint32_t* iterations) {
    int status = EDSGER_ERROR_CONVERGENCE;
    double *x = centrality, *x_new, *other;
    size_t size;
    uint32_t i;

    if (!valid_graph(csc) || beta == NULL || centrality == NULL ||
        iterations == NULL || !(tol > 0.0) || max_iterations == 0) {
        return EDSGER_ERROR_ARGUMENT;
    }
    size = vector_size(csc);
    if (size == 0) {
        return EDSGER_ERROR_MEMORY;
    }
    other = (double*)malloc(size);
    if (other == NULL) {
        return EDSGER_ERROR_MEMORY;
    }
    memset(x, 0, size);
    x_new = other;

    for (i = 0; i < max_iterations; i++) {
        double* previous = x;
        step next;
        if (stop != NULL && stop(stop_data)) {
            status = EDSGER_ERROR_STOPPED;
            break;
        }
        next = next_step(katz_step(csc, alpha, beta, x, x_new), tol);
        x = x_new;
        x_new = previous;
        if (next == CONVERGED) {
            *iterations = i + 1;
            status = EDSGER_OK;
        }
        if (next != CONTINUE) {
            break;
        }
    }
    if (x != centrality) {
        memcpy(centrality, x, size);
    }
    free(other);
    return status;
}
