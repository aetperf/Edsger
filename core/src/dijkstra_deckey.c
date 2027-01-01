/* Dijkstra's algorithm, with the decrease-key operation: see edsger.h. */

/* posix_memalign and madvise, with -std=c99 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#define DIJKSTRA_NAME edsger_dijkstra_deckey
#define LAZY 0

#include "dijkstra_kernel.h"
