# Tests of the C core: `make test`, or `make test CC=clang`.
#
# The Python package does not use this file, see setup.py. The tests are run
# with the sanitizers, then with the optimizations of the Python package.

SOURCES = src/graph.c src/dijkstra.c src/dijkstra_deckey.c src/bfs.c \
	src/bellman_ford.c src/components.c \
	src/centrality.c src/kruskal.c src/bidirectional_dijkstra.c src/astar.c
# these files need -fno-finite-math-only, see include/edsger.h
NO_FINITE_MATH = src/centrality.c src/astar.c
HEADERS = $(wildcard include/*.h src/*.h)
WARNINGS = -std=c99 -Wall -Wextra -pedantic -Werror
CPPFLAGS = -Iinclude -Isrc -DUSE_LARGE_PAGES
BUILD = build/$(CC)

.PHONY: test clean

test: $(BUILD)/test_sanitized $(BUILD)/test_optimized
	ASAN_OPTIONS=allocator_may_return_null=1 $(BUILD)/test_sanitized
	$(BUILD)/test_optimized

$(BUILD)/test_sanitized: tests/test_core.c $(SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CC) $(WARNINGS) $(CPPFLAGS) -O1 -g -fno-omit-frame-pointer \
		-fsanitize=address,undefined -fno-sanitize-recover=all \
		tests/test_core.c $(SOURCES) -o $@ -lm

# the tests themselves need infinite values: only the core is optimized so
$(BUILD)/test_optimized: tests/test_core.c $(SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	cd $(BUILD) && $(CC) $(WARNINGS) -I$(CURDIR)/include -I$(CURDIR)/src \
		-DUSE_LARGE_PAGES -Ofast -c \
		$(addprefix $(CURDIR)/,$(filter-out $(NO_FINITE_MATH),$(SOURCES)))
	cd $(BUILD) && $(CC) $(WARNINGS) -I$(CURDIR)/include -I$(CURDIR)/src \
		-DUSE_LARGE_PAGES -Ofast -fno-finite-math-only -c \
		$(addprefix $(CURDIR)/,$(NO_FINITE_MATH))
	$(CC) $(WARNINGS) $(CPPFLAGS) -O2 tests/test_core.c \
		$(patsubst src/%.c,$(BUILD)/%.o,$(SOURCES)) -o $@ -lm

clean:
	rm -rf build
