CC ?= gcc
PYTHON ?= python3
CFLAGS ?= -O3 -DNDEBUG -std=c11 -fPIC -march=native -fopenmp -Wall -Wextra -Wpedantic
LDFLAGS ?= -shared

.PHONY: all clean test package-test test-properties test-openmp asan-python asan-python-openmp wheel asan benchmark-engine

all: libmonotonic_order.so

libmonotonic_order.so: monotonic_order.c monotonic_order.h
	$(CC) $(CFLAGS) $(LDFLAGS) monotonic_order.c -lm -o $@

test: package-test

package-test:
	$(PYTHON) setup.py build_ext --inplace --force
	PYTHONPATH=src $(PYTHON) -m unittest -v test_monotonic_order.py tests/test_package.py

# Property/fuzz suite (needs the "test" extra: pip install ".[test]") is
# kept out of the default `make test` so the base workflow stays
# dependency-light; run explicitly, or via `pip install ".[test]" && pytest`.
test-properties:
	$(PYTHON) setup.py build_ext --inplace --force
	PYTHONPATH=src $(PYTHON) -m unittest -v tests.test_properties

# `test`/`test-properties` intentionally build the portable default (no
# OpenMP), matching what `pip install .` actually ships -- OpenMP is opt-in
# (MONOTONIC_ORDER_OPENMP=1) because not every macOS/Windows toolchain has
# it out of the box (README "Install"). That means the OpenMP-parallel radix
# passes are NOT exercised by the default `make test`/`asan-python`; use
# `test-openmp`/`asan-python-openmp` below for that, on a toolchain that has
# it (gcc on Linux always does; macOS needs `brew install libomp`).
test-openmp:
	MONOTONIC_ORDER_OPENMP=1 $(PYTHON) setup.py build_ext --inplace --force
	PYTHONPATH=src $(PYTHON) -m unittest -v test_monotonic_order.py tests/test_package.py tests.test_properties
	$(PYTHON) setup.py build_ext --inplace --force

wheel:
	$(PYTHON) -m pip wheel . --no-build-isolation --no-deps --wheel-dir dist

asan:
	$(CC) -O1 -g -std=c11 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
		monotonic_order.c test_core.c -lm -o /tmp/monotonic_order_asan
	ASAN_OPTIONS=detect_leaks=0 /tmp/monotonic_order_asan

# Rebuilds the actual Python-facing native extension with ASAN/UBSAN and
# runs the real test suite under it (LD_PRELOAD), catching memory bugs on
# the code path Python calls into -- complementary to `make asan`, which
# only exercises the standalone C API via test_core.c.
asan-python:
	CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
	LDFLAGS="-fsanitize=address,undefined" \
	$(PYTHON) setup.py build_ext --inplace --force
	LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 \
	PYTHONPATH=src $(PYTHON) -m unittest -v test_monotonic_order.py tests/test_package.py
	$(PYTHON) setup.py build_ext --inplace --force

# Same as asan-python, but with OpenMP compiled in so the parallel radix
# passes (not just their serial fallback) run under ASAN/UBSAN through the
# real Python-facing extension. Needs an OpenMP-capable toolchain.
asan-python-openmp:
	MONOTONIC_ORDER_OPENMP=1 \
	CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
	LDFLAGS="-fsanitize=address,undefined" \
	$(PYTHON) setup.py build_ext --inplace --force
	LD_PRELOAD=$$($(CC) -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 \
	PYTHONPATH=src $(PYTHON) -m unittest -v test_monotonic_order.py tests/test_package.py
	$(PYTHON) setup.py build_ext --inplace --force

# Reproducible parallel performance: OMP_NUM_THREADS/OMP_PROC_BIND/OMP_PLACES
# only matter if the extension was actually compiled with OpenMP, so this
# passes MONOTONIC_ORDER_OPENMP=1 explicitly rather than relying on whatever
# was left over from a previous build.
benchmark-engine: all
	MONOTONIC_ORDER_OPENMP=1 $(PYTHON) setup.py build_ext --inplace --force
	OMP_NUM_THREADS=3 OMP_PROC_BIND=close OMP_PLACES=cores PYTHONPATH=src $(PYTHON) benchmark_engine.py

clean:
	$(PYTHON) setup.py clean --all
	rm -f libmonotonic_order.so
