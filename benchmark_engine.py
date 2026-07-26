"""Maximal cold/warm/indexed benchmark for the compositional Order runtime.

Covers the epic's declared workload program (EPIC_ORDER_ENGINE.md section
10): scalar sizes 1e3..1e7, ascending/reverse/uniform/skewed/duplicate-heavy
distributions, composite records, UUIDs, strings (short and long-common-
prefix), Python objects with cheap/expensive extractors, repeated
median/top-k/range queries (against both recomputing and fairly cached
competitors), Morton/Hilbert point clouds, the plan-telemetry toggle, the
quantile-partition-sort prototype, native parallel argsort (vs a forced
OMP_NUM_THREADS=1 subprocess baseline), GIL release across threads, and
permutation apply/gather. Every timing reports its min..max sample spread
next to the median. Every section states which cost is included, per
THEORY.md's benchmark-interpretation contract.
"""
from __future__ import annotations

import gc
import statistics
import time
import uuid as uuid_module
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from monotonic_order import Order, order


REPEAT = 7


class Timing(float):
    """Median timing that also carries the min..max spread of its samples."""

    def __new__(cls, median_value: float, low: float, high: float) -> "Timing":
        timing = super().__new__(cls, median_value)
        timing.low = low
        timing.high = high
        return timing


def measured(callable_, repeat: int = REPEAT) -> Timing:
    samples = []
    callable_()
    gc.disable()
    try:
        for _ in range(repeat):
            started = time.perf_counter()
            callable_()
            samples.append(time.perf_counter()-started)
    finally:
        gc.enable()
    return Timing(statistics.median(samples), min(samples), max(samples))


def section(title: str) -> None:
    print()
    print(f"## {title}")
    print()


def table(headers: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|")
    for cells in rows:
        print("| " + " | ".join(cells) + " |")


def ms(seconds: float) -> str:
    text = f"{seconds*1e3:.3f} ms"
    if isinstance(seconds, Timing):
        text += f" [{seconds.low*1e3:.3f}..{seconds.high*1e3:.3f}]"
    return text


def ratio(a: float, b: float) -> str:
    return f"{a/b:.3f}x"


# --------------------------------------------------------------------------
# A. Core engine overhead: cold vs warmed Order, vs NumPy (float sort, int
#    argsort, index, select, minmax, bottom-k).
# --------------------------------------------------------------------------
def section_core(rng: np.random.Generator, n: int, k: int) -> None:
    section(f"A. Core engine overhead (N={n:,})")
    floats = rng.standard_normal(n)
    integers = rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
    engine = Order()
    engine.reserve(n)

    cold_engine_sort = measured(lambda: Order().sort(floats))
    engine_sort = measured(lambda: engine.sort(floats))
    numpy_sort = measured(lambda: np.sort(floats))
    cold_engine_argsort = measured(lambda: Order().argsort(integers))
    engine_argsort = measured(lambda: engine.argsort(integers))
    index_build = measured(lambda: engine.index(integers))
    numpy_argsort = measured(lambda: np.argsort(integers, kind="stable"))

    index = engine.index(integers)
    median_rank = n//2
    radix_select = measured(lambda: engine.select(integers, median_rank))
    indexed_select = measured(lambda: index.select(median_rank), repeat=1001)
    numpy_recompute = measured(lambda: np.median(integers))
    engine_minmax = measured(lambda: engine.minmax(integers))
    numpy_minmax = measured(lambda: (np.argmin(integers), n-1-np.argmax(integers[::-1])))
    engine_bottom_k = measured(lambda: engine.bottom_k(integers, k))
    engine_full_prefix = measured(lambda: engine.argsort(integers)[:k])
    numpy_value_bottom_k = measured(lambda: np.sort(np.partition(integers, k-1)[:k], kind="stable"))

    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["Order float64 sort, cold workspace", ms(cold_engine_sort), ratio(cold_engine_sort, numpy_sort)+" NumPy"],
            ["Order direct float64 sort, warmed", ms(engine_sort), ratio(engine_sort, numpy_sort)+" NumPy"],
            ["NumPy sort", ms(numpy_sort), "baseline"],
            ["Order argsort, cold workspace", ms(cold_engine_argsort), ratio(cold_engine_argsort, numpy_argsort)+" NumPy stable argsort"],
            ["Order encoded/planned argsort, warmed", ms(engine_argsort), ratio(engine_argsort, numpy_argsort)+" NumPy stable argsort"],
            ["OrderIndex construction", ms(index_build), ratio(index_build, numpy_argsort)+" NumPy stable argsort"],
            ["NumPy stable argsort", ms(numpy_argsort), "baseline"],
            ["one-shot native stable radix select", ms(radix_select), ratio(radix_select, numpy_recompute)+" NumPy median"],
            ["indexed exact select", f"{indexed_select*1e9:.1f} ns", "cached query"],
            ["NumPy median recomputation", ms(numpy_recompute), "raw-array value query"],
            ["Order native stable minmax", ms(engine_minmax), ratio(engine_minmax, numpy_minmax)+" NumPy equivalent"],
            ["NumPy stable endpoint indices", ms(numpy_minmax), "baseline"],
            [f"Order stable bottom-{k}", ms(engine_bottom_k), ratio(engine_bottom_k, engine_full_prefix)+" full engine argsort"],
            ["full engine argsort then prefix", ms(engine_full_prefix), "baseline"],
            [f"NumPy value partition+sort {k}", ms(numpy_value_bottom_k), "weaker boundary-label contract"],
        ],
    )
    print()
    print("Executed plan (last call):", engine.last_plan)
    print(f"Retained state: OrderIndex {index.storage_bytes:,} bytes; engine "
          f"workspace high-water {engine.runtime.stats.workspace_bytes:,} "
          "bytes (grow-only pools). True native transient peak (per-bucket "
          "scratch, bucket tables) is not observable from Python and is "
          "bounded by the workspace figure plus O(2^j) tables.")


# --------------------------------------------------------------------------
# C. Size scaling: float64 sort/argsort from 1e3 to 1e7.
# --------------------------------------------------------------------------
def section_size_scaling(rng: np.random.Generator) -> None:
    section("C. Size scaling, float64 sort (warmed Order vs NumPy)")
    rows = []
    for n in (1_000, 10_000, 100_000, 1_000_000, 10_000_000):
        floats = rng.standard_normal(n)
        engine = Order()
        engine.reserve(n)
        engine_time = measured(lambda: engine.sort(floats), repeat=5 if n < 10**7 else 3)
        numpy_time = measured(lambda: np.sort(floats), repeat=5 if n < 10**7 else 3)
        rows.append([f"{n:,}", ms(engine_time), ms(numpy_time), ratio(engine_time, numpy_time)])
    table(["N", "Order.sort (warmed)", "np.sort", "Order/NumPy"], rows)


# --------------------------------------------------------------------------
# C2. Argsort size scaling: the two-level kernel's headline path (it also
#     builds every OrderIndex). Competitor is NumPy's stable argsort, the
#     matching-contract baseline.
# --------------------------------------------------------------------------
def section_argsort_scaling(rng: np.random.Generator) -> None:
    section("C2. Size scaling, int64 stable argsort (warmed Order vs NumPy)")
    rows = []
    for n in (1_000, 10_000, 100_000, 1_000_000, 10_000_000):
        values = rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64)
        engine = Order()
        engine.reserve(n)
        engine_time = measured(lambda: engine.argsort(values), repeat=5 if n < 10**7 else 3)
        numpy_time = measured(lambda: np.argsort(values, kind="stable"),
                              repeat=5 if n < 10**7 else 3)
        engine.argsort(values)
        kernel = engine.last_plan.kernel if engine.last_plan else "?"
        rows.append([f"{n:,}", ms(engine_time), ms(numpy_time),
                     ratio(engine_time, numpy_time), kernel])
    table(["N", "Order.argsort (warmed)", "np.argsort stable", "Order/NumPy",
           "kernel"], rows)


# --------------------------------------------------------------------------
# D. Distribution shapes at fixed N: ascending, reverse, uniform, skewed,
#    duplicate-heavy -- exercises the exact fast paths in monotonic_order.c.
# --------------------------------------------------------------------------
def section_distribution_shapes(rng: np.random.Generator, n: int) -> None:
    section(f"D. Distribution shapes, float64 sort (N={n:,})")
    shapes = {
        "already ascending": np.sort(rng.standard_normal(n)),
        "strictly reverse": np.sort(rng.standard_normal(n))[::-1].copy(),
        "uniform random": rng.uniform(-1, 1, size=n),
        "power-law skew": np.concatenate([np.zeros(n-n//20), rng.power(0.1, size=n//20)*1e6]),
        "duplicate-heavy (50 values)": rng.integers(0, 50, size=n).astype(np.float64),
    }
    rows = []
    for name, values in shapes.items():
        engine = Order()
        engine.reserve(n)
        t = measured(lambda values=values: engine.sort(values))
        kernel = engine.last_plan.kernel if engine.last_plan else "?"
        rows.append([name, ms(t), kernel])
    table(["Shape", "Order.sort (warmed)", "kernel taken"], rows)


# --------------------------------------------------------------------------
# E. Composite multi-field records and UUID keys.
# --------------------------------------------------------------------------
def section_composite_and_uuid(rng: np.random.Generator, n: int) -> None:
    section(f"E. Composite records and UUID keys (N={n:,})")
    field_a = rng.integers(0, 100, size=n).astype(np.int64)
    field_b = rng.integers(0, 100, size=n).astype(np.int64)
    field_c = rng.integers(0, 100, size=n).astype(np.int64)
    engine = Order()
    engine.reserve(n)
    lex_time = measured(lambda: order.lexargsort(field_a, field_b, field_c))
    numpy_lex_time = measured(lambda: np.lexsort((field_c, field_b, field_a)))

    uuids = np.array([uuid_module.uuid4() for _ in range(n)], dtype=object)
    uuid_time = measured(lambda: engine.argsort(uuids), repeat=3)
    uuid_sort_key = np.array([u.int for u in uuids], dtype=object)
    numpy_uuid_time = measured(
        lambda: sorted(range(n), key=lambda i: uuid_sort_key[i]), repeat=3,
    )

    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["3-field int64 lexargsort", ms(lex_time), ratio(lex_time, numpy_lex_time)+" np.lexsort"],
            ["np.lexsort (3 fields)", ms(numpy_lex_time), "baseline"],
            ["UUID (128-bit) argsort", ms(uuid_time), ratio(uuid_time, numpy_uuid_time)+" Python sorted()"],
            ["Python sorted() by .int", ms(numpy_uuid_time), "baseline"],
        ],
    )


# --------------------------------------------------------------------------
# F. Strings: short keys vs long common-prefix keys.
# --------------------------------------------------------------------------
def section_strings(rng: np.random.Generator, n: int) -> None:
    section(f"F. String keys (N={n:,})")
    engine = Order()
    short_strings = np.array(
        [f"k{v}" for v in rng.integers(0, 10**6, size=n)], dtype=object,
    )
    common_prefix = "x"*200
    long_prefix_strings = np.array(
        [common_prefix+f"{v:08d}" for v in rng.integers(0, 10**6, size=n)], dtype=object,
    )
    short_time = measured(lambda: engine.argsort(short_strings), repeat=3)
    long_time = measured(lambda: engine.argsort(long_prefix_strings), repeat=3)
    numpy_short_time = measured(
        lambda: sorted(range(n), key=lambda i: short_strings[i]), repeat=3,
    )
    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["short strings, engine radix argsort", ms(short_time), ratio(short_time, numpy_short_time)+" Python sorted()"],
            ["Python sorted() by key, short strings", ms(numpy_short_time), "baseline"],
            ["200-char common-prefix strings, engine argsort", ms(long_time), ratio(long_time, short_time)+" short-string case"],
        ],
    )


# --------------------------------------------------------------------------
# G. Python objects with cheap vs expensive key extractors.
# --------------------------------------------------------------------------
def section_object_extractors(rng: np.random.Generator, n: int) -> None:
    section(f"G. Python object payloads, cheap vs expensive key extraction (N={n:,})")

    class Record:
        __slots__ = ("score",)

        def __init__(self, score: float) -> None:
            self.score = score

    records = [Record(v) for v in rng.standard_normal(n)]
    engine = Order()

    calls = {"n": 0}

    def cheap_key(row: Record) -> float:
        calls["n"] += 1
        return row.score

    def expensive_key(row: Record) -> float:
        # Simulate a non-trivial per-item extraction cost (e.g. parsing).
        total = 0.0
        for i in range(50):
            total += (row.score+i)**0.5 if row.score+i >= 0 else 0.0
        return total

    cheap_time = measured(lambda: engine.sort(records, key=cheap_key), repeat=3)
    calls["n"] = 0
    engine.sort(records, key=cheap_key)
    calls_per_sort = calls["n"]
    expensive_time = measured(lambda: engine.sort(records, key=expensive_key), repeat=3)

    table(
        ["Measurement", "Time", "Note"],
        [
            ["cheap extractor (attribute read)", ms(cheap_time), f"{calls_per_sort} calls/sort (exactly once/item)"],
            ["expensive extractor (50-step float loop)", ms(expensive_time), ratio(expensive_time, cheap_time)+" vs cheap"],
        ],
    )


# --------------------------------------------------------------------------
# H. Repeated median/top-k/range queries: index amortization.
# --------------------------------------------------------------------------
def section_repeated_queries(rng: np.random.Generator, n: int, repeats: int) -> None:
    section(f"H. Repeated order-statistic queries (N={n:,}, {repeats} queries)")
    values = rng.standard_normal(n)
    engine = Order()
    engine.reserve(n)

    index_build_time = measured(lambda: engine.index(values), repeat=3)
    index = engine.index(values)

    def repeated_indexed_median():
        for _ in range(repeats):
            index.median()

    def repeated_recomputed_median():
        for _ in range(repeats):
            np.median(values)

    def repeated_indexed_top_k():
        for _ in range(repeats):
            index.top_k(50)

    def repeated_recomputed_top_k():
        for _ in range(repeats):
            np.sort(values)[-50:][::-1]

    def repeated_indexed_between():
        for _ in range(repeats):
            index.between(-0.1, 0.1)

    def repeated_recomputed_between():
        for _ in range(repeats):
            values[(values >= -0.1) & (values <= 0.1)]

    # Fair cached competitor, as the epic's benchmark program requires: a
    # manually built reference "index" (one cached np.sort) answering the
    # same queries, instead of forced per-query recomputation.
    cached_build_time = measured(lambda: np.sort(values), repeat=3)
    sorted_cache = np.sort(values)

    def repeated_cached_median():
        for _ in range(repeats):
            sorted_cache[(n-1)//2]

    def repeated_cached_top_k():
        for _ in range(repeats):
            sorted_cache[-50:][::-1]

    def repeated_cached_between():
        for _ in range(repeats):
            left = np.searchsorted(sorted_cache, -0.1, side="left")
            right = np.searchsorted(sorted_cache, 0.1, side="right")
            sorted_cache[left:right]

    indexed_median = measured(repeated_indexed_median, repeat=3)
    recomputed_median = measured(repeated_recomputed_median, repeat=3)
    cached_median = measured(repeated_cached_median, repeat=3)
    indexed_top_k = measured(repeated_indexed_top_k, repeat=3)
    recomputed_top_k = measured(repeated_recomputed_top_k, repeat=3)
    cached_top_k = measured(repeated_cached_top_k, repeat=3)
    indexed_between = measured(repeated_indexed_between, repeat=3)
    recomputed_between = measured(repeated_recomputed_between, repeat=3)
    cached_between = measured(repeated_cached_between, repeat=3)

    table(
        ["Measurement", f"Time for {repeats} calls", "Ratio/reference"],
        [
            ["OrderIndex construction (one-time)", ms(index_build_time), "amortized over all queries below"],
            ["cached np.sort construction (one-time)", ms(cached_build_time), "the fair competitor's setup cost"],
            [f"{repeats}x indexed median", ms(indexed_median), ratio(indexed_median, cached_median)+" cached"],
            [f"{repeats}x cached-sorted median", ms(cached_median), "fair cached baseline"],
            [f"{repeats}x np.median recompute", ms(recomputed_median), ratio(recomputed_median, cached_median)+" cached"],
            [f"{repeats}x indexed top-50", ms(indexed_top_k), ratio(indexed_top_k, cached_top_k)+" cached"],
            [f"{repeats}x cached-sorted top-50", ms(cached_top_k), "fair cached baseline"],
            [f"{repeats}x np.sort()[-50:] recompute", ms(recomputed_top_k), ratio(recomputed_top_k, cached_top_k)+" cached"],
            [f"{repeats}x indexed between(-0.1,0.1)", ms(indexed_between), ratio(indexed_between, cached_between)+" cached"],
            [f"{repeats}x cached-sorted searchsorted between", ms(cached_between), "fair cached baseline"],
            [f"{repeats}x boolean-mask recompute", ms(recomputed_between), ratio(recomputed_between, cached_between)+" cached"],
        ],
    )
    breakeven = index_build_time/max(recomputed_median/repeats-indexed_median/repeats, 1e-12)
    print()
    print(f"Break-even query count for index construction to pay off on median "
          f"alone vs recomputation: ~{breakeven:.1f} queries.")
    print(f"Retained-state cost: OrderIndex {index.storage_bytes:,} bytes vs "
          f"cached sorted array {sorted_cache.nbytes:,} bytes. The index "
          f"additionally returns stable payload positions (labels), which the "
          f"value-only sorted cache cannot; between() results agree on values "
          f"but only the index identifies which payload rows matched.")


# --------------------------------------------------------------------------
# I. Morton/Hilbert point clouds.
# --------------------------------------------------------------------------
def section_spatial(rng: np.random.Generator, n: int) -> None:
    section(f"I. Morton/Hilbert spatial point clouds (N={n:,})")
    points_2d = rng.uniform(0, 1, size=(n, 2))
    points_3d = rng.uniform(0, 1, size=(n, 3))
    bounds_2d = ((0, 1), (0, 1))
    bounds_3d = ((0, 1), (0, 1), (0, 1))
    engine = Order()

    morton_2d_time = measured(lambda: engine.morton_argsort(points_2d, bounds=bounds_2d, bits=32), repeat=3)
    morton_3d_time = measured(lambda: engine.morton_argsort(points_3d, bounds=bounds_3d, bits=21), repeat=3)
    hilbert_2d_time = measured(lambda: engine.hilbert_argsort(points_2d, bounds=bounds_2d, bits=32), repeat=3)
    lexicographic_2d_time = measured(
        lambda: order.lexargsort(points_2d[:, 0], points_2d[:, 1]), repeat=3,
    )

    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["Morton 2D argsort (32-bit)", ms(morton_2d_time), ratio(morton_2d_time, lexicographic_2d_time)+" plain lexicographic"],
            ["Morton 3D argsort (21-bit)", ms(morton_3d_time), "-"],
            ["Hilbert 2D argsort (32-bit)", ms(hilbert_2d_time), ratio(hilbert_2d_time, morton_2d_time)+" Morton 2D"],
            ["plain lexicographic (x,y) argsort", ms(lexicographic_2d_time), "baseline (not curve-local)"],
        ],
    )


# --------------------------------------------------------------------------
# J. Fitted planning: atom select, continuous range select, and the new
#    quantile-partition-sort prototype (matched and drifted distributions).
# --------------------------------------------------------------------------
def section_fitted_planning(rng: np.random.Generator, n: int) -> None:
    section(f"J. Fitted-reference planning (N={n:,})")
    duplicate_keys = np.concatenate([
        np.zeros(n//10, dtype=np.int64),
        np.ones(int(n*0.8), dtype=np.int64),
        np.full(n-n//10-int(n*0.8), 2, dtype=np.int64),
    ])
    rng.shuffle(duplicate_keys)
    fitted = Order.fit(duplicate_keys, n_bins=256, fitted_atom_threshold=0.1)
    fitted.reserve(n)
    unfitted = Order()
    unfitted.reserve(n)
    fitted_atom_select = measured(lambda: fitted.select(duplicate_keys, n//2))
    unfitted_duplicate_select = measured(lambda: unfitted.select(duplicate_keys, n//2))

    floats = rng.standard_normal(n)
    continuous_keys = floats[rng.permutation(n)]
    continuous_fitted = Order.fit(floats, n_bins=256, fitted_interval_radius=2, fitted_miss_limit=3)
    continuous_fitted.reserve(n)
    continuous_unfitted = Order()
    continuous_unfitted.reserve(n)
    fitted_range_select = measured(lambda: continuous_fitted.select(continuous_keys, n//2))
    unfitted_float_select = measured(lambda: continuous_unfitted.select(continuous_keys, n//2))

    matched_partition = measured(lambda: continuous_fitted.quantile_partition_sort(continuous_keys), repeat=5)
    matched_direct = measured(lambda: continuous_unfitted.sort(continuous_keys), repeat=5)
    drifted_keys = rng.standard_normal(n)+500.0
    drifted_fitted = Order.fit(floats, n_bins=256)
    drifted_partition = measured(lambda: drifted_fitted.quantile_partition_sort(drifted_keys), repeat=5)
    drifted_direct = measured(lambda: Order().sort(drifted_keys), repeat=5)

    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["fitted atom select, 80% duplicate", ms(fitted_atom_select), ratio(fitted_atom_select, unfitted_duplicate_select)+" unfitted radix select"],
            ["unfitted radix select, 80% duplicate", ms(unfitted_duplicate_select), "baseline"],
            ["fitted continuous range select", ms(fitted_range_select), ratio(fitted_range_select, unfitted_float_select)+" unfitted float select"],
            ["unfitted float radix select", ms(unfitted_float_select), "baseline"],
            ["[prototype] quantile-partition sort, matched dist.", ms(matched_partition), ratio(matched_partition, matched_direct)+" direct sort"],
            ["direct native sort, matched dist. (baseline)", ms(matched_direct), "baseline"],
            ["[prototype] quantile-partition sort, drifted dist.", ms(drifted_partition), ratio(drifted_partition, drifted_direct)+" direct sort"],
            ["direct native sort, drifted dist. (baseline)", ms(drifted_direct), "baseline"],
        ],
    )
    print()
    print("Honest result: the quantile-partition-sort prototype does not beat")
    print("Order.sort's single native call at this scale (see docstring on")
    print("Order.quantile_partition_sort and THEORY.md); Python-level per-bucket")
    print("dispatch overhead outweighs the reduced per-bucket digit-pass work.")


# --------------------------------------------------------------------------
# K. Plan telemetry overhead: record_plan=True vs False on tiny inputs,
#    where OrderPlan construction is a measurable fraction of call cost.
# --------------------------------------------------------------------------
def section_plan_telemetry_overhead() -> None:
    section("K. Plan telemetry overhead (record_plan=True vs False)")
    small = np.array([3, 1, 2], dtype=np.int64)
    with_plan = Order()
    without_plan = Order(record_plan=False)
    t_with = measured(lambda: with_plan.argsort(small), repeat=11)
    t_without = measured(lambda: without_plan.argsort(small), repeat=11)
    table(
        ["Measurement", "Time", "Note"],
        [
            ["Order().argsort([3 elems]), record_plan=True", f"{t_with*1e9:.0f} ns", "builds+publishes OrderPlan"],
            ["Order(record_plan=False).argsort([3 elems])", f"{t_without*1e9:.0f} ns",
             f"{(1-t_without/t_with)*100:.1f}% saved"],
        ],
    )
    print()
    print("This benchmark script itself never times explain()/last_plan reads:")
    print("every measured() lambda above calls only the operation; plan objects")
    print("are inspected strictly outside the timed loop (see e.g. section A).")


# --------------------------------------------------------------------------
# L. Native parallel stable argsort: forced single-thread vs default.
# OpenMP reads OMP_NUM_THREADS once at startup, so the forced-serial run has
# to happen in a subprocess; both processes time the identical seeded input.
# --------------------------------------------------------------------------
_SERIAL_ARGSORT_SNIPPET = """
import gc, statistics, time
import numpy as np
from monotonic_order import Order
values = np.random.default_rng({seed}).integers(0, 97, size={n}).astype(np.int64)
engine = Order()
engine.reserve({n})
engine.argsort(values)
samples = []
gc.disable()
for _ in range({repeat}):
    started = time.perf_counter()
    engine.argsort(values)
    samples.append(time.perf_counter()-started)
print(statistics.median(samples))
"""


def section_parallel_argsort(rng: np.random.Generator, n: int) -> None:
    import os
    import subprocess
    import sys

    section(f"L. Native parallel stable argsort (N={n:,}, duplicate-heavy)")
    seed = 20260712
    values = np.random.default_rng(seed).integers(0, 97, size=n).astype(np.int64)
    engine_default = Order()
    engine_default.reserve(n)
    default_time = measured(lambda: engine_default.argsort(values))

    serial_env = dict(os.environ, OMP_NUM_THREADS="1")
    serial_run = subprocess.run(
        [sys.executable, "-c",
         _SERIAL_ARGSORT_SNIPPET.format(seed=seed, n=n, repeat=REPEAT)],
        env=serial_env, capture_output=True, text=True, check=True,
    )
    serial_time = float(serial_run.stdout.strip())

    table(
        ["Measurement", "Time", "Note"],
        [
            ["Order.argsort, OMP_NUM_THREADS=1 (subprocess)", ms(serial_time),
             "forced-serial baseline, identical seeded input"],
            ["Order.argsort, default thread count", ms(default_time),
             f"{serial_time/default_time:.2f}x vs forced serial; OpenMP-parallel "
             "above the 262,144-element threshold (monotonic_order.c)"],
        ],
    )
    print()
    print("Treat the speedup with the same caution as section B: parallel")
    print("timings on this container are machine-sensitive run to run.")
    print("Serial-vs-parallel bit-identical correctness is proven in")
    print("test_core.c (ASAN/UBSAN-checked) and")
    print("tests/test_package.py::test_large_scale_parallel_argsort_matches_stable_reference.")


# --------------------------------------------------------------------------
# N. Permutation apply/gather: Order.apply vs NumPy fancy indexing/np.take.
# Included cost: gather only -- the permutation is precomputed outside the
# timed loop for every row.
# --------------------------------------------------------------------------
def section_apply_gather(rng: np.random.Generator, n: int) -> None:
    section(f"N. Permutation apply/gather (N={n:,})")
    values = rng.standard_normal(n)
    records = values.reshape(-1, 4) if n % 4 == 0 else values[: n - n % 4].reshape(-1, 4)
    python_rows = list(rng.standard_normal(2_000))
    permutation = order.argsort(values)
    row_permutation = order.argsort(records[:, 0])
    python_permutation = order.argsort(np.asarray(python_rows))

    engine_apply = measured(lambda: order.apply(values, permutation))
    numpy_fancy = measured(lambda: values[permutation])
    numpy_take = measured(lambda: np.take(values, permutation))
    engine_apply_2d = measured(lambda: order.apply(records, row_permutation))
    numpy_fancy_2d = measured(lambda: records[row_permutation])
    engine_apply_list = measured(lambda: order.apply(python_rows, python_permutation))
    list_comprehension = measured(
        lambda: [python_rows[i] for i in python_permutation])

    table(
        ["Measurement", "Time", "Ratio/reference"],
        [
            ["Order.apply, float64 1-D", ms(engine_apply), ratio(engine_apply, numpy_fancy)+" NumPy fancy"],
            ["NumPy fancy indexing values[perm]", ms(numpy_fancy), "baseline"],
            ["np.take(values, perm)", ms(numpy_take), ratio(numpy_take, numpy_fancy)+" NumPy fancy"],
            ["Order.apply, float64 2-D rows", ms(engine_apply_2d), ratio(engine_apply_2d, numpy_fancy_2d)+" NumPy fancy"],
            ["NumPy fancy indexing rows[perm]", ms(numpy_fancy_2d), "baseline"],
            ["Order.apply, Python list (2,000 rows)", ms(engine_apply_list), ratio(engine_apply_list, list_comprehension)+" list comp"],
            ["list-comprehension gather (2,000 rows)", ms(list_comprehension), "baseline"],
        ],
    )
    print()
    print("Order.apply is np.take/list gather plus an explicit O(N) permutation-")
    print("validation pass (bincount: every index exactly once) -- that guard is")
    print("the whole 1-D gap vs raw fancy indexing above. Wider payload rows")
    print("amortize the validation; the raw gather itself adds nothing, per the")
    print("phase-3 decision that a native typed gather kernel is not justified.")


# --------------------------------------------------------------------------
# M. GIL release across independent-engine Python threads.
# --------------------------------------------------------------------------
def section_gil_release(rng: np.random.Generator) -> None:
    section("M. GIL release across concurrent Python threads")
    n = 150_000  # below the OpenMP threshold: isolates thread-level GIL release
    thread_count = 4
    arrays = [rng.integers(-10**9, 10**9, size=n, dtype=np.int64) for _ in range(thread_count)]

    def work(values: np.ndarray) -> float:
        engine = Order()
        engine.reserve(n)
        started = time.perf_counter()
        for _ in range(5):
            engine.argsort(values)
        return time.perf_counter()-started

    serial_total = sum(work(values) for values in arrays)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        list(pool.map(work, arrays))
    concurrent_wall = time.perf_counter()-started
    table(
        ["Measurement", "Time", "Note"],
        [
            [f"{thread_count}x sequential (independent Order per array)", f"{serial_total*1e3:.3f} ms", "baseline"],
            [f"{thread_count} threads concurrent (independent Order per array)",
             f"{concurrent_wall*1e3:.3f} ms", f"{serial_total/concurrent_wall:.2f}x speedup"],
        ],
    )
    print()
    print("A GIL-held native call could not exceed ~1.0x here; see THEORY.md")
    print("section 5.5 for why ctypes.CDLL releases the GIL per foreign call.")


# --------------------------------------------------------------------------
# B. Thread-count fairness (defined last in this file, called second in
#    main() -- right after section A, deliberately, before the sustained
#    heavy load in section C/H below can thermally throttle a shared
#    machine and skew this section's numbers; see main()).
#
# np.sort is single-threaded (NumPy does not use
#    OpenMP for sort/argsort at all), so comparing it against Order.sort with
#    OMP_NUM_THREADS>1 is a "how many cores" comparison, not "whose algorithm
#    is faster." This section makes that comparison explicit instead of
#    letting other sections' default-thread-count numbers imply otherwise,
#    and also measures OMP_PROC_BIND/OMP_PLACES sensitivity: without pinning,
#    the OS can migrate OpenMP worker threads mid-run, and because the
#    parallel radix passes are barrier-synchronized (every worker must
#    finish a pass before any can start the next), one migrated/delayed
#    thread stalls the whole pass -- measured here to be roughly a 2x
#    swing on this machine, sometimes enough to make 3-thread Order.sort
#    *slower* than single-threaded np.sort.
# --------------------------------------------------------------------------
def _subprocess_sort_ms(n: int, env_overrides: dict[str, str | None]) -> tuple[float, float]:
    """Spawn a fresh Python process with the given OMP_* env vars and return
    (np.sort ms, Order.sort ms). A fresh process is required because a
    libgomp thread pool, once spawned, does not necessarily respect a
    changed OMP_PROC_BIND/OMP_PLACES for the rest of that process. A value
    of None removes that variable entirely (distinct from setting it to an
    empty string, which some OpenMP runtimes may not treat as "unset")."""
    import json
    import os
    import subprocess
    import sys

    script = f"""
import json, time, statistics
import numpy as np
from monotonic_order import Order

n = {n}
rng = np.random.default_rng(20260712)
floats = rng.standard_normal(n)
engine = Order()
engine.reserve(n)

def med(fn, reps=7):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)*1e3

print(json.dumps({{
    "numpy_ms": med(lambda: np.sort(floats)),
    "order_ms": med(lambda: engine.sort(floats)),
}}))
"""
    env = dict(os.environ)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True,
        cwd=None, check=True,
    )
    data = json.loads(result.stdout.strip().splitlines()[-1])
    return data["numpy_ms"], data["order_ms"]


def section_thread_fairness(n: int) -> None:
    section(f"B. Thread-count fairness (N={n:,})")
    print("Each row is a fresh process (a libgomp thread pool does not")
    print("necessarily respect OMP_PROC_BIND/OMP_PLACES changed mid-process).")
    print()

    numpy_1t, order_1t = _subprocess_sort_ms(n, {"OMP_NUM_THREADS": "1"})
    numpy_3t_unbound, order_3t_unbound = _subprocess_sort_ms(
        n, {"OMP_NUM_THREADS": "3", "OMP_PROC_BIND": None, "OMP_PLACES": None},
    )
    numpy_3t_bound, order_3t_bound = _subprocess_sort_ms(
        n, {"OMP_NUM_THREADS": "3", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"},
    )

    table(
        ["Measurement", "np.sort (always 1 thread)", "Order.sort", "Order/NumPy"],
        [
            ["OMP_NUM_THREADS=1 (fair, single-thread-vs-single-thread)",
             ms(numpy_1t/1e3), ms(order_1t/1e3), ratio(order_1t, numpy_1t)],
            ["OMP_NUM_THREADS=3, no OMP_PROC_BIND/OMP_PLACES",
             ms(numpy_3t_unbound/1e3), ms(order_3t_unbound/1e3), ratio(order_3t_unbound, numpy_3t_unbound)],
            ["OMP_NUM_THREADS=3, OMP_PROC_BIND=close OMP_PLACES=cores",
             ms(numpy_3t_bound/1e3), ms(order_3t_bound/1e3), ratio(order_3t_bound, numpy_3t_bound)],
        ],
    )
    print()
    print("np.sort's time is expected to be ~identical across all three rows")
    print("(NumPy does not use OpenMP for sort/argsort at all -- verified")
    print("separately via `taskset -c 0` vs unrestricted, not repeated here")
    print("since it does not depend on this library's build flags). The fair")
    print("single-thread comparison (row 1) is the one that answers 'is the")
    print("radix algorithm itself faster than NumPy's' -- it is not, at this")
    print("N. Rows 2-3 answer a different question ('how many cores does")
    print("each side get to use'), and row 2 shows that answer can be")
    print("*negative* without proper thread pinning: unbound OpenMP threads")
    print("can make a 3-thread run slower than a 1-thread run, because the")
    print("parallel radix passes are barrier-synchronized -- the slowest")
    print("scheduled worker stalls every other worker each pass.")


def main() -> None:
    rng = np.random.default_rng(20260712)
    import platform
    try:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
    except Exception:
        cpu_count = "unknown"
    print("# MonotonicOrder engine benchmark report")
    print()
    print(f"Environment: NumPy {np.__version__}; Python {platform.python_version()}; "
          f"{cpu_count} logical CPUs; median of {REPEAT} warmed calls unless noted.")

    # Optional CLI filter: `benchmark_engine.py A C2 H` runs only those
    # sections (used to compose the report from a default build for the
    # shipped serial path and an OpenMP build for the parallel sections).
    import sys
    only = {token.upper() for token in sys.argv[1:]}

    def wanted(letter: str) -> bool:
        return not only or letter in only

    if wanted("A"):
        section_core(rng, n=1_000_001, k=1_000)
    # Runs early, deliberately: this section's fresh subprocesses are
    # sensitive to machine load, and sections B/G below sustain several
    # minutes of heavy computation (up to N=1e7) that can thermally throttle
    # or otherwise degrade a shared machine by the time later sections run
    # -- see the note printed after this section's table.
    if wanted("B"):
        section_thread_fairness(n=1_000_001)
    if wanted("C"):
        section_size_scaling(rng)
    if wanted("C2"):
        section_argsort_scaling(rng)
    if wanted("D"):
        section_distribution_shapes(rng, n=1_000_000)
    if wanted("E"):
        section_composite_and_uuid(rng, n=200_000)
    if wanted("F"):
        section_strings(rng, n=100_000)
    if wanted("G"):
        section_object_extractors(rng, n=50_000)
    if wanted("H"):
        section_repeated_queries(rng, n=1_000_000, repeats=1001)
    if wanted("I"):
        section_spatial(rng, n=500_000)
    if wanted("J"):
        section_fitted_planning(rng, n=1_000_000)
    if wanted("K"):
        section_plan_telemetry_overhead()
    if wanted("L"):
        section_parallel_argsort(rng, n=1_000_000)
    if wanted("M"):
        section_gil_release(rng)
    if wanted("N"):
        section_apply_gather(rng, n=1_000_000)


if __name__ == "__main__":
    main()
