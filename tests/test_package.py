import os
import pickle
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import uuid

import numpy as np

import ideal_order
import monotonic_order
from monotonic_order import (
    AutoOrderCodec,
    EncodedKeys,
    HilbertOrderCodec,
    MonotonicOrder,
    MortonOrderCodec,
    Order,
    OrderCodec,
    OrderIndex,
    OrderPlan,
    OrderRuntime,
    PlannerStats,
    ReferenceProfile,
    RuntimeStats,
    order,
)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20260711)

    def assert_same_float_order(self, actual, expected):
        self.assertTrue(np.array_equal(np.isnan(actual), np.isnan(expected)))
        mask = ~np.isnan(expected)
        self.assertTrue(np.array_equal(actual[mask], expected[mask]))

    def test_public_api_and_version(self):
        self.assertEqual(monotonic_order.__version__, "1.1.0")
        self.assertIs(monotonic_order.is_sorted, MonotonicOrder.is_sorted)
        self.assertEqual(ideal_order.__version__, monotonic_order.__version__)
        self.assertIs(ideal_order.IdealOrder, MonotonicOrder)
        self.assertIs(monotonic_order.IdealOrder, MonotonicOrder)
        self.assertIsInstance(order, Order)
        self.assertIsInstance(order.codec, AutoOrderCodec)

    def test_order_engine_warms_and_binds_reference_model(self):
        reference = np.array([4.0, 1.0, 3.0, 2.0])
        with Order.fit(reference, n_bins=8) as engine:
            self.assertTrue(engine.warmed)
            self.assertIs(engine.model.engine, engine)
            self.assertEqual(engine.model.median, 2.5)
            self.assertEqual(engine.quantile(0.5), 2.5)
            self.assertTrue(np.array_equal(
                engine.sort(np.array([3.0, 1.0, 2.0])),
                np.array([1.0, 2.0, 3.0]),
            ))

    def test_order_engine_sorts_arbitrary_payload_with_one_key_call(self):
        records = [{"name": "c", "score": 2}, {"name": "a", "score": 1},
                   {"name": "b", "score": 1}]
        calls = []

        def score(record):
            calls.append(record["name"])
            return np.int64(record["score"])

        engine = Order(key=score)
        actual = engine.sort(records)
        self.assertEqual([row["name"] for row in actual], ["a", "b", "c"])
        self.assertEqual(calls, ["c", "a", "b"])
        overridden = engine.sort(records, keys=np.array([0, 2, 1], dtype=np.int64))
        self.assertEqual([row["name"] for row in overridden], ["c", "b", "a"])
        self.assertEqual(calls, ["c", "a", "b"])

    def test_index_owns_a_key_snapshot_but_not_the_payload(self):
        # Documented ownership contract: OrderIndex takes a private copy of
        # the materialized keys (mutating the caller's key array afterwards
        # must not change index results), but retains the payload by
        # reference (mutating a mutable NumPy payload afterwards is visible,
        # exactly like any other unsynchronized live reference in Python).
        keys = np.array([3, 1, 2], dtype=np.int64)
        payload = np.array([30.0, 10.0, 20.0])
        engine = Order()
        index = engine.index(payload, keys=keys)
        keys[:] = 0  # mutate the source key array in place after indexing
        self.assertEqual(index.minimum, 10.0)
        self.assertEqual(index.maximum, 30.0)
        self.assertTrue(np.array_equal(index.ordered(), [10.0, 20.0, 30.0]))

        payload[0] = -1.0  # mutate the live payload in place after indexing
        self.assertTrue(np.array_equal(index.ordered(), [10.0, 20.0, -1.0]))

    def test_order_index_reuses_exact_permutation(self):
        records = [{"name": "c", "score": 2}, {"name": "a", "score": 1},
                   {"name": "b", "score": 1}, {"name": "d", "score": 3}]
        index = Order(key=lambda row: np.int64(row["score"])).index(records)
        self.assertIsInstance(index, OrderIndex)
        self.assertEqual(index.minimum["name"], "a")
        self.assertEqual(index.maximum["name"], "d")
        self.assertEqual(index.median()["name"], "b")
        self.assertEqual([row["name"] for row in index.ordered()],
                         ["a", "b", "c", "d"])
        self.assertEqual([row["name"] for row in index.ordered(descending=True)],
                         ["d", "c", "a", "b"])
        self.assertEqual([row["name"] for row in index.bottom_k(2)], ["a", "b"])
        self.assertEqual([row["name"] for row in index.top_k(2)], ["d", "c"])
        self.assertGreater(index.storage_bytes, 0)

    def test_order_index_runs_inverse_and_between(self):
        values = np.array([5, 1, 3, 1, 3, 5, 2], dtype=np.int64)
        engine = Order()
        index = engine.index(values, level="aggregates")
        self.assertEqual(index.level, "aggregates")

        # ascending order: 1,1,2,3,3,5,5 -> runs of sizes 2,1,2,2
        self.assertTrue(np.array_equal(index.runs.boundaries, [0, 2, 3, 5, 7]))
        self.assertEqual(index.runs.run_count, 4)
        self.assertTrue(np.array_equal(index.runs.sizes, [2, 1, 2, 2]))

        inverse = index.inverse_permutation
        self.assertTrue(np.array_equal(
            index.permutation[inverse], np.arange(values.size),
        ))
        self.assertTrue(np.array_equal(
            values[index.permutation][inverse[np.arange(values.size)]],
            values,
        ))

        gathered, count = index.between(2, 4)
        self.assertEqual(count, 3)
        self.assertTrue(np.array_equal(np.sort(gathered), [2, 3, 3]))
        gathered, count = index.between(2, 4, inclusive="neither")
        self.assertEqual(count, 2)
        self.assertTrue(np.array_equal(np.sort(gathered), [3, 3]))

        gathered, count = engine.between(values, 1, 1)
        self.assertEqual(count, 2)
        self.assertTrue(np.array_equal(gathered, [1, 1]))

    def test_order_index_stable_descending_matches_full_reverse_argsort(self):
        # Adversarial duplicate-heavy composite keys, cross-checked against a
        # full descending argsort (the previous, more expensive implementation).
        rng = np.random.default_rng(7)
        major = rng.integers(0, 5, size=200).astype(np.int64)
        minor = rng.integers(0, 3, size=200).astype(np.int64)
        engine = Order()
        index = engine.index(np.arange(200), keys=(major, minor), level="bidirectional")
        expected = engine.argsort((major, minor), descending=True)
        self.assertTrue(np.array_equal(index._descending_permutation(), expected))

    def test_order_index_level_validation(self):
        with self.assertRaises(ValueError):
            Order().index(np.array([1, 2, 3]), level="bogus")

    def test_structured_array_and_columnar_dict_keys(self):
        structured = np.array(
            [(2, 5), (1, 9), (1, 3)], dtype=[("score", "i8"), ("age", "i8")],
        )
        engine = Order()
        expected = np.lexsort((structured["age"], structured["score"]))

        self.assertTrue(np.array_equal(engine.argsort(structured), expected))

        columns = {"score": np.array([2, 1, 1]), "age": np.array([5, 9, 3])}
        self.assertTrue(np.array_equal(engine.argsort(columns), expected))

        payload = ["x", "y", "z"]
        self.assertEqual(engine.sort(payload, keys=structured),
                         [payload[i] for i in expected])
        index = engine.index(payload, keys=columns)
        self.assertEqual(index.ordered(), [payload[i] for i in expected])

        with self.assertRaises(ValueError):
            engine.argsort({})

    def test_order_engine_composite_keys(self):
        payload = ["x", "y", "z", "w"]
        fields = (np.array([1, 0, 1, 0], dtype=np.int64),
                  np.array([1, 2, 0, 2], dtype=np.int64))
        engine = Order()
        self.assertEqual(engine.sort(payload, keys=fields), ["y", "w", "z", "x"])

        uuid_keys = (uuid.UUID(int=3), uuid.UUID(int=1), uuid.UUID(int=2))
        self.assertTrue(np.array_equal(engine.argsort(uuid_keys), [1, 2, 0]))

    def test_order_engine_float_sort_uses_exact_total_order(self):
        values = np.array([np.nan, 0.0, -0.0, 2.0, -1.0])
        ordered = Order().sort(values)
        self.assertTrue(np.array_equal(ordered[:-1], [-1.0, -0.0, 0.0, 2.0]))
        self.assertTrue(np.isnan(ordered[-1]))
        self.assertIsInstance(Order().explain(values, operation="sort"), OrderPlan)

    def test_encoded_keys_and_explain_are_auditable(self):
        engine = Order.fit(np.arange(10.0))
        encoded = engine.encode(np.array([2.0, np.nan, -0.0]))
        self.assertIsInstance(encoded, EncodedKeys)
        self.assertEqual(encoded.codec, "float64-total-order")
        self.assertEqual(encoded.word_count, 2)
        self.assertEqual(encoded.missing_count, 1)
        self.assertTrue(encoded.exact)
        self.assertGreater(encoded.storage_bytes, 0)

        plan = engine.explain(np.array([3, 1, 2], dtype=np.int64))
        self.assertEqual(plan.kernel, "native-lsd-u64")
        self.assertEqual(plan.codec, "int64")
        self.assertTrue(plan.reference_warmed)
        self.assertIn("exact, stable", str(plan))
        self.assertEqual(plan.as_dict()["word_count"], 1)
        self.assertEqual(
            engine.explain(np.array([3, 1, 2], dtype=np.int64),
                           operation="select").kernel,
            "native-fused-msd-radix-select",
        )
        engine.close()

    def test_execution_records_last_plan_and_index_plan(self):
        engine = Order()
        values = np.array([3.0, 1.0, 2.0])
        engine.sort(values)
        self.assertEqual(engine.last_plan.kernel, "native-direct-float64-radix")
        self.assertEqual(engine.last_plan.operation, "sort")

        permutation = engine.argsort(["b", "a", "aa"])
        self.assertTrue(np.array_equal(permutation, [1, 2, 0]))
        self.assertEqual(engine.last_plan.kernel, "native-msd-bytes")

        index = engine.index(np.array([3, 1, 2], dtype=np.int64))
        self.assertEqual(index.plan.operation, "index")
        self.assertEqual(index.plan.kernel, "native-lsd-u64")

    def test_record_plan_false_skips_telemetry_without_changing_results(self):
        keys = np.array([3, 1, 2, 1], dtype=np.int64)
        payload = ["d", "b", "c", "a"]
        with_plan = Order()
        without_plan = Order(record_plan=False)

        self.assertTrue(np.array_equal(
            with_plan.argsort(keys), without_plan.argsort(keys),
        ))
        self.assertIsNotNone(with_plan.last_plan)
        self.assertIsNone(without_plan.last_plan)

        # Methods that chain a derived plan (index, sort) still build a real,
        # fully-populated plan for the object itself even with telemetry off
        # for the *engine's* last_plan pointer -- only the transient
        # per-call publish is skipped, not state another object depends on.
        self.assertEqual(
            with_plan.sort(payload, keys=keys), without_plan.sort(payload, keys=keys),
        )
        self.assertIsNone(without_plan.last_plan)

        index = without_plan.index(payload, keys=keys)
        self.assertIsInstance(index.plan, OrderPlan)
        self.assertEqual(index.plan.operation, "index")
        self.assertIsNone(without_plan.last_plan)
        self.assertEqual(index.median(), with_plan.index(payload, keys=keys).median())

        self.assertEqual(
            with_plan.select(payload, 1, keys=keys),
            without_plan.select(payload, 1, keys=keys),
        )
        self.assertIsNone(without_plan.last_plan)

    def test_custom_order_codec_executes_through_the_engine(self):
        class ReverseUnsignedCodec(OrderCodec):
            def encode(self, keys, *, descending=False, nulls="last"):
                values = np.ascontiguousarray(keys, dtype=np.uint64)
                return EncodedKeys(
                    codec="reverse-uint64",
                    order_name="descending unsigned integer order",
                    size=values.size,
                    words=(np.bitwise_not(values),),
                )

        engine = Order(codec=ReverseUnsignedCodec())
        self.assertTrue(np.array_equal(engine.argsort([1, 3, 2]), [1, 2, 0]))
        self.assertEqual(engine.last_plan.codec, "reverse-uint64")

    def test_runtime_reuses_grow_only_native_workspace(self):
        engine = Order()
        self.assertEqual(engine.runtime.stats.workspace_bytes, 0)
        reserved = engine.reserve(100)
        self.assertIsInstance(reserved, RuntimeStats)
        self.assertGreaterEqual(reserved.index_capacity, 100)
        self.assertGreaterEqual(reserved.float_capacity, 100)
        growth_events = reserved.growth_events

        first = engine.argsort(np.array([3, 1, 2], dtype=np.int64))
        self.assertTrue(engine.last_plan.workspace_reused)
        self.assertEqual(engine.runtime.stats.growth_events, growth_events)
        second = engine.argsort(np.array([0, 2, 1], dtype=np.int64))
        self.assertTrue(np.array_equal(first, [1, 2, 0]))
        self.assertTrue(np.array_equal(second, [0, 2, 1]))

        engine.sort(np.array([3.0, 1.0, 2.0]))
        self.assertTrue(engine.last_plan.workspace_reused)
        self.assertEqual(engine.runtime.stats.growth_events, growth_events)
        engine.clear_workspace()
        self.assertEqual(engine.runtime.stats.workspace_bytes, 0)

    def test_runtime_can_be_shared_and_serializes_native_workspace(self):
        runtime = OrderRuntime()
        engine = Order(runtime=runtime)
        arrays = [self.rng.integers(-100, 101, size=2000, dtype=np.int64)
                  for _ in range(8)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = list(pool.map(engine.argsort, arrays))
        for values, permutation in zip(arrays, actual):
            self.assertTrue(np.array_equal(
                permutation, np.argsort(values, kind="stable"),
            ))
        self.assertGreater(runtime.stats.index_capacity, 0)

    @unittest.skipIf((os.cpu_count() or 1) < 4, "needs at least 4 CPUs to observe speedup")
    def test_native_calls_release_the_gil_for_real_multicore_speedup(self):
        # ctypes.CDLL (not PyDLL) calls release the GIL around every foreign
        # call by default, so independent Order instances (own runtime, own
        # lock -- no contention) should let native argsort run truly
        # concurrently across Python threads. Stay below the native
        # OpenMP-parallel-argsort threshold (262144) so this measures GIL
        # release specifically, not that separate intra-call parallelism.
        n = 150_000
        arrays = [self.rng.integers(-10**9, 10**9, size=n, dtype=np.int64)
                 for _ in range(4)]

        def work(values):
            engine = Order()
            engine.reserve(n)
            started = time.perf_counter()
            for _ in range(3):
                engine.argsort(values)
            return time.perf_counter()-started

        serial_total = sum(work(values) for values in arrays)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(work, arrays))
        concurrent_wall = time.perf_counter()-started
        # Ideal would be ~4x, but shared CI runners have as few as 2-4 noisy
        # cores (measured 1.6x on GitHub ubuntu runners). >1.3x still proves
        # genuine concurrency: a GIL-held native call could not beat ~1.0x.
        self.assertGreater(serial_total/concurrent_wall, 1.3)

    def test_native_radix_select_matches_stable_argsort(self):
        engine = Order()
        arrays = [
            self.rng.integers(0, 17, size=1001, dtype=np.uint64),
            self.rng.integers(-8, 9, size=1001, dtype=np.int64),
            self.rng.integers(-8, 9, size=1001).astype(np.float64),
        ]
        for values in arrays:
            expected = order.argsort(values)
            for rank in (0, 1, 500, 999, 1000, -1):
                actual = engine.select(values, rank)
                normalized = rank if rank >= 0 else len(values)+rank
                self.assertEqual(actual, values[expected[normalized]])
                self.assertTrue(engine.last_plan.kernel.endswith("msd-radix-select"))
                self.assertLess(engine.last_plan.output_bytes,
                                engine.last_plan.workspace_bytes)

    def test_select_is_stable_for_equal_keys_and_composites(self):
        payload = ["max-first", "min", "max-second", "middle"]
        keys = np.array([3, 1, 3, 2], dtype=np.int64)
        engine = Order()
        self.assertEqual(engine.select(payload, 2, keys=keys), "max-first")
        self.assertEqual(engine.select(payload, 3, keys=keys), "max-second")
        descending = engine.sort(payload, keys=keys, descending=True)
        for rank, value in enumerate(descending):
            self.assertEqual(
                engine.select(payload, rank, keys=keys, descending=True), value,
            )
        fields = (np.array([1, 0, 1, 0], dtype=np.int64),
                  np.array([0, 2, 0, 1], dtype=np.int64))
        expected = engine.sort(payload, keys=fields)
        for rank, value in enumerate(expected):
            self.assertEqual(engine.select(payload, rank, keys=fields), value)

    def test_one_shot_median_materializes_object_key_once(self):
        payload = [{"value": 4}, {"value": 1}, {"value": 3}, {"value": 2}]
        calls = []

        def key(value):
            calls.append(value["value"])
            return np.int64(value["value"])

        engine = Order(key=key)
        self.assertEqual(engine.median(payload, method="lower")["value"], 2)
        self.assertEqual(calls, [4, 1, 3, 2])
        calls.clear()
        self.assertEqual(engine.median(payload, method="higher")["value"], 3)
        self.assertEqual(calls, [4, 1, 3, 2])

    def test_minmax_matches_stable_order_endpoints(self):
        engine = Order()
        payload = ["max-first", "min-first", "max-last", "min-last"]
        keys = np.array([3, 1, 3, 1], dtype=np.int64)
        self.assertEqual(engine.minmax(payload, keys=keys), ("min-first", "max-last"))
        self.assertEqual(
            engine.minmax(payload, keys=keys, descending=True),
            ("max-first", "min-last"),
        )
        self.assertEqual(engine.minimum(payload, keys=keys), "min-first")
        self.assertEqual(engine.maximum(payload, keys=keys), "max-last")
        self.assertEqual(engine.last_plan.kernel, "native-fused-scalar-minmax")
        self.assertEqual(engine.last_plan.workspace_bytes, 0)

        strings = ["b", "a", "b", "aa"]
        self.assertEqual(engine.minmax(strings), ("a", "b"))
        self.assertIn("fallback", engine.last_plan.reason)

        floats = np.array([2.0, np.nan, -1.0, np.nan])
        minimum, maximum = engine.minmax(floats)
        self.assertEqual(minimum, -1.0)
        self.assertTrue(np.isnan(maximum))

    def test_native_partial_order_matches_full_stable_order(self):
        engine = Order()
        for dtype in (np.uint64, np.int64, np.float64):
            for size in (0, 1, 2, 31, 1001):
                values = self.rng.integers(-8 if dtype is not np.uint64 else 0, 9,
                                           size=size).astype(dtype)
                payload = list(range(size))
                ascending = engine.sort(payload, keys=values)
                descending = engine.sort(payload, keys=values, descending=True)
                for k in (-1, 0, 1, 7, size, size+5):
                    count = max(0, min(k, size))
                    self.assertEqual(engine.bottom_k(payload, k, keys=values),
                                     ascending[:count])
                    self.assertEqual(engine.top_k(payload, k, keys=values),
                                     descending[:count])
                    self.assertEqual(engine.last_plan.kernel,
                                     "native-msd-select-lsd-subset")

    def test_partial_order_composite_nulls_and_string_fallback(self):
        engine = Order()
        payload = ["a", "b", "c", "d", "e"]
        fields = (np.array([1, 0, 1, 0, 1], dtype=np.int64),
                  np.array([2, 3, 1, 3, 1], dtype=np.int64))
        self.assertEqual(engine.bottom_k(payload, 3, keys=fields), ["b", "d", "c"])
        self.assertEqual(engine.top_k(payload, 3, keys=fields), ["a", "c", "e"])

        float_keys = np.array([2.0, np.nan, 1.0, np.nan, 3.0])
        self.assertEqual(engine.bottom_k(payload, 3, keys=float_keys), ["c", "a", "e"])
        self.assertEqual(engine.top_k(payload, 4, keys=float_keys), ["e", "a", "c", "b"])

        strings = ["b", "a", "aa", "b", ""]
        self.assertEqual(engine.bottom_k(strings, 3), ["", "a", "aa"])
        self.assertIn("fallback", engine.last_plan.reason)
        self.assertEqual(engine.top_k(strings, 3), ["b", "b", "aa"])

    def test_partial_order_materializes_python_key_once(self):
        payload = [{"value": 3}, {"value": 1}, {"value": 3}, {"value": 2}]
        calls = []

        def key(value):
            calls.append(value["value"])
            return np.int64(value["value"])

        result = Order(key=key).top_k(payload, 2)
        self.assertEqual([value["value"] for value in result], [3, 3])
        self.assertEqual(calls, [3, 1, 3, 2])

    def test_fitted_atom_select_hits_and_preserves_stable_label(self):
        reference = np.concatenate([
            np.zeros(100), np.ones(800), np.full(100, 2.0),
        ])
        engine = Order.fit(reference, n_bins=100, fitted_atom_threshold=0.1)
        self.assertIsInstance(engine.reference_profile, ReferenceProfile)
        atom = engine.reference_profile.atom(0.5)
        self.assertEqual(atom[0], 1.0)
        self.assertGreater(atom[1], 0.7)

        keys = np.array([2, 1, 0, 1, 1, 2, 0, 1, 1], dtype=np.int64)
        payload = [f"row-{index}" for index in range(len(keys))]
        rank = len(keys)//2
        expected = engine.sort(payload, keys=keys)[rank]
        actual = engine.select(payload, rank, keys=keys)
        self.assertEqual(actual, expected)
        self.assertEqual(engine.last_plan.kernel, "native-fitted-atom-select")
        self.assertTrue(engine.last_plan.reference_used)
        self.assertTrue(engine.last_plan.reference_hit)
        self.assertFalse(engine.last_plan.fallback_used)
        self.assertIn("estimated_mass", engine.last_plan.reference_hint)

    def test_fitted_atom_drift_falls_back_exactly(self):
        reference = np.concatenate([np.zeros(100), np.ones(800), np.full(100, 2.0)])
        engine = Order.fit(reference, n_bins=100, fitted_atom_threshold=0.1)
        keys = np.arange(101, 202, dtype=np.int64)
        expected = keys[np.argsort(keys, kind="stable")[50]]
        actual = engine.select(keys, 50)
        self.assertEqual(actual, expected)
        self.assertTrue(engine.last_plan.reference_used)
        self.assertFalse(engine.last_plan.reference_hit)
        self.assertTrue(engine.last_plan.fallback_used)
        self.assertTrue(engine.last_plan.kernel.endswith("msd-radix-select"))

    def test_persistent_drift_score_disables_planner_without_consecutive_misses(self):
        # An alternating hit/miss pattern keeps consecutive_misses bouncing
        # back to 0 on every hit, so the old miss-streak counter alone would
        # never disable the planner. The persistent EWMA drift score must
        # still catch it, per the epic's "beyond individual probes" goal.
        reference = np.concatenate([np.zeros(100), np.ones(800), np.full(100, 2.0)])
        engine = Order.fit(reference, n_bins=100, fitted_atom_threshold=0.1,
                           fitted_miss_limit=100, persistent_drift_limit=0.3,
                           drift_ewma_alpha=0.2)
        hit_keys = np.array([2, 1, 0, 1, 1, 2, 0, 1, 1], dtype=np.int64)
        hit_rank = len(hit_keys)//2
        miss_keys = np.arange(101, 202, dtype=np.int64)
        miss_rank = 50

        engine.select(miss_keys, miss_rank)
        self.assertFalse(engine.last_plan.reference_hit)
        self.assertAlmostEqual(engine.planner_stats.drift_score, 0.2, places=6)
        self.assertFalse(engine.planner_stats.reference_disabled)

        engine.select(hit_keys, hit_rank)
        self.assertTrue(engine.last_plan.reference_hit)
        self.assertEqual(engine.planner_stats.consecutive_misses, 0)
        self.assertAlmostEqual(engine.planner_stats.drift_score, 0.16, places=6)
        self.assertFalse(engine.planner_stats.reference_disabled)

        engine.select(miss_keys, miss_rank)
        self.assertAlmostEqual(engine.planner_stats.drift_score, 0.328, places=6)
        self.assertTrue(engine.planner_stats.reference_disabled)
        self.assertLess(engine.planner_stats.consecutive_misses, 100)

        engine.select(hit_keys, hit_rank)
        self.assertFalse(engine.last_plan.reference_used)

        engine.reset_planner()
        self.assertFalse(engine.planner_stats.reference_disabled)
        self.assertEqual(engine.planner_stats.drift_score, 0.0)

    def test_fitted_continuous_interval_selects_exact_stable_rank(self):
        reference = self.rng.normal(size=10_001)
        keys = reference[self.rng.permutation(reference.size)]
        payload = list(range(keys.size))
        engine = Order.fit(reference, n_bins=64, fitted_interval_radius=2)
        rank = keys.size//2
        expected_index = int(np.argsort(keys, kind="stable")[rank])
        actual = engine.select(payload, rank, keys=keys)
        self.assertEqual(actual, expected_index)
        self.assertEqual(engine.last_plan.kernel, "native-fitted-range-select")
        self.assertTrue(engine.last_plan.reference_hit)
        self.assertFalse(engine.last_plan.fallback_used)
        self.assertLess(engine.last_plan.drift_score, 0.01)
        self.assertFalse(engine.last_plan.drifted)
        self.assertIsInstance(engine.planner_stats, PlannerStats)
        self.assertEqual(engine.planner_stats.reference_hits, 1)

    def test_continuous_drift_disables_hints_after_repeated_misses(self):
        reference = self.rng.normal(size=2001)
        shifted = self.rng.normal(loc=100.0, size=2001)
        engine = Order.fit(reference, n_bins=64, fitted_miss_limit=3)
        rank = shifted.size//2
        expected = shifted[np.argsort(shifted, kind="stable")[rank]]
        for _ in range(3):
            self.assertEqual(engine.select(shifted, rank), expected)
            self.assertTrue(engine.last_plan.fallback_used)
            self.assertTrue(engine.last_plan.drifted)
        self.assertTrue(engine.planner_stats.reference_disabled)
        self.assertEqual(engine.planner_stats.consecutive_misses, 3)

        self.assertEqual(engine.select(shifted, rank), expected)
        self.assertFalse(engine.last_plan.reference_used)
        engine.reset_planner()
        self.assertFalse(engine.planner_stats.reference_disabled)

    def test_fitted_planner_stays_exact_under_adversarial_distributions(self):
        # Correctness, not hit rate, is the contract: whatever the fitted
        # planner proposes (hit, miss, or a disabled reference), select/sort
        # must still equal the universal exact stable order. Cover several
        # adversarial shapes beyond the single-Gaussian/duplicate cases above.
        rng = np.random.default_rng(2026_07_12)
        scenarios = {
            "all_duplicates": (np.full(500, 7.0), np.full(300, 7.0)),
            "heavy_power_law_skew": (
                np.concatenate([np.zeros(950), rng.power(0.1, size=50)*1e6]),
                np.concatenate([np.zeros(400), rng.power(0.1, size=20)*1e6]),
            ),
            "three_dense_clusters": (
                np.concatenate([rng.normal(-100, 0.5, size=300),
                               rng.normal(0, 0.5, size=400),
                               rng.normal(100, 0.5, size=300)]),
                np.concatenate([rng.normal(-100, 0.5, size=150),
                               rng.normal(0, 0.5, size=150),
                               rng.normal(100, 0.5, size=150)]),
            ),
            "sawtooth_duplicate_heavy": (
                np.tile(np.arange(7, dtype=np.float64), 150),
                np.tile(np.arange(7, dtype=np.float64), 60),
            ),
        }
        for name, (reference, later) in scenarios.items():
            with self.subTest(scenario=name):
                engine = Order.fit(reference, n_bins=64)
                expected_order = later[np.argsort(later, kind="stable")]
                for rank in (0, later.size//4, later.size//2, later.size-1):
                    self.assertEqual(engine.select(later, rank), expected_order[rank])
                self.assertEqual(engine.minimum(later), expected_order[0])
                self.assertEqual(engine.maximum(later), expected_order[-1])
                self.assertTrue(np.array_equal(engine.sort(later), expected_order))

    def test_quantile_partition_sort_matches_exact_order_under_drift(self):
        rng = np.random.default_rng(9)
        # Bucket edges are derived from the reference's fitted value range
        # (knots[0]/knots[-1]); a zero-range reference (all_duplicate) has no
        # usable range to bucket by and correctly falls back to the direct
        # kernel -- exercised separately below, not asserted to partition.
        large_scenarios = {
            "matched_gaussian": (rng.normal(size=20_000), rng.normal(size=15_000)),
            "heavy_shift_drift": (rng.normal(size=20_000), rng.normal(loc=500.0, size=15_000)),
        }
        for name, (reference, later) in large_scenarios.items():
            with self.subTest(scenario=name):
                engine = Order.fit(reference, n_bins=256)
                actual = engine.quantile_partition_sort(later)
                expected = np.sort(later)
                self.assertTrue(np.array_equal(actual, expected))
                self.assertEqual(engine.last_plan.kernel, "native-quantile-partition-sort")
                self.assertTrue(engine.last_plan.reference_used)
                self.assertTrue(engine.last_plan.exact)

        zero_range_engine = Order.fit(np.full(20_000, 3.0), n_bins=256)
        later = np.full(15_000, 3.0)
        self.assertTrue(np.array_equal(
            zero_range_engine.quantile_partition_sort(later), np.sort(later),
        ))

        # NaNs are collected last, same convention as the universal sort.
        engine = Order.fit(rng.normal(size=20_000), n_bins=256)
        with_nans = rng.normal(size=15_000)
        with_nans[::37] = np.nan
        actual = engine.quantile_partition_sort(with_nans)
        expected = np.sort(with_nans)
        self.assertTrue(np.array_equal(np.isnan(actual), np.isnan(expected)))
        finite = ~np.isnan(expected)
        self.assertTrue(np.array_equal(actual[finite], expected[finite]))

        # Stable descending order.
        descending = engine.quantile_partition_sort(with_nans, descending=True)
        finite_values = with_nans[~np.isnan(with_nans)]
        self.assertTrue(np.array_equal(
            descending[:finite_values.size], np.sort(finite_values)[::-1],
        ))

        # Signed-zero total-order edge case: must agree with the trusted
        # direct-value kernel, not plain numeric (-0.0 == 0.0) comparison.
        zeros_and_values = np.concatenate([
            np.array([0.0, -0.0]*5_000), rng.normal(size=15_000),
        ])
        oracle = Order().sort(zeros_and_values)
        actual = engine.quantile_partition_sort(zeros_and_values)
        self.assertTrue(np.array_equal(actual, oracle))

    def test_quantile_partition_sort_falls_back_when_not_applicable(self):
        rng = np.random.default_rng(10)
        values = rng.normal(size=200)

        # No fitted reference profile at all.
        unfitted = Order()
        self.assertTrue(np.array_equal(
            unfitted.quantile_partition_sort(values), np.sort(values),
        ))
        self.assertNotEqual(
            unfitted.last_plan.kernel if unfitted.last_plan else None,
            "native-quantile-partition-sort",
        )

        # Fitted, but far too small an input to partition usefully.
        engine = Order.fit(rng.normal(size=5_000), n_bins=64)
        self.assertTrue(np.array_equal(
            engine.quantile_partition_sort(values), np.sort(values),
        ))

        with self.assertRaises(ValueError):
            engine.quantile_partition_sort(values.reshape(20, 10))
        with self.assertRaises(TypeError):
            engine.quantile_partition_sort(values, descending="yes")

    def test_compact_model_contract(self):
        training = self.rng.normal(size=20_001)
        with MonotonicOrder(training, n_bins=256) as model:
            self.assertLess(model.storage_bytes, 5000)
            self.assertAlmostEqual(model.median, np.median(training), places=14)
            self.assertAlmostEqual(model.q1, np.quantile(training, 0.25), places=14)
            self.assertAlmostEqual(model.q3, np.quantile(training, 0.75), places=14)
            self.assertLess(abs(model.rank(0.0)-np.mean(training < 0.0)), 1/256)
        with self.assertRaises(RuntimeError):
            _ = model.n

    def test_native_handle_objects_refuse_pickling_value_objects_roundtrip(self):
        # Regression guard: MonotonicOrder used to pickle "successfully" by
        # serializing its raw ctypes pointer *value*, producing a clone that
        # aliases the same native allocation. Closing/destroying both then
        # double-frees it (this reliably crashed the interpreter before the
        # explicit __reduce__ guard). Live-handle/live-engine objects must
        # refuse pickling with a clear TypeError instead.
        model = MonotonicOrder(self.rng.normal(size=200))
        with self.assertRaises(TypeError):
            pickle.dumps(model)
        model.close()

        engine = Order.fit(self.rng.normal(size=500), n_bins=32)
        with self.assertRaises(TypeError):
            pickle.dumps(engine)
        with self.assertRaises(TypeError):
            pickle.dumps(OrderRuntime())
        index = engine.index(np.array([3, 1, 2], dtype=np.int64), level="runs")
        with self.assertRaises(TypeError):
            pickle.dumps(index)

        # Plain value objects are unaffected and round-trip normally.
        plan = engine.explain(np.array([1, 2, 3], dtype=np.int64))
        self.assertEqual(pickle.loads(pickle.dumps(plan)), plan)
        encoded = engine.encode(np.array([1, 2, 3], dtype=np.int64))
        self.assertEqual(pickle.loads(pickle.dumps(encoded)).codec, encoded.codec)
        self.assertTrue(np.array_equal(
            pickle.loads(pickle.dumps(engine.reference_profile)).knots,
            engine.reference_profile.knots,
        ))
        self.assertTrue(np.array_equal(
            pickle.loads(pickle.dumps(index.runs)).boundaries, index.runs.boundaries,
        ))

    def test_exact_sort_distributions_and_ieee_edges(self):
        arrays = [
            self.rng.normal(size=50_000),
            self.rng.uniform(-1, 1, size=50_000),
            np.repeat([7.0, 3.0, 9.0, 1.0], 10_000),
            np.array([np.nan, 0.0, -0.0, np.inf, -np.inf, -1.0, 1.0, np.nan]),
        ]
        for values in arrays:
            self.assert_same_float_order(order.sort(values),
                                         np.sort(values, kind="stable"))

    def test_other_exact_operations(self):
        values = np.array([3.0, 1.0, 3.0, 2.0, -0.0, 0.0])
        self.assertTrue(monotonic_order.is_sorted(order.sort(values)))
        self.assertTrue(np.array_equal(order.top_k(values, 2), [3.0, 3.0]))
        self.assertTrue(np.array_equal(order.bottom_k(values, 2), [-0.0, 0.0]))

    def test_radix_argsort_uint64_and_int64_is_stable(self):
        for values in (
            np.array([3, 1, 3, 2, 1, 0], dtype=np.uint64),
            np.array([0, -1, np.iinfo(np.int64).min, 7, -1,
                      np.iinfo(np.int64).max], dtype=np.int64),
        ):
            expected = np.argsort(values, kind="stable")
            actual = order.argsort(values)
            self.assertTrue(np.array_equal(actual, expected))
            expected_desc = np.asarray(sorted(range(len(values)),
                                              key=lambda i: int(values[i]), reverse=True))
            self.assertTrue(np.array_equal(order.argsort(values, descending=True),
                                           expected_desc))

    def test_radix_argsort_float_total_order_and_null_policy(self):
        values = np.array([np.nan, 0.0, -0.0, np.inf, -np.inf, 2.0, -3.0,
                           np.nan, 2.0])
        ordered = values[order.argsort(values)]
        self.assertTrue(np.all(np.isnan(ordered[-2:])))
        self.assertTrue(np.array_equal(ordered[:-2], [-np.inf, -3.0, -0.0, 0.0,
                                                       2.0, 2.0, np.inf]))
        zero_signs = np.signbit(ordered[np.equal(ordered, 0.0)])
        self.assertTrue(np.array_equal(zero_signs, [True, False]))
        first = values[order.argsort(values, nulls="first")]
        self.assertTrue(np.all(np.isnan(first[:2])))
        descending = values[order.argsort(values, descending=True)]
        self.assertTrue(np.array_equal(descending[:-2], [np.inf, 2.0, 2.0, 0.0,
                                                          -0.0, -3.0, -np.inf]))
        with self.assertRaises(ValueError):
            order.argsort(values, nulls="error")

    def test_apply_order_and_arbitrary_payload(self):
        payload = ["three-a", "one-a", "three-b", "two", "one-b"]
        keys = np.array([3, 1, 3, 2, 1], dtype=np.int64)
        permutation = order.argsort(keys)
        expected = ["one-a", "one-b", "two", "three-a", "three-b"]
        self.assertEqual(monotonic_order.apply_order(payload, permutation), expected)
        self.assertEqual(order.sort(payload, keys=keys), expected)

        records = [{"name": "c", "score": 2}, {"name": "a", "score": 1},
                   {"name": "b", "score": 1}]
        result = order.sort(records, key=lambda row: np.int64(row["score"]))
        self.assertEqual([row["name"] for row in result], ["a", "b", "c"])

    def test_invalid_argsort_and_permutation_inputs(self):
        with self.assertRaises(TypeError):
            order.argsort(np.array([1, 2], dtype=np.int32))
        with self.assertRaises(ValueError):
            order.argsort(np.ones((2, 2), dtype=np.uint64))
        with self.assertRaises(ValueError):
            monotonic_order.apply_order([1, 2], [0, 0])
        with self.assertRaises(ValueError):
            monotonic_order.apply_order([1], np.array([np.iinfo(np.uint64).max],
                                                   dtype=np.uint64))

    def test_randomized_argsort_properties(self):
        for dtype in (np.uint64, np.int64, np.float64):
            for size in (0, 1, 2, 17, 1000):
                if dtype is np.uint64:
                    values = self.rng.integers(0, 31, size=size, dtype=np.uint64)
                elif dtype is np.int64:
                    values = self.rng.integers(-15, 16, size=size, dtype=np.int64)
                else:
                    values = self.rng.integers(-15, 16, size=size).astype(np.float64)
                permutation = order.argsort(values)
                self.assertTrue(np.array_equal(np.sort(permutation), np.arange(size)))
                self.assertTrue(np.array_equal(permutation,
                                               np.argsort(values, kind="stable")))

    def test_large_scale_parallel_argsort_matches_stable_reference(self):
        # Above the native OpenMP threshold (262144), argsort_u64/lexargsort_u64
        # switch to a parallel per-thread-histogram radix pass. Duplicate-heavy
        # keys make stability adversarial; results must stay bit-identical to
        # NumPy's independent stable mergesort.
        n = 300_000
        values = self.rng.integers(0, 97, size=n).astype(np.int64)
        permutation = order.argsort(values)
        self.assertTrue(np.array_equal(
            permutation, np.argsort(values, kind="stable"),
        ))

        minor = self.rng.integers(0, 5, size=n).astype(np.int64)
        composite = order.lexargsort(values, minor)
        expected = np.lexsort((minor, values))
        self.assertTrue(np.array_equal(composite, expected))

    def test_two_level_argsort_adversarial_shapes_match_stable_reference(self):
        # n >= 32768 engages the cache-aware two-level argsort path (below
        # the 262144 OpenMP threshold, so this exercises it in every build).
        # Shapes chosen to stress the MSD partition: heavy duplicates,
        # all-equal keys, keys concentrated into one MSD bucket, and the
        # ascending early-return.
        n = 40_000
        shapes = {
            "duplicate-heavy": self.rng.integers(0, 13, size=n).astype(np.int64),
            "all-equal": np.full(n, 7, dtype=np.int64),
            "single-msd-bucket": (self.rng.integers(0, 1 << 20, size=n)
                                  .astype(np.int64) + (1 << 40)),
            "uniform": self.rng.integers(-(1 << 62), 1 << 62, size=n,
                                         dtype=np.int64),
            "descending": np.arange(n, 0, -1, dtype=np.int64),
            "floats-with-nan": np.where(
                self.rng.random(n) < 0.01, np.nan, self.rng.standard_normal(n)),
        }
        for label, values in shapes.items():
            permutation = order.argsort(values)
            expected = np.argsort(values, kind="stable")
            self.assertTrue(np.array_equal(permutation, expected),
                            f"two-level argsort diverged on {label}")
        ascending = np.arange(n, dtype=np.int64)
        self.assertTrue(np.array_equal(order.argsort(ascending),
                                       np.arange(n, dtype=np.intp)))

    def test_two_level_value_sort_adversarial_shapes_match_reference(self):
        # n >= 32768 engages the cache-aware two-level float64 sort path.
        n = 40_000
        shapes = {
            "duplicate-heavy": self.rng.integers(0, 13, size=n).astype(np.float64),
            "all-equal": np.full(n, 7.5),
            "one-hot-msd-bucket": 1e300 + self.rng.random(n) * 1e285,
            "signed-zero-and-extremes": np.concatenate([
                np.tile([0.0, -0.0, np.inf, -np.inf, 1e-308], n // 5)]),
            "uniform": self.rng.standard_normal(n),
            "descending-with-ties": -np.repeat(
                np.arange(n // 4, dtype=np.float64), 4),
        }
        for label, values in shapes.items():
            self.assert_same_float_order(order.sort(values), np.sort(values))
        with_nan = np.where(self.rng.random(n) < 0.01,
                            np.nan, self.rng.standard_normal(n))
        self.assert_same_float_order(order.sort(with_nan), np.sort(with_nan))

    def test_two_level_lexargsort_matches_numpy_lexsort(self):
        # n >= 32768 engages the multiword two-level path (serial builds).
        n = 40_000
        coarse = self.rng.integers(0, 5, size=n).astype(np.int64)
        fine = self.rng.integers(0, 97, size=n).astype(np.int64)
        self.assertTrue(np.array_equal(order.lexargsort(coarse, fine),
                                       np.lexsort((fine, coarse))))
        hot = np.zeros(n, dtype=np.int64)
        self.assertTrue(np.array_equal(order.lexargsort(hot, fine),
                                       np.lexsort((fine, hot))))
        f1 = self.rng.random(n)
        f2 = self.rng.random(n)
        self.assertTrue(np.array_equal(order.lexargsort(f1, f2),
                                       np.lexsort((f2, f1))))
        mixed = order.lexargsort(coarse, fine, descending=(False, True))
        expected = np.asarray(sorted(
            range(n), key=lambda i: (coarse[i], -fine[i])))
        self.assertTrue(np.array_equal(mixed, expected))

    def test_argsort_plan_reports_two_level_path(self):
        engine = Order()
        small = engine.explain(np.arange(1_000, dtype=np.int64))
        self.assertEqual(small.kernel, "native-lsd-u64")
        large = engine.explain(np.arange(40_000, dtype=np.int64))
        self.assertEqual(large.kernel, "native-two-level-argsort")
        values = self.rng.integers(0, 97, size=40_000).astype(np.int64)
        engine.argsort(values)
        self.assertEqual(engine.last_plan.kernel, "native-two-level-argsort")
        self.assertTrue(engine.last_plan.stable)
        self.assertTrue(engine.last_plan.exact)
        engine.close()

    def test_order_index_unique_matches_numpy(self):
        values = self.rng.integers(0, 40, size=500).astype(np.int64)
        index = order.index(values)
        self.assertTrue(np.array_equal(index.unique(), np.unique(values)))
        floats = np.repeat(self.rng.standard_normal(37), 3)
        self.rng.shuffle(floats)
        float_index = order.index(floats)
        self.assertTrue(np.array_equal(float_index.unique(), np.unique(floats)))
        composite = order.index(list("abcab"),
                                keys=(np.array([1, 2, 1, 2, 1], dtype=np.int64),
                                      np.array([1, 1, 2, 2, 1], dtype=np.int64)))
        with self.assertRaises(TypeError):
            composite.unique()

    def test_value_object_contracts_direct(self):
        from monotonic_order import DriftReport, RunMetadata

        report = DriftReport(expected_before=0.25, observed_before=0.30,
                             expected_mass=0.5, observed_mass=0.45,
                             score=0.10, drifted=False)
        self.assertEqual(pickle.loads(pickle.dumps(report)), report)
        self.assertFalse(report.drifted)

        runs = order.index(np.array([2, 1, 1, 3], dtype=np.int64)).runs
        self.assertEqual(runs.run_count, 3)
        self.assertEqual(runs.nbytes, runs.boundaries.nbytes)
        self.assertGreater(runs.nbytes, 0)

        with Order.fit(np.arange(1000, dtype=np.float64), n_bins=10) as engine:
            profile = engine.reference_profile
            lower, upper, lower_q, upper_q = profile.interval(0.5, radius=1)
            self.assertLessEqual(lower, upper)
            self.assertLessEqual(lower_q, 0.5)
            self.assertGreaterEqual(upper_q, 0.5)
            self.assertLessEqual(lower, engine.model.median)
            self.assertGreaterEqual(upper, engine.model.median)

    def test_order_runtime_kernel_wrappers_direct(self):
        from monotonic_order import OrderRuntime

        runtime = OrderRuntime()
        values = self.rng.integers(0, 50, size=2000).astype(np.int64)
        words = order.encode(values).words
        expected = np.argsort(values, kind="stable")

        permutation, _, _ = runtime.argsort(words)
        self.assertTrue(np.array_equal(permutation[:values.size], expected))
        selected, _, _ = runtime.select(words, 100)
        self.assertEqual(selected, expected[100])
        word = np.ascontiguousarray(words[0])
        selected, _, _ = runtime.select_scalar(word, 100, False)
        self.assertEqual(selected, expected[100])
        low, high = runtime.minmax(words)
        self.assertEqual(low, expected[0])
        self.assertEqual(high, expected[-1])
        low, high = runtime.minmax_scalar(word, False)
        self.assertEqual(low, expected[0])
        self.assertEqual(high, expected[-1])
        bottom, _, _ = runtime.bottom_k(words, 5)
        self.assertTrue(np.array_equal(bottom, expected[:5]))

        floats = self.rng.standard_normal(2000)
        sorted_floats, _, _ = runtime.sort_float(np.ascontiguousarray(floats))
        self.assertTrue(np.array_equal(sorted_floats[:floats.size],
                                       np.sort(floats)))

    def test_merged_with_is_bit_identical_to_full_rebuild(self):
        base = self.rng.integers(0, 25, size=3000).astype(np.int64)
        delta = self.rng.integers(0, 25, size=400).astype(np.int64)
        index = order.index(base)
        merged = index.merged_with(delta)
        rebuilt = order.index(np.concatenate([base, delta]))
        self.assertTrue(np.array_equal(merged.permutation,
                                       rebuilt.permutation))
        self.assertEqual(merged.plan.kernel, "sorted-merge-index")
        self.assertEqual(merged.median(), rebuilt.median())
        # source index untouched
        self.assertEqual(len(index), base.size)
        self.assertTrue(np.array_equal(index.ordered(), np.sort(base)))
        # floats and list payloads
        float_base = self.rng.standard_normal(1000)
        float_delta = self.rng.standard_normal(90)
        merged_floats = order.index(list(float_base)).merged_with(
            list(float_delta), keys=np.asarray(float_delta))
        # keys= applies to the delta only; base keys came from the payload
        rebuilt_floats = order.index(
            np.concatenate([float_base, float_delta]))
        self.assertTrue(np.array_equal(merged_floats.permutation,
                                       rebuilt_floats.permutation))
        # empty delta reuses the permutation verbatim
        empty = index.merged_with(np.empty(0, dtype=np.int64))
        self.assertTrue(np.array_equal(empty.permutation, index.permutation))
        # composite keys are out of scope, loudly
        composite = order.index(
            list("abcd"), keys=(np.array([1, 2, 1, 2], dtype=np.int64),
                                np.array([1, 1, 2, 2], dtype=np.int64)))
        with self.assertRaises(TypeError):
            composite.merged_with(list("ef"))
        # NaN-bearing keys are out of scope, loudly
        with self.assertRaises(TypeError):
            order.index(np.array([1.0, np.nan])).merged_with(
                np.array([2.0]))

    def test_refresh_reuses_valid_permutation_and_rebuilds_otherwise(self):
        values = self.rng.integers(0, 40, size=2000).astype(np.int64)
        index = order.index(values)
        # unchanged payload: revalidation hit
        refreshed = index.refresh()
        self.assertEqual(refreshed.plan.kernel, "revalidated-permutation")
        self.assertTrue(np.array_equal(refreshed.permutation,
                                       index.permutation))
        # order-preserving modification: still a hit
        shifted = values*np.int64(2) + np.int64(5)
        still_valid = index.refresh(shifted)
        self.assertEqual(still_valid.plan.kernel, "revalidated-permutation")
        self.assertTrue(np.array_equal(still_valid.ordered(),
                                       np.sort(shifted)))
        # order-breaking modification: rebuild, exact result
        reversed_values = -values
        rebuilt = index.refresh(reversed_values)
        self.assertNotEqual(rebuilt.plan.kernel, "revalidated-permutation")
        self.assertTrue(np.array_equal(
            rebuilt.permutation, np.argsort(reversed_values, kind="stable")))
        # tie-stability trap: keys become sorted-equal but the retained
        # tie order is stale — a plain sortedness check would wrongly
        # accept; the stability rule must force a rebuild.
        trap_base = np.array([2, 1], dtype=np.int64)
        trap_index = order.index(trap_base)
        self.assertTrue(np.array_equal(trap_index.permutation, [1, 0]))
        equalized = np.array([7, 7], dtype=np.int64)
        trap_refreshed = trap_index.refresh(equalized)
        self.assertTrue(np.array_equal(trap_refreshed.permutation, [0, 1]))
        # size change always rebuilds
        grown = index.refresh(np.concatenate([values, values[:5]]))
        self.assertEqual(len(grown), values.size + 5)

    def test_apply_order_numpy_axis(self):
        payload = np.array([[30, 10, 20], [3, 1, 2]])
        permutation = order.argsort(np.array([3, 1, 2], dtype=np.int64))
        actual = monotonic_order.apply_order(payload, permutation, axis=1)
        self.assertTrue(np.array_equal(actual, [[10, 20, 30], [1, 2, 3]]))

    def test_lexargsort_multiple_fields_and_directions(self):
        primary = np.array([1, 0, 1, 0, 1], dtype=np.int64)
        secondary = np.array([2, 3, 1, 3, 1], dtype=np.int64)
        actual = order.lexargsort(primary, secondary)
        self.assertTrue(np.array_equal(actual, [1, 3, 2, 4, 0]))
        mixed = order.lexargsort(primary, secondary,
                                             descending=(False, True))
        expected = np.asarray(sorted(range(5),
                                     key=lambda i: (int(primary[i]), -int(secondary[i]))))
        self.assertTrue(np.array_equal(mixed, expected))

    def test_tuple_key_orders_records_lexicographically(self):
        records = [
            {"group": 1, "score": 2, "name": "c"},
            {"group": 0, "score": 3, "name": "a"},
            {"group": 1, "score": 1, "name": "b"},
            {"group": 0, "score": 3, "name": "d"},
        ]
        result = order.sort(
            records,
            key=lambda row: (np.int64(row["group"]), np.int64(row["score"])),
        )
        self.assertEqual([row["name"] for row in result], ["a", "d", "b", "c"])

    def test_datetime_and_nat_policies(self):
        dates = np.array(["2025-01-02", "NaT", "2024-01-01", "2025-01-01"],
                         dtype="datetime64[D]")
        ordered = dates[order.argsort(dates)]
        self.assertTrue(np.array_equal(ordered[:-1], np.array(
            ["2024-01-01", "2025-01-01", "2025-01-02"], dtype="datetime64[D]")))
        self.assertTrue(np.isnat(ordered[-1]))
        first = dates[order.argsort(dates, descending=True, nulls="first")]
        self.assertTrue(np.isnat(first[0]))
        self.assertTrue(np.array_equal(first[1:], np.array(
            ["2025-01-02", "2025-01-01", "2024-01-01"], dtype="datetime64[D]")))

    def test_uuid_uses_full_128_bit_integer_order(self):
        values = [uuid.UUID(int=2**80), uuid.UUID(int=3), uuid.UUID(int=2**80),
                  uuid.UUID(int=1)]
        actual = order.argsort(values)
        expected = np.asarray(sorted(range(len(values)), key=lambda i: values[i].int))
        self.assertTrue(np.array_equal(actual, expected))
        descending = order.argsort(values, descending=True)
        expected_desc = np.asarray(sorted(range(len(values)),
                                          key=lambda i: values[i].int, reverse=True))
        self.assertTrue(np.array_equal(descending, expected_desc))

    def test_uuid_none_null_policy(self):
        values = [uuid.UUID(int=2), None, uuid.UUID(int=1), None]
        last = monotonic_order.apply_order(values, order.argsort(values))
        self.assertEqual(last[:2], [uuid.UUID(int=1), uuid.UUID(int=2)])
        self.assertEqual(last[2:], [None, None])
        first = monotonic_order.apply_order(values,
                                        order.argsort(values, nulls="first"))
        self.assertEqual(first[:2], [None, None])

    def test_variable_bytes_prefix_embedded_zero_and_stability(self):
        values = [b"b", b"a", b"aa", b"a\x00", b"", b"b", b"a"]
        actual = monotonic_order.radix_string_argsort(values)
        expected = np.asarray(sorted(range(len(values)), key=lambda i: values[i]))
        self.assertTrue(np.array_equal(actual, expected))
        descending = monotonic_order.radix_string_argsort(values, descending=True)
        expected_desc = np.asarray(sorted(range(len(values)),
                                          key=lambda i: values[i], reverse=True))
        self.assertTrue(np.array_equal(descending, expected_desc))
        blob = b"baaab"
        offsets = np.array([0, 1, 2, 4, 5], dtype=np.uintp)
        self.assertTrue(np.array_equal(monotonic_order.radix_bytes_argsort(blob, offsets),
                                       [1, 2, 0, 3]))

    def test_unicode_order_normalization_and_nulls(self):
        values = ["ёж", "apple", "é", "e\u0301", "😀", "", None, "apple"]
        actual = monotonic_order.radix_string_argsort(values)
        expected_present = sorted((i for i, value in enumerate(values) if value is not None),
                                  key=lambda i: values[i])
        self.assertTrue(np.array_equal(actual, [*expected_present, 6]))
        normalized = monotonic_order.radix_string_argsort(values, normalization="NFC")
        ordered = monotonic_order.apply_order(values, normalized)
        self.assertLess(ordered.index("é"), ordered.index("e\u0301"))
        first = monotonic_order.radix_string_argsort(values, nulls="first")
        self.assertEqual(first[0], 6)

    def test_order_by_string_key(self):
        records = [{"name": "zoe"}, {"name": "amy"}, {"name": "bob"}]
        ordered = order.sort(records, key=lambda row: row["name"])
        self.assertEqual([row["name"] for row in ordered], ["amy", "bob", "zoe"])

    def test_randomized_byte_string_properties(self):
        values = []
        for _ in range(1000):
            length = int(self.rng.integers(0, 20))
            values.append(bytes(self.rng.integers(0, 256, size=length, dtype=np.uint8)))
        values.extend(values[:50])
        for descending in (False, True):
            actual = monotonic_order.radix_string_argsort(values, descending=descending)
            expected = np.asarray(sorted(range(len(values)), key=lambda i: values[i],
                                         reverse=descending))
            self.assertTrue(np.array_equal(actual, expected))

    def test_enum_keys_require_explicit_integer_semantics(self):
        class Priority(Enum):
            LOW = "low"
            NORMAL = "normal"
            HIGH = "high"

        values = [Priority.HIGH, Priority.LOW, Priority.NORMAL]
        mapping = {Priority.LOW: 0, Priority.NORMAL: 1, Priority.HIGH: 2}
        keys = monotonic_order.enum_keys(values, mapping)
        self.assertEqual(order.sort(values, keys=keys),
                         [Priority.LOW, Priority.NORMAL, Priority.HIGH])
        with self.assertRaises(TypeError):
            monotonic_order.enum_keys(values)

    @staticmethod
    def reference_morton(point, bits):
        key = 0
        for bit in range(bits):
            for axis, coordinate in enumerate(point):
                key |= ((int(coordinate) >> bit) & 1) << (bit*len(point)+axis)
        return key

    def test_morton_2d_exhaustive_small_grid(self):
        bits = 3
        grid = np.array([(x, y) for x in range(1 << bits) for y in range(1 << bits)],
                        dtype=np.float64)
        encoded = monotonic_order.morton_encode(
            grid, bounds=((0, (1 << bits)-1), (0, (1 << bits)-1)), bits=bits,
        )
        expected = np.array([self.reference_morton(point, bits) for point in grid],
                            dtype=np.uint64)
        self.assertTrue(np.array_equal(encoded.keys, expected))
        self.assertEqual(np.unique(encoded.keys).size, grid.shape[0])
        self.assertFalse(encoded.exact)

    def test_morton_3d_exhaustive_small_grid(self):
        bits = 2
        grid = np.array([(x, y, z) for x in range(1 << bits)
                         for y in range(1 << bits) for z in range(1 << bits)],
                        dtype=np.float64)
        encoded = monotonic_order.morton_encode(
            grid, bounds=((0, 3), (0, 3), (0, 3)), bits=bits,
        )
        expected = np.array([self.reference_morton(point, bits) for point in grid],
                            dtype=np.uint64)
        self.assertTrue(np.array_equal(encoded.keys, expected))

    def test_morton_quantization_clipping_and_stability(self):
        points = np.array([[0.1, 0.1], [0.11, 0.11], [0.9, 0.9], [1.2, -0.1]])
        with self.assertRaises(ValueError):
            monotonic_order.morton_encode(points, bounds=((0, 1), (0, 1)), bits=2)
        encoded = monotonic_order.morton_encode(points, bounds=((0, 1), (0, 1)),
                                             bits=2, clip=True)
        self.assertEqual(encoded.clipped_coordinates, 2)
        permutation = order.argsort(encoded.keys)
        tied = [index for index in permutation if index in (0, 1)]
        self.assertEqual(tied, [0, 1])

    def test_morton_argsort_matches_encoded_key_order(self):
        points = self.rng.random((1000, 3))
        bounds = ((0, 1), (0, 1), (0, 1))
        encoded = monotonic_order.morton_encode(points, bounds=bounds, bits=21)
        actual = monotonic_order.morton_argsort(points, bounds=bounds, bits=21)
        expected = np.argsort(encoded.keys, kind="stable")
        self.assertTrue(np.array_equal(actual, expected))

    def test_morton_order_codec_matches_free_function_through_engine(self):
        points = self.rng.random((500, 2))
        bounds = ((0, 1), (0, 1))
        engine = Order(codec=MortonOrderCodec(bounds=bounds, bits=16))
        actual = engine.argsort(points)
        expected = monotonic_order.morton_argsort(points, bounds=bounds, bits=16)
        self.assertTrue(np.array_equal(actual, expected))

        plan = engine.explain(points)
        self.assertFalse(plan.exact)
        self.assertEqual(plan.codec, "morton2d")

        labels = np.arange(points.shape[0])
        ordered_labels = engine.sort(labels, keys=points)
        self.assertTrue(np.array_equal(ordered_labels, expected))

        index = engine.index(labels, keys=points)
        self.assertEqual(index.minimum, int(expected[0]))
        self.assertEqual(index.maximum, int(expected[-1]))

    def test_hilbert_order_codec_matches_free_function_through_engine(self):
        points = self.rng.random((500, 2))
        bounds = ((0, 1), (0, 1))
        engine = Order(codec=HilbertOrderCodec(bounds=bounds, bits=16))
        actual = engine.argsort(points)
        expected = monotonic_order.hilbert_argsort(points, bounds=bounds, bits=16)
        self.assertTrue(np.array_equal(actual, expected))

        encoded = engine.encode(points)
        self.assertFalse(encoded.exact)
        self.assertEqual(encoded.metadata["bits"], 16)
        self.assertIn("clipped_coordinates", encoded.metadata)

    @staticmethod
    def reference_hilbert(side, x, y):
        distance = 0
        scale = side//2
        while scale:
            rx = 1 if x & scale else 0
            ry = 1 if y & scale else 0
            distance += scale*scale*((3*rx) ^ ry)
            if ry == 0:
                if rx == 1:
                    x = side-1-x
                    y = side-1-y
                x, y = y, x
            scale //= 2
        return distance

    def test_hilbert_2d_matches_independent_reference(self):
        for bits in range(1, 6):
            side = 1 << bits
            grid = np.array([(x, y) for x in range(side) for y in range(side)],
                            dtype=np.float64)
            encoded = monotonic_order.hilbert_encode(
                grid, bounds=((0, side-1), (0, side-1)), bits=bits,
            )
            expected = np.array([self.reference_hilbert(side, int(x), int(y))
                                 for x, y in grid], dtype=np.uint64)
            self.assertTrue(np.array_equal(encoded.keys, expected))
            self.assertEqual(np.unique(encoded.keys).size, len(grid))

    def test_hilbert_full_grid_has_unit_neighbor_steps(self):
        bits = 5
        side = 1 << bits
        grid = np.array([(x, y) for x in range(side) for y in range(side)],
                        dtype=np.float64)
        bounds = ((0, side-1), (0, side-1))
        encoded = monotonic_order.hilbert_encode(grid, bounds=bounds, bits=bits)
        ordered = encoded.quantized[order.argsort(encoded.keys)]
        manhattan = np.sum(np.abs(np.diff(ordered.astype(np.int64), axis=0)), axis=1)
        self.assertTrue(np.all(manhattan == 1))
        self.assertFalse(encoded.exact)

    def test_hilbert_argsort_and_clipping(self):
        points = self.rng.random((1000, 2))
        bounds = ((0, 1), (0, 1))
        encoded = monotonic_order.hilbert_encode(points, bounds=bounds, bits=20)
        actual = monotonic_order.hilbert_argsort(points, bounds=bounds, bits=20)
        self.assertTrue(np.array_equal(actual, np.argsort(encoded.keys, kind="stable")))
        outside = np.array([[-1.0, 0.5], [0.5, 2.0]])
        with self.assertRaises(ValueError):
            monotonic_order.hilbert_encode(outside, bounds=bounds, bits=8)
        clipped = monotonic_order.hilbert_encode(outside, bounds=bounds, bits=8, clip=True)
        self.assertEqual(clipped.clipped_coordinates, 2)

    def test_engine_method_wrappers_match_free_functions(self):
        strings = ["pear", "", "apple", "pea", "apple"]
        self.assertTrue(np.array_equal(
            order.strings(strings), monotonic_order.radix_string_argsort(strings)))
        blob = b"baaab"
        offsets = np.array([0, 1, 2, 4, 5], dtype=np.uintp)
        self.assertTrue(np.array_equal(
            order.bytes(blob, offsets),
            monotonic_order.radix_bytes_argsort(blob, offsets)))
        points = self.rng.random((200, 2))
        bounds = ((0, 1), (0, 1))
        self.assertTrue(np.array_equal(
            order.morton_argsort(points, bounds=bounds, bits=16),
            monotonic_order.morton_argsort(points, bounds=bounds, bits=16)))
        self.assertTrue(np.array_equal(
            order.morton_encode(points, bounds=bounds, bits=16).keys,
            monotonic_order.morton_encode(points, bounds=bounds, bits=16).keys))
        self.assertTrue(np.array_equal(
            order.hilbert_argsort(points, bounds=bounds, bits=16),
            monotonic_order.hilbert_argsort(points, bounds=bounds, bits=16)))
        self.assertTrue(np.array_equal(
            order.hilbert_encode(points, bounds=bounds, bits=16).keys,
            monotonic_order.hilbert_encode(points, bounds=bounds, bits=16).keys))
        values = self.rng.normal(size=64)
        permutation = order.argsort(values)
        self.assertTrue(np.array_equal(
            order.apply(values, permutation),
            monotonic_order.apply_order(values, permutation)))

    def test_order_rank_delegates_to_bound_model(self):
        training = self.rng.normal(size=4096)
        with Order.fit(training, n_bins=64) as engine:
            for probe in (-1.0, 0.0, 1.5):
                self.assertEqual(engine.rank(probe), engine.model.rank(probe))
        with self.assertRaises(RuntimeError):
            Order().rank(0.0)

    def test_order_index_select_matches_ordered_gather(self):
        values = self.rng.integers(0, 50, size=501).astype(np.int64)
        index = order.index(values)
        expected = values[order.argsort(values)]
        self.assertEqual(len(index), values.size)
        for rank in (0, 1, 250, 499, 500, -1, -500):
            self.assertEqual(index.select(rank), expected[rank])
        with self.assertRaises(IndexError):
            index.select(501)
        with self.assertRaises(IndexError):
            index.select(-502)

    def test_order_index_between_inclusive_variants(self):
        values = np.array([1, 3, 3, 5, 7], dtype=np.int64)
        index = order.index(values)
        expectations = {"both": [3, 3, 5], "lower": [3, 3],
                        "upper": [5], "neither": []}
        for inclusive, reference in expectations.items():
            gathered, count = index.between(3, 5, inclusive=inclusive)
            self.assertEqual(count, len(reference))
            self.assertEqual(sorted(int(v) for v in gathered), reference)

    def test_cold_warmed_and_indexed_orders_are_identical(self):
        values = np.concatenate([
            self.rng.normal(size=3000),
            np.repeat(self.rng.normal(size=10), 50),
            np.array([np.nan, -0.0, 0.0, np.inf, -np.inf]),
        ])
        self.rng.shuffle(values)
        cold = Order()
        warmed = Order.fit(values[np.isfinite(values)], n_bins=128)
        cold_perm = cold.argsort(values)
        warmed_perm = warmed.argsort(values)
        indexed = warmed.index(values)
        self.assertTrue(np.array_equal(cold_perm, warmed_perm))
        self.assertTrue(np.array_equal(cold_perm, indexed.permutation))
        self.assert_same_float_order(values[cold_perm], indexed.ordered())

    def test_key_called_once_for_index_and_select(self):
        records = [{"name": name, "score": score}
                   for name, score in zip("edcba", [4, 1, 3, 1, 2])]
        calls = []

        def score(record):
            calls.append(record["name"])
            return np.int64(record["score"])

        engine = Order(key=score)
        index = engine.index(records)
        self.assertEqual(calls, list("edcba"))
        index.median()
        index.top_k(2)
        self.assertEqual(calls, list("edcba"))
        calls.clear()
        selected = engine.select(records, 0, key=score)
        self.assertEqual(selected["score"], 1)
        self.assertEqual(calls, list("edcba"))

    def test_exact_codec_encoded_words_are_monotonic(self):
        domains = (
            np.array([-9, -1, 0, 1, 9, 2**62], dtype=np.int64),
            np.array([0, 1, 5, 2**63, 2**64 - 1], dtype=np.uint64),
            np.array([-np.inf, -1e300, -1.5, -0.0, 0.0, 2.5, np.inf]),
            np.array(["2020-01-01", "2021-06-01", "2022-01-01"],
                     dtype="datetime64[s]"),
        )
        for sorted_values in domains:
            encoded = order.encode(sorted_values)
            self.assertTrue(encoded.exact)
            words = np.stack([w.astype(np.uint64) for w in encoded.words])
            for i in range(words.shape[1] - 1):
                left, right = words[:, i], words[:, i + 1]
                difference = next((j for j in range(words.shape[0])
                                   if left[j] != right[j]), None)
                if difference is not None:
                    self.assertLess(left[difference], right[difference])

    def test_model_scalar_contract_n_iqr_and_array_queries(self):
        training = np.arange(1001, dtype=np.float64)
        model = MonotonicOrder(training, n_bins=32)
        self.assertEqual(model.n, 1001)
        self.assertAlmostEqual(model.iqr, model.q3 - model.q1)
        self.assertAlmostEqual(model.iqr, 500.0, delta=2.0)
        quantiles = model.quantile_array([0.0, 0.25, 0.5, 1.0])
        self.assertEqual(quantiles.shape, (4,))
        for q, actual in zip([0.0, 0.25, 0.5, 1.0], quantiles):
            self.assertEqual(actual, model.quantile(q))
        self.assertEqual(MonotonicOrder.exact_quantile(training, 0.5),
                         np.quantile(training, 0.5))
        model.close()


if __name__ == "__main__":
    unittest.main()
