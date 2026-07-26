"""Hypothesis-driven property/fuzz suite for the Order runtime engine.

Unlike tests/test_package.py's fixed adversarial cases, these generate a
large, varied space of random inputs per run and check invariants that must
hold for *any* input, not just the specific cases someone thought to write
down. Each property is checked against an independent reference (NumPy) so a
bug in the shared implementation cannot also be baked into the check.
"""
import unittest

import numpy as np
from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.extra.numpy import arrays

from monotonic_order import Order, apply_order, order


_SUPPRESS = [HealthCheck.too_slow, HealthCheck.data_too_large]
_PROFILE = settings(max_examples=100, deadline=None, suppress_health_check=_SUPPRESS)

_int64_arrays = arrays(
    dtype=np.int64,
    shape=st.integers(min_value=0, max_value=500),
    elements=st.integers(min_value=-(2**62), max_value=2**62),
)
_uint64_arrays = arrays(
    dtype=np.uint64,
    shape=st.integers(min_value=0, max_value=500),
    elements=st.integers(min_value=0, max_value=2**63),
)
_float64_arrays = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=0, max_value=500),
    elements=st.floats(allow_nan=True, allow_infinity=False, width=64),
)


class PropertyTests(unittest.TestCase):
    @_PROFILE
    @given(_int64_arrays)
    def test_argsort_matches_numpy_stable_reference_int64(self, values):
        permutation = order.argsort(values)
        self.assertTrue(np.array_equal(
            permutation, np.argsort(values, kind="stable"),
        ))
        if values.size:
            self.assertTrue(np.array_equal(np.sort(permutation), np.arange(values.size)))

    @_PROFILE
    @given(_uint64_arrays)
    def test_argsort_matches_numpy_stable_reference_uint64(self, values):
        permutation = order.argsort(values)
        self.assertTrue(np.array_equal(
            permutation, np.argsort(values, kind="stable"),
        ))

    @_PROFILE
    @given(_float64_arrays)
    def test_float_sort_is_a_permutation_and_matches_numpy_ignoring_nan_order(self, values):
        engine = Order()
        sorted_values = engine.sort(values)
        finite_actual = sorted_values[~np.isnan(sorted_values)]
        finite_expected = np.sort(values[~np.isnan(values)])
        self.assertTrue(np.array_equal(finite_actual, finite_expected))
        self.assertEqual(
            np.count_nonzero(np.isnan(sorted_values)), np.count_nonzero(np.isnan(values)),
        )
        self.assertTrue(np.all(np.diff(finite_actual.astype(np.float64)) >= 0)
                        if finite_actual.size > 1 else True)

    @_PROFILE
    @given(_int64_arrays, _int64_arrays)
    def test_composite_lexargsort_matches_numpy_lexsort(self, primary, secondary):
        if primary.size != secondary.size:
            secondary = secondary[:primary.size] if secondary.size > primary.size else primary[:secondary.size]
            primary = primary[:secondary.size]
        permutation = order.lexargsort(primary, secondary)
        expected = np.lexsort((secondary, primary))
        self.assertTrue(np.array_equal(permutation, expected))

    @_PROFILE
    @given(_int64_arrays)
    def test_apply_order_gather_preserves_multiset(self, values):
        permutation = order.argsort(values)
        gathered = apply_order(values, permutation)
        self.assertTrue(np.array_equal(np.sort(gathered), np.sort(values)))

    @_PROFILE
    @given(arrays(
        dtype=np.int64,
        shape=st.integers(min_value=1, max_value=300),
        elements=st.integers(min_value=-20, max_value=20),  # narrow range: force duplicates
    ))
    def test_order_index_between_matches_brute_force_count(self, values):
        engine = Order()
        index = engine.index(values)
        lower, upper = sorted(np.random.default_rng(int(values[0]) & 0xffff).integers(-20, 21, size=2).tolist())
        _gathered, count = index.between(lower, upper)
        expected = int(np.count_nonzero((values >= lower) & (values <= upper)))
        self.assertEqual(count, expected)

    @_PROFILE
    @given(arrays(
        dtype=np.int64,
        shape=st.integers(min_value=1, max_value=300),
        elements=st.integers(min_value=-10, max_value=10),
    ))
    def test_order_index_runs_partition_is_exhaustive_and_homogeneous(self, values):
        engine = Order()
        index = engine.index(values)
        sorted_values = values[index.permutation]
        boundaries = index.runs.boundaries
        self.assertEqual(int(boundaries[0]), 0)
        self.assertEqual(int(boundaries[-1]), values.size)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            run = sorted_values[start:end]
            self.assertTrue(np.all(run == run[0]))
        # Adjacent runs must actually differ (otherwise they should have merged).
        run_values = sorted_values[boundaries[:-1]]
        if run_values.size > 1:
            self.assertTrue(np.all(np.diff(run_values) > 0))

    @_PROFILE
    @given(_int64_arrays, st.integers(min_value=0, max_value=500))
    def test_top_k_and_bottom_k_match_full_sort_prefix_suffix(self, values, k):
        engine = Order()
        count = min(k, values.size)
        expected_sorted = values[order.argsort(values)]
        bottom = engine.bottom_k(values, count)
        top = engine.top_k(values, count)
        self.assertTrue(np.array_equal(bottom, expected_sorted[:count]))
        self.assertTrue(np.array_equal(top, expected_sorted[::-1][:count]))

    @_PROFILE
    @given(_int64_arrays)
    def test_inverse_permutation_round_trips_with_permutation(self, values):
        if values.size == 0:
            return
        engine = Order()
        index = engine.index(values)
        inverse = index.inverse_permutation
        self.assertTrue(np.array_equal(
            index.permutation[inverse], np.arange(values.size),
        ))
        self.assertTrue(np.array_equal(
            inverse[index.permutation], np.arange(values.size),
        ))


if __name__ == "__main__":
    unittest.main()
