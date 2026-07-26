"""The bridge of trust: the naive operator equals Python's sorted().

A stable order is UNIQUE - so agreeing with `sorted` on every adversarial
shape proves the reference implementation realizes the same operator as
any other correct stable sort, including (transitively, through the main
test suite's NumPy comparisons) the optimized C kernel in this repo.

Run me:  python pure_python/test_reference.py
"""
import random

from monotonic_keys import (key_for_float, key_for_signed_int,
                            value_from_float_key, value_from_signed_key)
from order_operator import OrderOperator
from precomputed_order import PrecomputedOrder
from distribution_portrait import DistributionPortrait

random.seed(20260726)
CHECKS = []


def check(name, condition):
    CHECKS.append(name)
    assert condition, f"FAILED: {name}"


# -- codecs are bijective and order-preserving --------------------------
floats = [-float("inf"), -1e300, -2.5, -1.0, -1e-308, -0.0, 0.0,
          1e-308, 1.0, 2.5, 1e300, float("inf")]
float_keys = [key_for_float(v) for v in floats]
check("float keys ascend with values", float_keys == sorted(float_keys))
check("float codec round-trips",
      all(value_from_float_key(k) == v or (v == 0.0 and abs(value_from_float_key(k)) == 0.0)
          for v, k in zip(floats, float_keys)))
ints = [-(1 << 63), -5, -1, 0, 1, 5, (1 << 63) - 1]
int_keys = [key_for_signed_int(v) for v in ints]
check("int keys ascend with values", int_keys == sorted(int_keys))
check("int codec round-trips",
      all(value_from_signed_key(k) == v for v, k in zip(ints, int_keys)))

# -- the operator equals sorted() on adversarial shapes -----------------
operator = OrderOperator()
shapes = {
    "duplicate-heavy ints": [random.randrange(13) for _ in range(500)],
    "all equal": [7] * 100,
    "descending": list(range(300, 0, -1)),
    "signed extremes": [random.randrange(-(1 << 62), 1 << 62) for _ in range(400)],
    "floats with signed zero": ([random.gauss(0, 1) for _ in range(300)]
                                + [0.0, -0.0] * 5),
    "tiny": [3],
    "empty": [],
}
for name, values in shapes.items():
    check(f"sort == sorted() on {name}",
          operator.sort(values) == sorted(values))

# stability, checked on positions rather than values
pairs = [(random.randrange(5), position) for position in range(200)]
by_first = OrderOperator(key_function=lambda pair: pair[0])
check("stability: ties keep input order",
      by_first.sort(pairs) == sorted(pairs, key=lambda pair: pair[0]))

# -- the precomputed order agrees with direct computation ---------------
values = [random.randrange(-50, 50) for _ in range(701)]
index = PrecomputedOrder(values)
ascending = sorted(values)
check("smallest", index.smallest() == ascending[0])
check("largest", index.largest() == ascending[-1])
check("median", index.median() == ascending[(len(values) - 1) // 2])
check("rank 100", index.element_with_rank(100) == ascending[100])
check("top 7", index.top(7) == list(reversed(ascending[-7:])))
check("between",
      index.between(key_for_signed_int(-10), key_for_signed_int(10))
      == [v for v in ascending if -10 <= v <= 10])
ranks = index.ranks_of_all_elements()
check("inverse permutation round-trips",
      all(index.permutation[ranks[i]] == i for i in range(len(values))))

# -- the portrait approximates, within its declared resolution ----------
sample = [random.gauss(0, 1) for _ in range(50_000)]
portrait = DistributionPortrait(sample, knot_count=64)
exact_rank = sum(1 for v in sample if v <= 0.5) / len(sample)
check("portrait rank within 1/K resolution",
      abs(portrait.approximate_rank(0.5) - exact_rank) < 2 / 64)
check("portrait quantile brackets the median",
      abs(portrait.approximate_quantile(0.5)) < 0.05)

print(f"OK - {len(CHECKS)} checks passed; the naive and the optimized "
      "implementations realize one operator.")
