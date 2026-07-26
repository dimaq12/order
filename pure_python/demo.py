"""A narrated end-to-end walkthrough — every intermediate state printed.

Run me:  python pure_python/demo.py

The arrays are tiny on purpose: each printed line is a frame an
animation could show.  The story has four acts, matching the theory:

  I.    kappa    — values become comparable integers
  II.   Pi       — one stable counting pass, watched digit by digit
  III.  the noun — a precomputed order answers questions for free
  IV.   the measure — a 17-number portrait of a whole distribution
"""
from distribution_portrait import DistributionPortrait
from monotonic_keys import key_for_float
from order_operator import OrderOperator
from precomputed_order import PrecomputedOrder
from stable_radix import DIGIT_BITS, digit_of, stable_counting_pass


def act_one_the_codec() -> None:
    print("=" * 64)
    print("ACT I - kappa: meaning becomes integers")
    print("=" * 64)
    values = [2.5, -1.0, 0.0, -0.0, 100.0, -2.5]
    print(f"{'value':>8} -> {'key (hex)':>18}")
    for value in values:
        print(f"{value:>8} -> {key_for_float(value):>#18x}")
    print("note: -0.0 < +0.0 in key space, -2.5 far below 2.5;")
    print("from here on, integer `<` IS float order.\n")


def act_two_the_stable_pass() -> None:
    print("=" * 64)
    print("ACT II - Pi: one counting pass, then induction")
    print("=" * 64)
    keys = [0x2A, 0x07, 0x2A, 0x63, 0x07]      # two pairs of duplicates
    print("keys       :", [hex(k) for k in keys])
    print("low digits :", [digit_of(k, 0) for k in keys])
    order = list(range(len(keys)))
    print("start order:", order, "(input positions)")
    order = stable_counting_pass(order, keys, 0)
    print("after pass :", order)
    print("read it    : positions of equal keys kept their input order -")
    print("             position 1 before 4 (both 0x07), 0 before 2 (0x2A).")
    print(f"that is stability; {64 // DIGIT_BITS} such passes sort 64 bits.\n")


def act_three_the_noun() -> None:
    print("=" * 64)
    print("ACT III - order as a noun: pay once, ask forever")
    print("=" * 64)
    rows = [{"city": "Riga", "temp": 21.0},
            {"city": "Oslo", "temp": 14.5},
            {"city": "Baku", "temp": 31.0},
            {"city": "Bern", "temp": 21.0},
            {"city": "Kyiv", "temp": 24.0}]
    index = PrecomputedOrder(rows, key_function=lambda row: row["temp"])
    print("permutation:", index.permutation)
    print("coldest    :", index.smallest()["city"])
    print("median     :", index.median()["city"])
    print("top 2 hot  :", [row["city"] for row in index.top(2)])
    print("ranks      :", index.ranks_of_all_elements())
    print("tied ranks :", index.equal_key_groups(),
          "<- Riga before Bern at 21.0: stability")
    print("every answer above was a lookup, not a sort.\n")


def act_four_the_measure() -> None:
    print("=" * 64)
    print("ACT IV - the operator lives on the distribution")
    print("=" * 64)
    import random
    random.seed(42)
    yesterday = [random.gauss(50.0, 10.0) for _ in range(100_000)]
    portrait = DistributionPortrait(yesterday, knot_count=16)
    print("portrait size:", portrait.memory_cells(), "numbers for 100k samples")
    for probe in (35.0, 50.0, 65.0):
        print(f"rank({probe}) ~ {portrait.approximate_rank(probe):.3f}")
    print("today's value 61.3 sits at ~"
          f"{portrait.approximate_rank(61.3):.0%} of yesterday's mass -")
    print("answered without storing yesterday at all.\n")


def epilogue() -> None:
    operator = OrderOperator()
    print("=" * 64)
    print(operator.explain([1, 2, 3]))
    print("The optimized C kernel in this repository computes the same")
    print("operator, bit for bit - only faster.  That sentence is tested.")


if __name__ == "__main__":
    act_one_the_codec()
    act_two_the_stable_pass()
    act_three_the_noun()
    act_four_the_measure()
    epilogue()
