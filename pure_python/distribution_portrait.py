"""P_K(mu): the operator lives on the distribution, arrays just sample it.

This is the oldest idea in the project (FALAtest/order, May 2026), and
the most philosophical: the "true" order operator is a property of the
underlying measure mu, namely its CDF

    O(mu)(x) = mu((-inf, x])  =  F(x),

and any concrete array is merely a finite discretization of that one
continuous object.  So compress F itself: keep K quantile knots —
the values at ranks 0, 1/K, 2/K, ..., 1 of a reference sample — and you
hold a portrait of the distribution in O(K) memory that answers, for ANY
value and without touching the original data:

    approximate rank(x)      "what fraction of the mass lies below x?"
    approximate quantile(q)  "below which value lies fraction q?"

Both in O(log K) here (binary search + linear interpolation between
knots).  Both are honestly APPROXIMATE — resolution is 1/K probability
mass — while the knot values themselves are exact order statistics of
the reference.  The production engine keeps exactly this object
(MonotonicOrder / Order.fit) and additionally lets it *advise* the
exact kernels (fitted planning) — advice may be wrong about speed but
can never corrupt a result, because exactness always comes from the
kernel, never from the portrait.
"""
from bisect import bisect_right


class DistributionPortrait:
    """A compressed CDF: K+1 quantile knots of a reference sample."""

    def __init__(self, reference_sample: list[float], knot_count: int = 16):
        if not reference_sample:
            raise ValueError("a portrait needs at least one observation")
        self.knot_count = knot_count
        ordered = sorted(reference_sample)          # construction-time only;
        size = len(ordered)                         # the sample is NOT kept
        # knot j sits at rank round(j/K * (size-1)): evenly spaced in
        # probability, whatever the shape of the data in value space.
        self.knots = [ordered[round(j * (size - 1) / knot_count)]
                      for j in range(knot_count + 1)]

    def approximate_rank(self, value: float) -> float:
        """F(value), read off the portrait: locate the knot interval that
        brackets the value, then interpolate linearly inside it.

        Between knots the true CDF may wiggle; we answer with a straight
        line — that is the whole approximation, and its error is bounded
        by the 1/K probability step between knots."""
        if value <= self.knots[0]:
            return 0.0
        if value >= self.knots[-1]:
            return 1.0
        j = bisect_right(self.knots, value) - 1
        left, right = self.knots[j], self.knots[j + 1]
        inside = 0.0 if right == left else (value - left) / (right - left)
        return (j + inside) / self.knot_count

    def approximate_quantile(self, q: float) -> float:
        """F^{-1}(q): the mirror image — find the knot interval by
        probability, interpolate by value."""
        q = min(1.0, max(0.0, q))
        position = q * self.knot_count
        j = min(int(position), self.knot_count - 1)
        inside = position - j
        return self.knots[j] + inside * (self.knots[j + 1] - self.knots[j])

    def memory_cells(self) -> int:
        """The point of the exercise: O(K), independent of sample size."""
        return len(self.knots)


if __name__ == "__main__":
    import random
    random.seed(7)
    # A million observations...
    sample = [random.gauss(0.0, 1.0) for _ in range(1_000_000)]
    # ...portrayed by seventeen numbers.
    portrait = DistributionPortrait(sample, knot_count=16)
    print("memory cells:", portrait.memory_cells())
    print("rank(0.0)  ~", round(portrait.approximate_rank(0.0), 3),
          "(true: 0.5)")
    print("median     ~", round(portrait.approximate_quantile(0.5), 3),
          "(true: 0.0)")
    print("90th pct   ~", round(portrait.approximate_quantile(0.9), 3),
          "(true: 1.282)")
    # The same portrait answers for values it never saw, because it
    # portrays the distribution, not the array.
