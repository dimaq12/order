"""Order as a noun: keep the permutation, and queries become lookups.

Calling sort() and throwing the result away treats order as a verb.  The
precomputed order keeps three arrays —

    keys[i]          the key of payload element i        (what was asked)
    permutation[r]   which element holds rank r          (Pi itself)
    sorted_keys[r]   the key at rank r                   (Pi applied to keys)

— and suddenly every classical order statistic is a lookup:

    minimum          permutation[0]                       O(1)
    maximum          permutation[-1]                      O(1)
    k-th smallest    permutation[k]                       O(1)
    median           permutation[middle]                  O(1)
    top-k            permutation[-k:] reversed            O(k)
    range query      two binary searches + a slice        O(log N + M)
    rank of element  inverse permutation                  O(1) after O(N)

The price is memory: O(N) retained state.  That is the deliberate trade
this whole library is about — pay the sort once, remember it, and answer
questions for free.  (The production OrderIndex adds equal-key run
metadata, descending views, derived snapshots; same idea, more armor.)
"""
from bisect import bisect_left, bisect_right

from order_operator import OrderOperator
from stable_radix import apply_permutation


class PrecomputedOrder:
    """An exact, immutable snapshot of one payload's ordering."""

    def __init__(self, payload: list, key_function=None):
        operator = OrderOperator(key_function)
        self.payload = list(payload)               # snapshot, not a view
        self.keys = operator.encode(self.payload)
        self.permutation = operator.argsort(self.payload)
        self.sorted_keys = [self.keys[p] for p in self.permutation]

    def __len__(self) -> int:
        return len(self.payload)

    # -- O(1): the sort already happened -------------------------------
    def smallest(self):
        return self.payload[self.permutation[0]]

    def largest(self):
        return self.payload[self.permutation[-1]]

    def element_with_rank(self, rank: int):
        """The k-th smallest, without any partial sorting: rank r lives
        at permutation[r].  This one line is why the index exists."""
        return self.payload[self.permutation[rank]]

    def median(self):
        """Lower median: an order statistic, not an average — the payload
        may not even support arithmetic."""
        return self.element_with_rank((len(self) - 1) // 2)

    # -- O(k) ----------------------------------------------------------
    def top(self, k: int) -> list:
        """The k largest, descending — a slice of the permutation."""
        chosen = self.permutation[len(self) - k:]
        return apply_permutation(self.payload, list(reversed(chosen)))

    # -- O(log N + M) --------------------------------------------------
    def between(self, low_key: int, high_key: int) -> list:
        """Every element whose key falls in [low_key, high_key]: two
        binary searches find the rank window, the permutation names the
        rows.  Note what NumPy's boolean mask cannot give you: the result
        arrives in order, and you know WHICH payload rows matched."""
        first = bisect_left(self.sorted_keys, low_key)
        last = bisect_right(self.sorted_keys, high_key)
        return apply_permutation(self.payload, self.permutation[first:last])

    # -- O(N) once, O(1) per question afterwards ------------------------
    def ranks_of_all_elements(self) -> list[int]:
        """The inverse permutation: for each payload position, its rank.
        Built by one scatter — no second sort, ever."""
        ranks = [0] * len(self)
        for rank, position in enumerate(self.permutation):
            ranks[position] = rank
        return ranks

    def equal_key_groups(self) -> list[tuple[int, int]]:
        """Maximal runs of equal keys as (first_rank, last_rank+1) —
        which elements are tied, and stability tells you their order."""
        groups = []
        start = 0
        for rank in range(1, len(self) + 1):
            if rank == len(self) or self.sorted_keys[rank] != self.sorted_keys[start]:
                groups.append((start, rank))
                start = rank
        return groups


if __name__ == "__main__":
    from monotonic_keys import key_for_signed_int
    scores = [42, 7, 42, -3, 99, 7]
    index = PrecomputedOrder(scores)
    print("smallest / median / largest:",
          index.smallest(), index.median(), index.largest())
    print("top 2      :", index.top(2))
    print("in [7, 42] :", index.between(key_for_signed_int(7),
                                        key_for_signed_int(42)))
    print("ranks      :", index.ranks_of_all_elements())
    print("tied groups:", index.equal_key_groups())
