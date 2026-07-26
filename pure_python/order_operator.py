"""The order operator itself: Order = Gather . Pi . kappa.

Three components, already built:

    kappa   (monotonic_keys.py)  — meaning: values -> comparable keys
    Pi      (stable_radix.py)    — work: keys -> stable permutation
    Gather  (stable_radix.py)    — application: permutation -> any payload

This file only *composes* them — and that is the message.  The operator
is not a clever algorithm; it is a disciplined composition where each
stage has one job and an inspectable boundary.  The production engine
(src/monotonic_order/_engine.py) is this class plus armor: codecs for
more domains, NaN policy, plans, workspaces, native kernels.  Same
skeleton, same meaning.
"""
from monotonic_keys import key_for_float, key_for_signed_int
from stable_radix import apply_permutation, stable_permutation


class OrderOperator:
    """A reusable ordering: constructed once, applied to anything.

    `key_function` extracts the semantic key from a payload element (the
    "order by score" of your domain).  It is called exactly once per
    element per materialization — the operator, not the sorting passes,
    owns extraction.
    """

    def __init__(self, key_function=None):
        self.key_function = key_function or (lambda value: value)

    # -- kappa ---------------------------------------------------------
    def encode(self, payload: list) -> list[int]:
        """Extract semantic values, then translate each into an integer
        key.  After this line, all domain knowledge is spent: the rest of
        the pipeline sees only integers."""
        semantic_values = [self.key_function(element) for element in payload]
        return [self._integer_key(value) for value in semantic_values]

    @staticmethod
    def _integer_key(value) -> int:
        if isinstance(value, bool):
            raise TypeError("booleans are deliberately out of scope here")
        if isinstance(value, int):
            return key_for_signed_int(value)
        if isinstance(value, float):
            return key_for_float(value)
        raise TypeError(f"no codec for {type(value).__name__}; "
                        "teach _integer_key a new kappa first")

    # -- Pi ------------------------------------------------------------
    def argsort(self, payload: list) -> list[int]:
        """The stable permutation of this payload — the operator's real
        output.  Everything else is this permutation, applied."""
        return stable_permutation(self.encode(payload))

    # -- Gather . Pi . kappa ------------------------------------------
    def sort(self, payload: list) -> list:
        """The full composition, one line per stage."""
        keys = self.encode(payload)               # kappa
        permutation = stable_permutation(keys)    # Pi
        return apply_permutation(payload, permutation)  # Gather

    def explain(self, payload: list) -> str:
        """What would run, and why — the naive ancestor of OrderPlan."""
        return (f"Order over {len(payload)} elements: "
                f"kappa=per-element integer codec, "
                f"Pi=8x stable counting passes (LSD radix), "
                f"Gather=one comprehension; exact and stable by "
                f"construction — see THEORY.md sections 4 and 11.")


if __name__ == "__main__":
    rows = [{"name": "carol", "score": 2.5},
            {"name": "alice", "score": -1.0},
            {"name": "bob", "score": 2.5}]
    by_score = OrderOperator(key_function=lambda row: row["score"])
    print(by_score.explain(rows))
    print([row["name"] for row in by_score.sort(rows)])
    # alice first (smallest), then carol before bob: equal scores keep
    # input order — stability you can see.
