"""Pi, the stable permutation: one counting pass, repeated per digit.

The entire sorting machine is ONE idea — the stable counting pass — used
eight times.  Everything else in this file is bookkeeping.

Why a permutation and not sorted values?  Because the permutation is the
reusable object: apply it to the keys, to the payload rows, keep it in an
index (precomputed_order.py).  Values sorted in place forget where they
came from; a permutation remembers everything.
"""

DIGIT_BITS = 8                       # one byte per pass: humans can count to 256
DIGIT_COUNT = 1 << DIGIT_BITS        # 256 possible digit values
PASSES = 64 // DIGIT_BITS            # 8 passes cover a 64-bit key


def digit_of(key: int, pass_number: int) -> int:
    """Digit for this pass: byte number `pass_number`, counting from the
    least significant end.  Pass 0 reads the lowest byte, pass 7 the
    highest."""
    return (key >> (pass_number * DIGIT_BITS)) & (DIGIT_COUNT - 1)


def stable_counting_pass(order_so_far: list[int], keys: list[int],
                         pass_number: int) -> list[int]:
    """The heart of everything: reorder positions by ONE digit, stably.

    Three little loops:

    1. COUNT how many elements carry each digit value;
    2. turn counts into STARTING OFFSETS — digit d's group begins where
       all smaller digits' groups end (a running sum);
    3. SCATTER: walk the current order left to right and drop each
       element at its digit-group's next free slot.

    Step 3 is where stability comes from, and it is worth staring at:
    because we walk `order_so_far` left to right, two elements with the
    SAME digit are dropped in the order they already had.  A later pass
    on a higher digit therefore never scrambles what an earlier pass
    established among equals — each pass refines, none betrays.
    """
    counts = [0] * DIGIT_COUNT
    for position in order_so_far:                       # 1. count
        counts[digit_of(keys[position], pass_number)] += 1

    offsets = [0] * DIGIT_COUNT                         # 2. running sum
    total = 0
    for digit in range(DIGIT_COUNT):
        offsets[digit] = total
        total += counts[digit]

    next_order = [0] * len(order_so_far)                # 3. stable scatter
    for position in order_so_far:
        digit = digit_of(keys[position], pass_number)
        next_order[offsets[digit]] = position
        offsets[digit] += 1
    return next_order


def stable_permutation(keys: list[int]) -> list[int]:
    """Pi(keys): positions of the elements in ascending stable order.

    Least-significant digit first (LSD): after pass p, the order is
    correct with respect to the low p+1 digits; after the final pass it
    is correct, full stop.  The invariant carries through *because* each
    pass is stable — that is the induction THEORY.md §4.2 formalizes.

    Returns a permutation: result[0] is the position (in the original
    list) of the smallest element, result[-1] of the largest.  Equal keys
    keep their original relative positions — the definition of "stable".
    """
    order = list(range(len(keys)))          # start with identity: input order
    for pass_number in range(PASSES):
        order = stable_counting_pass(order, keys, pass_number)
    return order


def apply_permutation(payload: list, permutation: list[int]) -> list:
    """Gather: lay out any payload in the order the permutation dictates.

    This is deliberately trivial — that is the point.  Once the hard work
    is captured in Pi, ordering *anything* by it is one comprehension.
    """
    return [payload[position] for position in permutation]


if __name__ == "__main__":
    keys = [170, 45, 75, 90, 802, 24, 2, 66, 45]     # note the duplicate 45s
    perm = stable_permutation(keys)
    print("keys        :", keys)
    print("permutation :", perm)
    print("gathered    :", apply_permutation(keys, perm))
    first_45, second_45 = (i for i in perm if keys[i] == 45)
    print("stable? duplicates kept input order:", first_45 < second_45)
