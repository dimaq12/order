"""kappa, the codec: turn values into keys whose plain `<` IS your order.

The whole theory rests on one requirement:

    a  comes-before  b        if and only if        kappa(a) < kappa(b)

where the right-hand `<` is ordinary unsigned-integer comparison. Once
every value is such an integer key, a single integer-sorting machine (see
stable_radix.py) orders *anything* — floats, dates, UUIDs, tuples —
because all the domain-specific meaning was captured by kappa up front.

This file shows the two classic constructions, spelled out bit by bit.
"""
import struct

# Unsigned 64-bit integers are already their own keys: nothing to do.
# Every other domain is a bijection onto them.

UNSIGNED_SPAN = 1 << 64          # how many distinct 64-bit keys exist
SIGN_BIT = 1 << 63               # the single highest bit


def key_for_signed_int(value: int) -> int:
    """Signed integers: shift the whole number line up by 2**63.

    Signed 64-bit values live in [-2**63, 2**63).  Adding 2**63 slides
    that interval onto [0, 2**64) without ever reordering two numbers —
    adding a constant is order-preserving.  That is the entire proof.

        -2**63  (most negative)  ->  0                (smallest key)
             0                   ->  2**63            (middle key)
         2**63 - 1 (largest)     ->  2**64 - 1        (largest key)

    (In C this is one XOR with the sign bit; written as addition here
    because addition is what it *means*.)
    """
    assert -SIGN_BIT <= value < SIGN_BIT, "needs a 64-bit signed integer"
    return value + SIGN_BIT


def value_from_signed_key(key: int) -> int:
    """The exact inverse: slide the number line back down."""
    return key - SIGN_BIT


def key_for_float(value: float) -> int:
    """IEEE-754 doubles: two flips make the bit pattern sort correctly.

    A double's bits are [1 sign][11 exponent][52 mantissa].  Two lucky
    facts and one obstacle:

    * fact 1 — for POSITIVE floats, bigger number => bigger bit pattern
      (exponent sits above mantissa, both grow monotonically);
    * fact 2 — for NEGATIVE floats the pattern also grows with the
      MAGNITUDE... which for negatives means it grows the WRONG way
      (-1.0 < -0.5, but bits(-1.0) > bits(-0.5));
    * obstacle — the sign bit makes every negative float's pattern
      LARGER than every positive one's, upside down again.

    The classic repair, one branch:

      * positive (sign bit 0): flip ONLY the sign bit — this lifts all
        positives above all negatives-to-be while keeping their internal
        order (fact 1);
      * negative (sign bit 1): flip ALL 64 bits — flipping everything
        reverses an ordering, which un-reverses fact 2's wrong direction,
        and clears the sign bit so negatives land below positives.

    After the repair:  -inf < ... < -0.0 < +0.0 < ... < +inf, exactly as
    unsigned integers.  (The production codec also assigns NaN a key —
    the all-ones pattern, sorting last; left out here for clarity.)
    """
    (pattern,) = struct.unpack("<Q", struct.pack("<d", value))
    if pattern & SIGN_BIT:                    # negative: flip every bit
        return pattern ^ (UNSIGNED_SPAN - 1)
    return pattern ^ SIGN_BIT                 # positive: flip sign bit only


def value_from_float_key(key: int) -> float:
    """Undo the two flips, then reinterpret the bits as a double."""
    if key & SIGN_BIT:                        # was positive
        pattern = key ^ SIGN_BIT
    else:                                     # was negative
        pattern = key ^ (UNSIGNED_SPAN - 1)
    (value,) = struct.unpack("<d", struct.pack("<Q", pattern))
    return value


def demonstrate_order_preservation() -> None:
    """Print the property the codecs promise, on values chosen to hurt."""
    floats = [-float("inf"), -1e300, -1.5, -0.0, 0.0, 1e-308, 2.5, float("inf")]
    keys = [key_for_float(v) for v in floats]
    print("floats  :", floats)
    print("keys    :", [hex(k) for k in keys])
    print("keys ascending?", keys == sorted(keys))

    ints = [-(1 << 62), -1, 0, 1, 1 << 62]
    int_keys = [key_for_signed_int(v) for v in ints]
    print("ints    :", ints)
    print("keys ascending?", int_keys == sorted(int_keys))


if __name__ == "__main__":
    demonstrate_order_preservation()
