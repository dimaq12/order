# The order operator, spelled out in pure Python

This directory is the **expository twin** of the C11 kernel: the same
theory as [THEORY.md](../THEORY.md), with every trick removed. No C, no
cache-aware two-level passes, no OpenMP, no buffer pools — only the
original, naive algorithms with names that read like sentences. If the
production kernel is the racing engine, this is the transparent cutaway
model you put on the table to explain how engines work.

It exists to be *read* (and animated, and quoted in articles), not to be
fast. A test proves it computes bit-for-bit the same order as Python's
built-in `sorted` — the naive and the optimized implementations realize
**one and the same operator**; everything else in this repository is
about speed, never about meaning.

## The idea in four sentences

Ordering is usually treated as a verb — you call `sort` and the order is
gone the moment you need it again. This library treats order as a
**noun**: a reusable mathematical object. The pipeline is one composition,

```
Order  =  Gather ∘ Π ∘ κ
```

read right to left: `κ` translates your values into keys whose plain
integer comparison *is* your ordering (the codec); `Π` is the stable
permutation that a counting sort factors out of those keys; `Gather`
applies that permutation to any payload. And because `Π` is an object,
you can keep it: that is the precomputed index, where min/median/rank
queries stop costing a sort and start costing an array lookup.

One level higher sits the original insight this project grew from
(`FALAtest/order`, May 2026): the operator really lives on the
*distribution*, not the array — `O(μ)(x) = μ((-∞, x])` is the CDF, and
an array of any length is just a discretization of that one continuous
object. A compressed portrait of the CDF (a few hundred quantile knots)
answers rank and quantile questions in O(1) without touching the data at
all — approximately, and honestly labelled as such.

## Reading order

| File | What it teaches | Theory section |
|---|---|---|
| [`monotonic_keys.py`](monotonic_keys.py) | `κ`: how signed ints and IEEE-754 floats become integers whose `<` matches the original order — the one bit-trick this whole field rests on | THEORY §4 |
| [`stable_radix.py`](stable_radix.py) | `Π`: one stable counting pass (the heart), then LSD radix as "that pass, once per digit" | THEORY §4.2 |
| [`order_operator.py`](order_operator.py) | the composition `Gather ∘ Π ∘ κ` as a tiny class with an `explain()` | THEORY §12, EPIC_ORDER_ENGINE §4 |
| [`precomputed_order.py`](precomputed_order.py) | order as a noun: keep `Π`, answer min/median/top-k/range/rank in O(1)–O(log N) | THEORY §12.4 |
| [`distribution_portrait.py`](distribution_portrait.py) | `P_K(μ)`: the compressed CDF — the operator on measures itself | THEORY §2 |
| [`demo.py`](demo.py) | a narrated end-to-end walkthrough on arrays small enough to print — every intermediate state visible (animation-ready) | — |
| [`test_reference.py`](test_reference.py) | the bridge of trust: naive == `sorted()` == (by transitivity, via the main suite) the C kernel | THEORY §11 |

Run the story:

```bash
python pure_python/demo.py
python pure_python/test_reference.py
```

No dependencies — standard library only, on purpose: even NumPy would
hide the loops an animation wants to show.

## What was deliberately left out

Everything the production kernel adds changes *cost*, not *meaning*, and
so has no place here: NaN/missing-value policies, descending views,
composite multi-word keys, string/byte keys, spatial curves, the
cache-aware two-level partition, parallel passes, workspace reuse,
plan telemetry. Each of those is the same operator wearing armor; the
armor lives in [`monotonic_order.c`](../monotonic_order.c) and
[`src/monotonic_order/`](../src/monotonic_order/), measured honestly in
[ORDER_ENGINE_RESULTS.md](../ORDER_ENGINE_RESULTS.md).
