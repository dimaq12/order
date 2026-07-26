# Migration guide: removed standalone helpers -> `Order`

`Order` is now the single entry point for ordering. The module-level
functions that duplicated it one-to-one (`radix_argsort`, `radix_lexargsort`,
`order_by`, `sort`, `sort_reverse`, `bottom_k`, `top_k`) and the
`MonotonicOrder` static methods that backed them (`.sort`, `.sort_reverse`,
`.bottom_k`, `.top_k`) have been **removed**. Every one of them was, by the
end, a thin facade calling the exact same engine code this guide points you
to — nothing is lost, only the duplicate front door.

Two groups of module-level API were deliberately kept:

- functions with no `Order` counterpart at all (`MonotonicOrder.is_sorted`,
  `.unique`, `.count_between`, `.exact_quantile`, the reference-model
  statistics, `enum_keys`);
- standalone forms that need no engine instance and either return richer
  results or skip key materialization (`apply_order`, `radix_string_argsort`,
  `radix_bytes_argsort`, `morton_encode`/`morton_argsort`,
  `hilbert_encode`/`hilbert_argsort`). These *do* have thin `Order` method
  equivalents (`Order.apply`/`.strings`/`.bytes`/`.morton_argsort`/
  `.hilbert_argsort`) so the engine surface is complete; the standalone
  forms remain because each has a reason of its own — see "Unaffected"
  below.

## Removed: direct replacements

| Removed | Use instead | Notes |
|---|---|---|
| `radix_argsort(keys, descending=, nulls=)` | `engine.argsort(keys, descending=, nulls=)` | Identical codec/kernel; `engine.explain(keys)` additionally shows you the plan before running it. |
| `radix_lexargsort(*fields, descending=, nulls=)` | `engine.lexargsort(*fields, descending=, nulls=)` | Same. |
| `order_by(payload, keys=, key=, ...)` | `engine.sort(payload, keys=, key=, ...)` | Identical parameter names; `engine.sort` additionally accepts a *composite* `keys=` tuple directly (not only via `key=`), and structured-array/dict-of-columns keys. |
| `sort(values)` (module-level, and `MonotonicOrder.sort`) | `engine.sort(values)` | Same native direct-value kernel and reusable workspace. |
| `sort_reverse(values)` | `engine.sort(values, descending=True)` | |
| `bottom_k(values, k)` (`MonotonicOrder.bottom_k`, float64 values only) | `engine.bottom_k(payload, k, keys=, key=)` | The engine version orders arbitrary payloads by any supported key, not only a raw float64 value array, and returns payloads (not just sorted values). |
| `top_k(values, k)` | `engine.top_k(payload, k, keys=, key=)` | Same relationship as `bottom_k`. |

## Unaffected (still first-class API)

| Function | Why it wasn't removed |
|---|---|
| `MonotonicOrder(data, n_bins)` / `Order.fit(...)` | `Order.fit` *is* the engine-composed form of this — construct a `MonotonicOrder` directly only if you want the compact reference model with no runtime/codec machinery attached. |
| `MonotonicOrder.is_sorted(values)` | A predicate over raw values, not a payload-ordering operation; no composition with codec/plan/index applies. |
| `MonotonicOrder.unique(values)` | Zero-setup value-level deduplication for a raw float64 array. The engine-composed forms are `engine.index(...).unique()` (exact distinct keys of an indexed snapshot, any scalar key type) and `engine.index(payload, keys=...).runs` for *labelled* duplicate handling. |
| `MonotonicOrder.count_between`/`.exact_quantile` | Zero-setup value-array queries with no engine instance required. `Order.between` is the engine-composed, payload-gathering counterpart when you also want the matching rows. |
| `enum_keys(values, order=)` | A key-materialization helper, meant to be passed as `keys=enum_keys(...)` to any `Order` method; it was never a standalone ordering operation. |
| `apply_order(payload, permutation, axis=)` | Generic permutation application with no engine instance required; `Order.apply` is the same function, `engine.apply(...)`. |
| `radix_string_argsort`/`radix_bytes_argsort` | Low-level primitives `Order.strings`/`Order.bytes` call internally; use them directly to skip Python key-materialization for already-encoded byte data. |
| `morton_encode`/`morton_argsort`, `hilbert_encode`/`hilbert_argsort` | Return the richer `MortonEncoding`/`HilbertEncoding` (quantized cells, clipping count) that `Order.encode()`'s generic `EncodedKeys` doesn't expose; `MortonOrderCodec`/`HilbertOrderCodec` wrap the same logic for the codec-based path (see below). |

## Capabilities `Order` has that the removed functions didn't

- **Auditable plans.** `engine.explain(keys)` / `engine.last_plan` show which
  codec and native kernel a call used, whether it's exact, and (once
  warmed) whether a fitted-reference hint was used or fell back — see
  `OrderPlan` in THEORY.md §12.
- **Reusable exact indexes.** `engine.index(payload, keys=...)` retains a
  stable permutation for a payload snapshot; repeated `select`/`median`/
  `top_k`/`bottom_k`/`between` queries against it skip re-sorting entirely
  (measured break-even: a handful of queries — see `ORDER_ENGINE_RESULTS.md`
  section G). None of the removed functions retained any state between
  calls.
- **Fitted planning.** `Order.fit(reference)` warms a compact reference
  distribution that `select`/`median` use to propose an exact pivot or
  range probe, unconditionally proven against the actual later array before
  being trusted (never approximate) — see THEORY.md §12 "Three kinds of
  warming" and `ORDER_ENGINE_RESULTS.md` section I.
- **Structured/columnar and spatial keys through one interface.** A NumPy
  structured array, a `dict` of equal-length columns, or Morton/Hilbert
  spatial coordinates can all be passed as `keys=`/`key=` to the same
  `argsort`/`sort`/`select`/`index` methods — no separate encode-then-argsort
  step required (see THEORY.md §12, `MortonOrderCodec`/`HilbertOrderCodec`).
- **Custom codecs.** Subclass `OrderCodec` to plug an arbitrary domain into
  the same engine, plan, and index machinery every built-in domain uses
  (`Order(codec=YourCodec())`).

## Example

```python
# before (radix_argsort, order_by, sort_reverse are removed)
# from monotonic_order import order_by, radix_argsort, sort_reverse
#
# ordered_rows = order_by(rows, key=lambda r: r.score)
# permutation = radix_argsort(keys, descending=True)
# values = sort_reverse(values)

# after
from monotonic_order import Order

engine = Order()
ordered_rows = engine.sort(rows, key=lambda r: r.score)
permutation = engine.argsort(keys, descending=True)
values = engine.sort(values, descending=True)

# only worth it if you'll query the same payload repeatedly:
index = engine.index(rows, key=lambda r: r.score)
index.median()
index.top_k(10)
index.between(10.0, 20.0)
```
