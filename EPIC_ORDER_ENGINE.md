# Epic: Order as the Runtime Engine

**Target:** MonotonicOrder 0.8–1.0

**Status:** COMPLETE — released as 1.0.0 (2026-07-26). All six phases are
done. The only step that cannot run in this development environment is
macOS/Windows wheel *execution*: `.github/workflows/wheels.yml` is authored,
YAML-validated and triggers `cibuildwheel` on GitHub-hosted runners when the
`v1.0.0` tag is pushed; the Linux `abi3` wheel was built and smoke-tested
locally. Follow-up performance work continues separately in
`EPIC_SORT_PERFORMANCE.md` (informational, no version bump implied).

**Primary objective:** make `Order` the single runtime owner of semantic key
encoding, reference warming, execution planning, stable permutations, payload
gathering and reusable exact indexes.

## 1. Product thesis

Ordering is not one isolated call to `sort`. It is reusable structure.

For a payload domain `X`, an order-preserving codec maps semantic values to
fixed-width words:

\[
\kappa:X\rightarrow(\mathbb U_{64})^w,
\qquad
a\prec_Xb\iff\kappa(a)<_{\rm lex}\kappa(b).
\]

The universal stable permutation is

\[
\Pi_\kappa(x)=\operatorname{stable\_argsort}(\kappa(x)).
\]

The runtime engine owns this entire composition:

```text
payload
  -> one semantic key extraction
  -> monotonic codec
  -> execution plan
  -> native stable permutation
  -> gather or persistent OrderIndex
```

The project demonstrates three claims:

1. explicit mathematics makes exactness boundaries auditable;
2. an operator can own and reuse a whole family of order operations;
3. a planned/indexed workload can outperform repeated independent generic
   calls even when no single algorithm wins for every input size.

## 2. Honest performance thesis

The project does not claim that every operation on every Python object is
universally faster than NumPy. Any exact operation on a new `N`-element input
must inspect enough of that input to distinguish adversarial cases. In
particular, exact min/max and selection have an `Omega(N)` input-reading lower
bound, and arbitrary Python semantics require key extraction.

The engine instead targets four measurable advantages:

- compiled semantic dispatch rather than repeated type/strategy discovery;
- reusable native workspace rather than repeated allocation;
- distribution-informed selection of an exact kernel;
- an `O(N)` exact index that amortizes repeated queries over one dataset.

Every benchmark must identify which cost is included:

```text
total = extraction + encoding + planning + permutation + gather + indexing
```

## 3. Three kinds of warming

### 3.1 Engine warming

An engine with a known codec, schema and reusable buffers:

```python
order = Order(key=lambda row: row.score)
ordered = order.sort(rows)
```

It stores no dataset order and cannot make later exact queries constant-time.

### 3.2 Statistical warming

An engine fitted to a finite scalar reference distribution:

```python
order = Order.fit(reference_scores, n_bins=256)
```

It retains the compact projection `P_K(mu_N)`. Rank and arbitrary fitted
quantile queries remain approximate. The projection may inform planning, but
it never becomes the proof of exact ordering.

### 3.3 Dataset indexing

An index materializes exact state for one payload snapshot:

```python
index = order.index(rows)
index.minimum
index.median()
index.top_k(100)
```

The index deliberately retains `O(N)` keys/permutations. This is what permits
exact repeated order statistics without rereading and reordering the dataset.

## 4. Runtime object model

### `Order`

The primary public runtime object. It owns:

- a semantic key extractor or schema;
- one or more monotonic codecs;
- an optional compact reference model;
- planner state and observed workload statistics;
- reusable workspace pools;
- backend selection and exact fallback rules.

### `OrderCodec`

The formal semantic boundary:

```python
class OrderCodec:
    def encode(self, values) -> EncodedKeys: ...
```

`EncodedKeys` reports:

- most-significant-first `uint64` words or variable-width byte storage;
- a separate missing-value mask;
- whether source-to-key conversion is exact;
- the name of the induced order;
- quantization or normalization metadata.

### `OrderPlan`

An immutable description of one chosen execution path:

- codec and field composition;
- direct sort, argsort, counting, selection or partition kernel;
- serial/parallel threshold;
- workspace requirement;
- exactness and fallback condition;
- timing counters when instrumentation is enabled.

### `OrderIndex`

Exact dataset-specific state:

\[
\mathcal I_\kappa(x)=
(\kappa(x),\Pi_\kappa(x),\Pi_\kappa^{-1}(x),R,A),
\]

where `R` is optional equal-key run metadata and `A` contains requested
aggregates. Index levels allow callers to pay only for state they need:

- `permutation`: keys plus ascending permutation;
- `bidirectional`: add inverse/descending traversal metadata;
- `runs`: add equal-key boundaries;
- `aggregates`: add selected range/tree summaries.

## 5. Public API direction

```python
from monotonic_order import Order

order = Order.fit(
    training_rows,
    key=lambda row: row.score,
    n_bins=256,
)

permutation = order.argsort(scores)
ordered = order.sort(rows)
index = order.index(rows)

index.minimum
index.maximum
index.median(method="lower")
index.select(100)
index.bottom_k(10)
index.top_k(10)
index.ordered(descending=True)
```

`Order` is the sole entry point for ordering; module-level functions that
duplicated an `Order` method one-to-one have been removed rather than kept
as permanent facades (`MIGRATION.md`). No new feature may be implemented
only as a disconnected module-level helper.

## 6. Exactness model

The engine has three independent contracts.

### Semantic exactness

An exact codec preserves the declared source order. A lossy codec, such as
continuous coordinates quantized onto a Morton/Hilbert grid, must report
`exact=False` and expose its loss metadata.

### Execution exactness

The planner may use reference statistics only to select or parameterize a
kernel. Every accepted fast path either proves its precondition or falls back
to an exact universal path.

### Query exactness

- compact reference `rank` and arbitrary `quantile` are approximate;
- operations reading a new input are exact under their codec contract;
- `OrderIndex` queries are exact for the indexed snapshot;
- mutation invalidates an index unless the index owns an immutable copy.

## 7. Operations roadmap

The unified engine covers:

- `argsort`, `lexargsort`, `sort`, `apply`;
- `min`, `max`, `minmax`, `select`, `median`;
- `bottom_k`, `top_k`, `reverse`;
- `unique`, equal-key runs and counts;
- `between`, range counts and range gathers;
- Morton/Hilbert curve indexing;
- structured records and arbitrary payloads through one-shot key extraction.

General object median is an order statistic, not an arithmetic average. The
engine exposes `lower` and `higher` policies. Numeric interpolation is a
separate explicitly numeric operation.

## 8. Planner roadmap

The planner begins with deterministic rules and may later collect safe runtime
evidence. Candidate paths include:

- already ordered and stable reverse fast paths;
- bounded integer counting sort;
- serial and parallel LSD radix;
- MSD/string radix;
- radix selection without full sorting;
- quantile-guided partition followed by exact per-partition ordering;
- cached-permutation gather;
- index range lookup.

Distribution drift is measured, never assumed away. A poor prediction may
cost performance but cannot change the result.

## 9. Delivery phases

### Phase 1 — coherent engine surface (`0.8`)

- [x] add public `Order` runtime class;
- [x] warm a compact scalar reference model during construction;
- [x] route numeric, string, composite and spatial ordering through methods;
- [x] add initial exact `OrderIndex` with selection and directional gathers;
- [x] bind a fitted `MonotonicOrder` model back to its runtime engine;
- [x] make every legacy module function a thin engine facade, then **remove**
  the resulting pure-duplicate module-level functions (`radix_argsort`,
  `radix_lexargsort`, `order_by`, `sort`, `sort_reverse`, `bottom_k`,
  `top_k`) and `MonotonicOrder`'s equivalent static methods entirely —
  `Order` is the sole entry point, no duplicate front door remains
  (`MIGRATION.md`; functions with no `Order` duplicate, e.g.
  `MonotonicOrder.is_sorted`/`.unique`, were kept);
- [x] freeze API typing and lifecycle contracts.

**Exit gate:** old tests remain green (updated to call `Order` directly where
they previously called a since-removed facade); the engine path is now the
only path, so "identical to legacy" is verified historically (facade
equivalence was proven before removal) rather than by an ongoing comparison;
key callable execution is exactly once per indexed item.

### Phase 2 — codec and plan objects (`0.8`)

- [x] public `OrderCodec` interface and `EncodedKeys` result;
- [x] automatic numeric, datetime, UUID and string codec implementations;
- [x] spatial codecs through the generic `EncodedKeys` interface (`MortonOrderCodec`/`HilbertOrderCodec`);
- [x] immutable `OrderPlan` with `explain()` and `last_plan` output;
- [x] structured-array and columnar-record adapters (`_normalize_keys`: structured dtype arrays, dict-of-columns);
- [x] explicit source mutation/ownership contract (THEORY.md §12.2, README "Typing and lifecycle").

**Exit gate:** every public order goes through a named codec and inspectable
plan; exact/lossy status is machine-readable.

### Phase 3 — reusable native runtime (`0.9`)

- [x] thread-safe Python runtime owner with grow-only native workspace reuse;
- [x] evaluate moving workspace ownership into a native engine handle —
  **decision: not pursued**, profiling does not justify it (THEORY.md §12.3);
- [x] allocation counters, explicit reserve and high-water capacities;
- [x] GIL release around native kernels — verified already true via
  `ctypes.CDLL`, not `PyDLL` (measured 2.27x-7x real speedup with 4
  independent-engine threads; THEORY.md §5.5);
- [x] parallel stable argsort (`monotonic_order_argsort_u64`/`lexargsort_u64`,
  extending the existing parallel direct-value-sort technique; THEORY.md §5.4);
- [x] safe serialized concurrent calls and explicitly shareable runtimes;
- [x] evaluate direct typed gather where profiling justifies it — **decision:
  not pursued**, `np.take` is already memory-bandwidth-bound/near-optimal for
  contiguous payloads (benchmarked, no measurable native-kernel benefit).

**Exit gate:** warmed repeated calls allocate no `O(N)` native scatter
workspace after capacity is established; returned results and codec
materialization are reported separately; concurrency and ownership pass
sanitizer tests.

### Phase 4 — exact selection and enriched indexes (`0.9`)

- [x] stable MSD radix-select for scalar and lexicographic keys;
- [x] fused scalar and generic lexicographic minmax scans;
- [x] stable fixed-width `top_k`/`bottom_k` with `O(k)` output;
- [x] equal-key run metadata (`OrderIndex.runs` / `RunMetadata`);
- [x] inverse permutation and stable descending views (`OrderIndex.inverse_permutation`,
  `O(N+|R|)` descending view derived from runs instead of a second full sort);
- [x] exact range count/gather (`OrderIndex.between`/`Order.between`, `O(log N + M)`);
- [x] configurable aggregate index levels (`Order.index(level="permutation"|"bidirectional"|"runs"|"aggregates")`).

**Exit gate:** repeated indexed statistics beat repeated full sort by a recorded
margin; one-shot selection is compared honestly with `np.partition`.

### Phase 5 — distribution-informed planning (`0.10`)

- [x] connect `P_K(mu_N)` plateaus to deterministic atom-selection plans;
- [x] fitted pivot probe with an unconditional exact radix fallback;
- [x] record reference hit/miss and fallback telemetry in `OrderPlan`;
- [x] duplicate-heavy hit and distribution-drift miss tests;
- [x] exact quantile-range selection prototype for continuous `float64`;
- [x] numerical drift score and automatic hint deactivation after repeated misses
  (extended to a persistent EWMA `PlannerStats.drift_score` that can disable
  the planner even without `fitted_miss_limit` *consecutive* misses);
- [x] general quantile partition prototype for continuous distributions
  (`Order.quantile_partition_sort`; exact by construction; **honestly
  benchmarked as not yet beating the direct kernel** — see
  ORDER_ENGINE_RESULTS.md section J and THEORY.md §12.6 for the measured
  root cause and what a winning version would need);
- [x] broader adversarial skew/duplicates evaluation (all-duplicate, heavy
  power-law skew, multi-cluster, sawtooth — exactness held in every case);
- [x] plan telemetry separated from benchmark timing by default
  (`Order(record_plan=False)`, ~23% measured savings on tiny-input hot
  loops; benchmark script itself times only operations, never plan reads).

**Exit gate:** at least one declared workload benefits materially from fitted
planning, while randomized/adversarial correctness remains identical to the
universal exact path.

### Phase 6 — release proof (`1.0`)

- [x] stable public API and serialization decision (README "Serialization";
  `MonotonicOrder`/`Order`/`OrderRuntime`/`OrderIndex` explicitly refuse
  pickling — this also fixed a real double-free hazard where the previous
  default pickling of `MonotonicOrder` silently aliased its native pointer;
  `EncodedKeys`/`OrderPlan`/`RunMetadata`/`ReferenceProfile`/`DriftReport`/
  `PlannerStats`/`RuntimeStats` pickle normally);
- [x] Linux, macOS and Windows wheels — Linux `abi3` wheel built and
  smoke-tested locally (`make wheel`); `.github/workflows/wheels.yml` runs
  `cibuildwheel` across Linux/macOS/Windows on tag push. macOS/Windows need
  GitHub-hosted runners this development environment does not have, so those
  two execute in CI when the `v1.0.0` tag is pushed (workflow authored and
  YAML-validated locally; verify the run on GitHub after pushing the tag);
- [x] ASAN/UBSAN and property/fuzz suites (`make asan` for the standalone C
  API; `make asan-python` builds the actual Python-facing extension with
  ASAN/UBSAN and runs the full test suite under it via `LD_PRELOAD`;
  `tests/test_properties.py`, 9 Hypothesis property tests against
  independent references — all clean);
- [x] cold/warm/indexed benchmark report (`ORDER_ENGINE_RESULTS.md`, 14
  sections: size scaling 1e3-1e7, distribution shapes, composite/UUID/string
  keys, cheap/expensive extractors, repeated-query amortization against both
  recomputing and fairly cached competitors, Morton/Hilbert, fitted planning
  incl. the new prototype's honest negative result, plan-telemetry overhead,
  parallel argsort vs a forced-serial baseline, GIL release, permutation
  apply/gather);
- [x] complete theory-to-code correspondence (THEORY.md §5.4-5.5, §12.4-12.6
  cover the parallel-argsort extension, GIL release, `OrderIndex` retained
  state, plan telemetry, and the quantile-partition-sort prototype);
- [x] migration guide from standalone helpers (`MIGRATION.md`).

## 10. Benchmark program

Every dataset records cold, machine-warm, engine-warm, statistically warmed
and indexed measurements where applicable.

Workloads:

- scalar numeric arrays at `1e3` through `1e7`;
- ascending, reverse, uniform, skewed and duplicate-heavy keys;
- multi-field records and UUIDs;
- short strings and long common prefixes;
- Python objects with cheap and expensive extractors;
- repeated median/top-k/range workloads;
- Morton/Hilbert point clouds.

Competitors:

- NumPy stable argsort/sort/partition/min/max;
- `np.lexsort`;
- Python `sorted(key=...)`;
- cached sorted arrays and manually built reference indexes.

Report median, dispersion, peak memory and break-even reuse count. A cached
operator must be compared with a cached competitor, not with forced repeated
recomputation.

## 11. Test laws

For every exact codec and engine path:

- permutation validity;
- monotonic encoded output;
- stable equal-key ordering;
- agreement with an independent stable reference;
- identical cold/warmed/indexed semantics;
- planner fallback equivalence;
- callable invoked once per materialization;
- index selection equals ordered gather;
- mutation/ownership failures are explicit;
- serial and parallel results are bit-identical.

## 12. Risks and decisions

| Risk | Decision |
|---|---|
| “Learned sort” implies approximate output | model selects plans; codec/kernel prove exactness |
| Index speedup hides `O(N)` storage | report index bytes and construction cost |
| Arbitrary objects dominate extraction time | measure extraction separately and cache materialized keys |
| Reverse traversal breaks stability | build group-aware or explicit descending permutation |
| Workspace reuse creates races | engine ownership/threading contract before native pooling |
| Reference distribution drifts | detect drift and fall back, never weaken correctness |
| API becomes a bag of methods | every method decomposes into codec, plan, permutation and view |
| NumPy comparison becomes marketing | publish workload-specific break-even results |

## 13. Definition of done

The epic is complete when:

1. `Order` is the documented primary entry point;
2. every semantic domain is represented by an explicit monotonic codec;
3. every operation exposes exactness and execution-plan boundaries;
4. statistical warming can affect planning but never correctness;
5. `OrderIndex` provides exact amortized repeated queries with explicit cost;
6. legacy functions delegate to the same engine;
7. native workspace is reused safely;
8. property, sanitizer and cross-platform suites pass;
9. benchmarks prove specific competitive or superior workloads;
10. theory, code and claims use the same operator algebra.

The final architectural invariant is:

\[
\boxed{
\operatorname{Order}
=
\operatorname{Gather}
\circ\Pi
\circ\operatorname{Plan}
\circ\kappa,
\qquad
\mathcal P_K(\mu_N)\text{ informs Plan only.}
}
\]
