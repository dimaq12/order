# Changelog

All notable changes are documented here. The project follows semantic
versioning.

## 1.2.0 — 2026-07-27

Compatibility fixes surfaced by the first public CI run (all five 1.0/1.1
tag workflows were red; nothing here changes any computed result):

- fix `between()`/`top_k()`/`bottom_k()` raising
  `TypeError: Cannot cast array data from dtype('uint64') to dtype('int64')`
  on NumPy < 2.1 (the only NumPy line available to Python 3.9):
  `np.take` there refuses unsigned index arrays, so subset gathers now
  reinterpret the kernel's uintp indices as intp — zero-copy on the
  contiguous inputs every call site produces;
- declare `packaging>=24.2` in `[build-system].requires`: setuptools>=77
  needs it to validate the PEP 639 license expression, and some build
  environments (Windows cibuildwheel) exposed an older one, failing every
  wheel build at configure;
- CI: install `setuptools` explicitly in the sanitizers and OpenMP jobs
  (setup-python environments no longer ship it, and those jobs invoke
  `python setup.py build_ext` outside pip's isolated build env);
- relax the GIL-release concurrency assertion from >1.8x to >1.3x:
  shared CI runners measured 1.6x on 4 threads; >1.3x still proves the
  point, since a GIL-held native call cannot beat ~1.0x.

Precomputed-order features (EPIC_CACHE_AWARE_KERNELS.md phase 6; both
return fresh immutable snapshots — the index snapshot contract is applied
twice, never weakened):

- add `OrderIndex.merged_with(delta)`: stable O(N+D) merge of new rows
  into a derived index via two vectorized `searchsorted` position passes,
  bit-identical to a full rebuild of the concatenated payload (tested,
  including chained merges). Keys are extracted only for the delta, which
  is the honest value proposition: **~10x faster than a rebuild on
  payloads with Python key extraction** (3.5 vs 34.6 ms at 200k+2k
  objects); on plain NumPy key arrays it is ~parity with the (now very
  fast) two-level rebuild — measured and stated rather than implied
  otherwise. The result inherits a pre-built sorted-values cache so merge
  chains and `between()` never re-pay the initial gather. Single-word
  exact keys without missing values; composite/string/NaN-bearing keys
  raise `TypeError`;
- add `OrderIndex.refresh(payload)`: O(N) revalidation of the retained
  permutation against (possibly modified) data using the full stability
  rule — strictly increasing, or equal with ascending payload positions;
  a passing permutation is provably the unique stable answer and is
  reused (3.4x faster than a rebuild at 1M), anything else — including
  the sorted-but-stale-tie-order trap a plain sortedness check would
  accept — rebuilds. The tempting "repair small disorder" variant was
  rejected at the design gate: it cannot preserve tie stability
  detectably;
- partition/fitted-state reuse (the third phase-6 candidate) rejected for
  now: nothing it would beat that the shipped two-level partition does
  not already do distribution-agnostically.

## 1.1.0 — 2026-07-26

Cache-aware two-level kernels (`EPIC_CACHE_AWARE_KERNELS.md`). Every
result stays bit-identical to 1.0.0 — verified against independent stable
references on adversarial shapes under ASAN/UBSAN — only speed changed.

- **two-level stable argsort kernel**: `monotonic_order_argsort_u64` now
  dispatches (serial, n >= 32768) to a stable MSD partition + per-bucket
  reduced-LSD path that carries keys next to indices, eliminating the
  flat kernel's per-pass indirect key gather. All O(N) state lives in the
  caller's output/workspace buffers (SoA; 32-bit size_t platforms fall
  back to flat). Kernel A/B vs 1.0.0: 2.5x at 1M, 6.8x at 10M
  (duplicate-heavy); 3.5-5x faster than `np.argsort(kind="stable")`
  through the Python path from 10k up. This is also every
  `OrderIndex` construction;
- **two-level float64 value sort**: same composition on the value kernel,
  in the caller's out/workspace buffers; +16% at 100k to 2.4x at 10M over
  the 1.0.0 kernel (still behind `np.sort` on the honest fresh-vs-fresh
  comparison — ~1.16x at 10M, down from 2.2x — recorded in
  ORDER_ENGINE_RESULTS.md section C);
- the prototype's reproducible "~3M dip" was root-caused to per-call
  buffer allocation (mmap/page faults), not the algorithm — which is
  exactly why the integrated kernels allocate no O(N) state per call;
- dispatch is auditable: new `monotonic_order_argsort_path()` export;
  `OrderPlan.kernel` now reports `native-two-level-argsort` /
  `native-parallel-lsd-u64` / `native-lsd-u64`. OpenMP builds keep the
  parallel flat path first above 262,144 elements (measured 1.47x over
  serial two-level at 1M this cycle); the multiword `lexargsort` kernel
  is not yet ported and keeps its flat path;
- add `OrderIndex.unique()` — exact distinct keys of an indexed snapshot
  via run boundaries (the engine-composed complement to the kept
  `MonotonicOrder.unique` static);
- add `MONOTONIC_ORDER_NATIVE=1` opt-in for `-march=native` local source
  builds (~10% measured kernel win; never used for distributed wheels);
- benchmark program: new argsort size-scaling section C2 with
  executed-kernel column, section filter CLI, retained/workspace-bytes
  reporting; `ORDER_ENGINE_RESULTS.md` regenerated 2026-07-26 from a
  default-build run (the shipped path) plus an OpenMP-build run for the
  parallel sections, build stated per section;
- THEORY.md §5.4a documents the two-level composition, its stability
  induction and the exactness/dispatch contract;
- direct contract tests for `OrderRuntime` kernel wrappers, `DriftReport`,
  `RunMetadata.nbytes` and `ReferenceProfile.interval`; adversarial
  two-level shape tests in both the C harness and the Python suite;
- **two-level multiword lexargsort**
  (`monotonic_order_lexargsort_two_level_u64`): one stable MSD partition
  on the most-significant word bucket-groups *all* words into a pooled
  `n_words*n` workspace, replacing five indirect-gather passes per word
  with one gather per word plus cache-local refinements. Same-process
  A/B vs the flat kernel: 1.58x (3 low-cardinality int64 fields, 200k),
  1.62x (2-word float64, 500k), 0.97x accepted worst case (2 full-range
  int64 words, 1M). Dispatches itself (parallel flat when OpenMP engages,
  two-level for serial n >= 32768, flat otherwise/on allocation failure);
  the original `monotonic_order_lexargsort_u64` C entry is unchanged.
  This also resolves the release-day Morton-vs-lexargsort inversion in
  ORDER_ENGINE_RESULTS.md section I;
- **float64 key encoding 42% faster** (two vector passes, no `astype`
  copy — was `where(...).astype` at ~4 passes): at 10M this was 111 ms,
  nearly the cost of the sort kernel itself, now 64 ms; benefits every
  float64 argsort/index/encode call. Runtime pooling of transient encode
  buffers was considered and rejected: it would alias pooled memory into
  the public `EncodedKeys` value object for a measured ~6% end-to-end
  gain — not worth the ownership-contract risk.

## 1.0.0 — 2026-07-26

First stable release. `Order` is the sole documented runtime entry point; the
order-engine epic (`EPIC_ORDER_ENGINE.md`) is complete. Everything below was
delivered in this cycle.

Pre-release audit sweep (five independent audits over dead code, native
symbols, migration completeness, test coverage and benchmark coverage):

- remove dead native exports `monotonic_order_sort_inplace` and
  `monotonic_order_key` (no caller through ctypes, the extension, or
  `test_core.c`) together with their `ideal_order.h` compat mappings, and
  the unused `RADIX_MASK` define;
- remove the never-adopted `MonotonicOrder.argsort`/`.index` delegating
  methods (exactly the "duplicate front door" pattern this release
  eliminates; `Order.argsort`/`Order.index` are the entry points) and the
  undocumented `MonotonicOrder.percentile` alias of `.rank`;
- correct MIGRATION.md: `apply_order`, `radix_string_argsort`,
  `radix_bytes_argsort`, `morton_argsort`, `hilbert_argsort` *do* have thin
  `Order` method equivalents (`.apply`/`.strings`/`.bytes`/
  `.morton_argsort`/`.hilbert_argsort`); the standalone forms remain for
  their own reasons, not because no engine path exists;
- close test-law gaps (EPIC_ORDER_ENGINE.md §11): encode-level
  monotonicity for exact scalar codecs, a cold==warmed==indexed three-way
  agreement test, key-called-once for `index()`/`select()`,
  `OrderIndex.select` vs ordered-gather with `__len__` and negative ranks,
  `between` inclusive variants, engine method wrappers vs free functions,
  `Order.rank` delegation, and `MonotonicOrder.n`/`.iqr`/`.quantile_array`/
  `.exact_quantile`;
- benchmark honesty fixes: section H now includes the fair *cached*
  competitor (one `np.sort` + O(1)/`searchsorted` queries) the epic's own
  benchmark program demands, alongside the recomputing baseline, and
  reports retained-state bytes for both; new section N measures
  `Order.apply` gather against NumPy fancy indexing/`np.take`; section L
  now measures a real forced-serial (`OMP_NUM_THREADS=1` subprocess)
  baseline instead of announcing a comparison it didn't perform; every
  timing now prints its min..max sample spread next to the median;
- document the full engine/index method surface in README; add a
  superseded banner inside `EPIC_MONOTONIC_KEYS.md`; drop the stale
  `benchmark-engine: all` Makefile prerequisite and fix the stale
  `_native.cpython-*.so` exclude pattern in pyproject.

- fix `make benchmark-engine` never actually enabling OpenMP: it set
  `OMP_NUM_THREADS`/`OMP_PROC_BIND`/`OMP_PLACES` at runtime but never passed
  `MONOTONIC_ORDER_OPENMP=1` at build time, so the parallel radix passes
  (both the pre-existing one in `monotonic_order_sort` and the ones added
  to `argsort`/`lexargsort` this cycle) silently ran their serial fallback
  for every number in every prior benchmark report, *and* for the
  Python-level correctness test that specifically exists to check the
  parallel path (`test_large_scale_parallel_argsort_matches_stable_reference`
  was passing against the serial fallback). Add `make test-openmp` and
  `make asan-python-openmp` so the real Python extension's parallel path is
  actually exercised by tests and by ASAN/UBSAN, not only by the standalone
  `test_core.c` harness (which always built with `-fopenmp` directly and
  was correct all along); wire a matching `test-openmp` CI job. This does
  not change the shipped default (`pip install .` still builds without
  OpenMP, unaffected by this bug);
- add a fair single-thread-vs-single-thread benchmark comparison
  (`benchmark_engine.py` section B) after finding the first fix's own
  "corrected" numbers were still comparing 3 OpenMP threads against
  single-threaded `np.sort` (NumPy does not use OpenMP for sorting at all —
  verified with `taskset`); on that fair comparison `Order`'s radix sort is
  consistently ~1.6-2.1x slower than NumPy's, at every N measured. Also
  found parallel speedup itself to be unreliable on the development
  container: the identical properly-pinned 3-thread configuration measured
  both a ~1.6x win and a ~1.6x loss over single-threaded NumPy across
  different runs, cause undetermined (a container CPU quota was checked and
  ruled out); documented in `ORDER_ENGINE_RESULTS.md` and THEORY.md §5.4
  rather than reporting a cherry-picked number. Rewrote
  `ORDER_ENGINE_RESULTS.md` accordingly;
- introduce `Order` as the compositional runtime engine for key dispatch,
  stable permutations, reference warming and spatial order methods;
- add auditable `EncodedKeys`, extensible `OrderCodec`, immutable `OrderPlan`,
  `Order.explain()` and executed `Order.last_plan`;
- add a reproducible cold/warm/index benchmark and record the first runtime
  overhead and exact-index measurements;
- add `OrderRuntime`, a thread-safe grow-only owner for reusable native index
  and float workspaces, with `reserve`, capacity statistics and explicit
  release controls;
- add native stable MSD radix-select, fused `int64`/`uint64` selection,
  lexicographic/fused minmax scans and the public `select`, `median`, `minmax`,
  `minimum` and `maximum` engine operations;
- add native fixed-width partial ordering: MSD boundary selection, stable
  candidate retention and LSD sorting of only the requested `k` indices;
- connect fitted quantile plateaus to exact native atom probes, with observable
  reference hit/miss telemetry and unconditional radix fallback on drift;
- add checked continuous quantile-range selection, numerical drift scoring and
  automatic fitted-hint deactivation after repeated misses;
- introduce `OrderIndex` for reusable exact order statistics over retained key
  snapshots;
- bind compact `MonotonicOrder` reference models to their owning engine;
- add the complete 0.8–1.0 order-engine delivery epic and align the theory with
  the unified runtime architecture;
- add a native OpenMP-parallel stable radix pass to `argsort`/`lexargsort`
  (previously only the direct value sort had one), proven bit-identical to
  an independent stable reference under ASAN/UBSAN and randomized tests;
- **breaking:** remove the module-level `radix_argsort`, `radix_lexargsort`,
  `order_by`, `sort`, `sort_reverse`, `bottom_k`, `top_k` functions and the
  `MonotonicOrder.sort`/`.sort_reverse`/`.bottom_k`/`.top_k` static methods —
  each was, by the end of this cycle, a thin facade calling `Order` directly,
  so `Order` is now the sole entry point with no duplicate front door; see
  `MIGRATION.md`. `MonotonicOrder.is_sorted`/`.unique`/`.count_between`/
  `.exact_quantile` (no `Order` duplicate) are unaffected. Consolidate the
  benchmark suite the same way: remove `benchmark.py`, `benchmark_warmed.py`,
  `benchmark_argsort.py`, `benchmark_lexargsort.py`, `benchmark_strings.py`,
  `benchmark_spatial.py`, `benchmark_hilbert.py` and their `*_RESULTS.md`
  docs, superseded by `benchmark_engine.py`/`ORDER_ENGINE_RESULTS.md`;
- ship `py.typed` (PEP 561) and document the typing/lifecycle/ownership
  contracts;
- add `MortonOrderCodec`/`HilbertOrderCodec` so spatial ordering runs through
  the same `argsort`/`sort`/`select`/`index` methods and auditable `OrderPlan`
  as every scalar domain;
- accept NumPy structured-dtype arrays and dicts of equal-length columns
  anywhere a composite key is expected;
- add `OrderIndex.runs`/`RunMetadata` (equal-key run boundaries),
  `OrderIndex.inverse_permutation`, an `O(N)` run-boundary-based stable
  descending view (replacing a second full sort), `OrderIndex.between`/
  `Order.between` (exact `O(log N + M)` range count/gather), and
  configurable `Order.index(level=...)` eager-construction levels;
- extend the fitted planner's drift tracking to a persistent EWMA
  (`PlannerStats.drift_score`, `persistent_drift_limit`, `drift_ewma_alpha`)
  that can disable reference use even under an alternating hit/miss pattern
  that never strings together consecutive misses;
- add `Order(record_plan=False)` to skip `OrderPlan` construction cost for
  callers that do not need per-call telemetry (~23% measured savings on
  tiny-input hot loops);
- add `Order.quantile_partition_sort`, a fitted quantile-guided
  partition-then-sort prototype for continuous `float64` distributions,
  exact by construction under arbitrary drift/skew; measured and reported
  as not yet beating the direct native kernel at current scales, with root
  cause and a path to a competitive native implementation documented;
- fix a latent double-free hazard: `MonotonicOrder`'s default pickling
  serialized its raw native pointer *value*, producing a clone that aliased
  the same native allocation and crashed the process when both were closed;
  `MonotonicOrder`/`Order`/`OrderRuntime`/`OrderIndex` now explicitly refuse
  pickling with a clear error, while the plain value objects
  (`EncodedKeys`, `OrderPlan`, `RunMetadata`, `ReferenceProfile`,
  `DriftReport`, `PlannerStats`, `RuntimeStats`) pickle normally;
- add `make asan-python` (ASAN/UBSAN-instrumented Python extension run under
  the real test suite via `LD_PRELOAD`) and `tests/test_properties.py`, a
  Hypothesis-driven property/fuzz suite checked against independent
  references, both wired into CI;
- build and smoke-test a Linux `abi3` wheel; add a `cibuildwheel`
  GitHub Actions workflow for Linux/macOS/Windows wheels (macOS/Windows
  builds require GitHub-hosted runners not available in this environment
  and have not been executed, only authored and YAML-validated);
- add `MIGRATION.md` mapping every removed standalone helper to its `Order`
  equivalent, and a maximal 12-section cold/warm/indexed benchmark report
  (`ORDER_ENGINE_RESULTS.md`) covering size scaling to 1e7, distribution
  shapes, composite/UUID/string keys, Python object extractors, repeated-
  query amortization, Morton/Hilbert, fitted planning, plan telemetry
  overhead, parallel argsort, and measured GIL release.

## 0.7.0 — 2026-07-12

- rename the project and distribution from IdealOrder to MonotonicOrder;
- make `monotonic_order` and `MonotonicOrder` the canonical Python API;
- rename native files and exported symbols to `monotonic_order_*`;
- retain Python and C source-compatibility shims for the pre-0.7 names;
- rename the GitHub repository to `dimaq12/monotonic-order`;
- license the project under the MIT License.

## 0.6.0 — 2026-07-11

- add native Hilbert 2D encoding for one to 32 bits per axis;
- verify Hilbert keys against an independent exhaustive reference;
- report locality and construction-cost tradeoffs against Morton;
- fix permutation validation for NumPy 2.0 on Python 3.9;
- run the complete 36-test suite across the GitHub Actions matrix.

## 0.5.0 — 2026-07-11

- add explicit-bounds Morton 2D/3D spatial encoding;
- report quantized cells, clipping count and lossy-coordinate semantics;
- add spatial pipeline benchmarks.

## 0.4.0 — 2026-07-11

- add native variable-length byte radix ordering;
- add Unicode normalization and case-folding policy;
- add integer-ranked Enum key materialization.

## 0.3.0 — 2026-07-11

- add native multiword lexicographic argsort;
- add UUID, datetime and timedelta codecs;
- add stable multi-field ordering and tuple-key object ordering.

## 0.2.0 — 2026-07-11

- add stable radix argsort for `uint64`, `int64` and `float64` monotonic keys;
- add arbitrary-payload permutation helpers;
- package the native core through CPython's stable `abi3` interface.

## 0.1.0 — 2026-07-11

- introduce the compact reference-distribution model;
- add exact float64 sorting and stored statistics;
- document the mathematical operator and approximation boundary.
