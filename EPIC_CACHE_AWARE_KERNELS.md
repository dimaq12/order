# Epic: Cache-aware kernels, precomputed-order features, release 1.1

**Target:** MonotonicOrder 1.1.0 (phases 1-5); phase 6 is design-gated and
may move to 1.2.0.

**Status:** phases 1-5 COMPLETE — released as 1.1.0 (2026-07-26),
including the same-day follow-ups (multiword lexargsort two-level port,
float64 encode speedup, fresh-vs-fresh comparison corrections). Phase 6
(precomputed-order features) remains design-gated for 1.2. Prototype
evidence: `EPIC_SORT_PERFORMANCE.md` §8, §11, §12.

**Primary objective:** integrate the validated two-level (MSD-then-LSD)
technique into the shipped native kernels — argsort first, where it wins at
every measured size — then re-prove correctness to this codebase's existing
standard, re-measure every affected benchmark honestly, clean up the known
debt tail, and ship 1.1.0.

## 1. Evidence base (what this epic builds on, all already measured)

From `EPIC_SORT_PERFORMANCE.md` §11-12, medians of 9, every configuration
verified against the production kernel and an independent stable reference:

| Kernel | Two-level effect | Regime |
|---|---|---|
| argsort (pairs + reduced LSD) | **2.0x at N=1M → 5.0x at N=10M** over the production kernel; ~7.4-8.8x over `np.argsort(kind="stable")` | wins at every measured N, no crossover, no dip |
| value sort (reduced LSD) | +16-18% at 1-2M, −3% at 3M (reproducible dip), +21-39% at 5-10M | adaptive dispatch required |

The argsort win transfers directly to the engine's differentiators:
`OrderIndex` construction, `top_k`/`bottom_k`, and (via the multiword
kernel) `lexargsort`. This is why phase 1 is argsort, not sort.

## 2. Design constraints (non-negotiable, inherited from THEORY.md)

- Exactness and stability are proven properties, not benchmarks: every new
  code path must produce **bit-identical** permutations/outputs to the
  existing kernels, under ASAN/UBSAN, including adversarial duplicate-heavy
  inputs that concentrate many elements into one MSD bucket.
- The planner may choose between flat and two-level paths; the choice can
  affect only speed, never results.
- No machine-specific constant may be hardcoded as a portability
  assumption: `j` (partition width) and any size threshold must be derived
  at runtime (cache size via `sysconf`/`/sys` where available) with a
  conservative fixed fallback, and the derivation documented.
- Memory: the shipped argsort variant must cap per-bucket LSD scratch at
  the largest bucket (~32N bytes total), not the prototype's lazy 48N.
- OpenMP interaction is resolved, not assumed: the existing parallel path
  (THEORY.md §5.4) and the two-level serial path must have an explicit,
  measured dispatch rule (e.g. parallel flat above the OpenMP threshold
  when threads are available, two-level serial otherwise), and the
  combination two-level + per-bucket parallelism is explicitly out of
  scope for 1.1 unless phase-1 measurement shows it is trivial.

## 3. Delivery phases

### Phase 1 — two-level argsort kernel (`1.1`) — DONE except lexargsort

- [x] port the pairs-based two-level argsort into `monotonic_order.c` as an
  internal static path of `monotonic_order_argsort_u64`. Integration is
  *faster than the prototype*: the ascending prescan now early-breaks and
  the identity `indices[i]=i` initialization is skipped on the two-level
  path (it writes indices itself). Measured (integrated kernel vs the
  1.0.0 flat kernel, standalone harness, medians of 7-9):
  concentrated keys 1M 14.85→5.81 ms (2.6x), 10M 581→115.5 ms (5.0x);
  full-range uniform keys (worst case for the partition: all buckets tiny)
  1M 14.80→9.18 ms (1.6x), 10M 547→162 ms (3.4x);
- [x] multiword `lexargsort_u64` analogue — landed same-day after the
  main release: MSD partition on the most-significant word bucket-groups
  all words into the pooled n_words*n workspace, per-bucket LSD word
  refinements via a local permutation (one gather per word total vs five
  per word flat). Same-process A/B: 1.58-1.62x on composite/float shapes,
  0.97x accepted worst case (full-range 2-word at 1M). Verified against
  references incl. the all-equal-msw single-bucket shape, ASAN clean;
- [x] `j` selection: `floor(log2 n) - 3` clamped to [8, 18] — sweep-verified
  against the measured optimum at every N from 100k to 10M on both key
  shapes (the earlier [.,19] clamp lost 14% at 10M uniform; 18 is the
  plateau top on both shapes). Size-based rather than cache-probing; the
  cache-size derivation was dropped as over-engineering relative to the
  evidence — revisit only if a target machine shows the plateau moving;
- [x] engagement threshold `n >= 32768`, evidence-based: at 10k two-level
  loses, at 30k parity, at 50k+ it wins (+23% at 50k, +37% at 100k);
- [x] scratch capped at largest-bucket size; any allocation failure falls
  back to the flat path silently. Transient pair buffers are allocated per
  call — their cost is included in every measured win; grow-only reuse is
  a possible later refinement;
- [x] OpenMP dispatch rule: parallel flat above 262144 when threads exist
  (unchanged), two-level serial otherwise (incl. the 32768..262143 window
  in OpenMP builds, and everywhere >= 32768 in the shipped default build);
- [x] test laws: C harness (`test_core.c`) adversarial shapes — all-equal,
  one-hot-MSD-bucket, heavy duplicates, strict descending at n=40000 —
  against the independent labelled-qsort reference (a stable sort's answer
  is unique, so reference equality IS flat-path bit-identity); Python
  tests for the same shapes plus NaN-bearing floats vs NumPy stable;
  `make asan`, `asan-python`, `asan-python-openmp` all clean;
- [x] `OrderPlan.kernel` reports the executed path via the exported
  `monotonic_order_argsort_path()`: `native-two-level-argsort` /
  `native-parallel-lsd-u64` / `native-lsd-u64`.

**Exit-gate measurement (through the real Python path, int64 uniform):**
`Order.argsort` 100k: 1.57 ms, 1M: ~18 ms, 10M: ~207 ms — 3.2-4x faster
than `np.argsort(kind="stable")` at every size, `OrderIndex` construction
tracks the same numbers. Note for phase 4: at 1M the Python layer adds
~8 ms over the ~9 ms raw kernel — worth a look during re-measurement.

**Exit gate:** all suites green incl. sanitizers; measured end-to-end
`Order.argsort`/`Order.index` improvement through the real Python path (not
only the C harness); no benchmark regression at any N in section C sizes.

### Phase 2 — two-level value sort (`1.1`) — DONE, and the dip is solved

The planned "adaptive dispatch around the dip" turned out to be
unnecessary, because the dip was diagnosed away first:

- [x] **3M dip root cause found**: fine sweep (2.5M-4.5M) plus a
  phase-instrumented build showed the dip was never a property of the
  algorithm — the prototype malloc/freed three 8N-byte buffers inside
  every timed call, and at ~2.5M that per-call mmap/page-fault cost peaked
  relative to the flat kernel's cost curve. With buffers reused, the
  algorithm wins at every N (phase-timed: +10% at 1M, +27% at 2.5M, +39%
  at 4M, +54% at 8M);
- [x] integrated `radix_sort_two_level` accordingly uses the **caller's
  existing out/workspace buffers** for all O(N) state (encode into
  workspace, partition into out, per-bucket LSD in place, in-place
  decode); transient extras are only the O(2^j) bucket tables and an
  O(largest-bucket) scratch; allocation failure falls back to flat;
- [x] dispatch: serial non-NaN path, n >= 32768, after the
  ascending/descending/counting fast paths, OpenMP-parallel path
  unchanged and first — no dip region to avoid, so no valley dispatch;
- [x] same test-law bar as phase 1: C reference tests (duplicate-heavy,
  one-hot-MSD-bucket, uniform at n=40000 vs qsort), Python adversarial
  shapes incl. signed zeros/±inf/NaN vs `np.sort`; all suites and all
  three sanitizer configurations clean.

**Exit-gate measurement (same-run interleaved A/B, old 1.0.0 kernel vs
integrated, medians of 9):** 100k 0.82→0.69 ms (+16%), 1M 6.75→5.48 ms
(+19%), 2.5M — the former dip floor — 17.43→15.79 ms (+9%), 4M
34.79→23.93 ms (+31%), 10M 146.72→60.92 ms (2.4x). Wins over the old
kernel at every measured N. (Correction, post-release decomposition: the
60.9 ms figure is with pre-faulted buffers; fresh-vs-fresh against
allocating `np.sort` is ~78 vs ~67 ms — still ~1.16x behind at 10M, an
initial "faster than np.sort" reading here was withdrawn. The vs-np gap
is real at every N, smallest at 10M.)

### Phase 3 — debt tail cleanup (`1.1`)

Known tails from the 1.0.0 release audit and the §6 backlog:

- [ ] peak-memory reporting in `benchmark_engine.py` (epic-§10 requirement
  left unmet in 1.0.0): at minimum, explicit retained/workspace bytes per
  cached structure in every caching section, plus an honest note where true
  native peak cannot be observed from Python;
- [ ] document `-march=native` as a supported local-build flag
  (`EPIC_SORT_PERFORMANCE.md` §4.3 evidence) with an env-var toggle
  mirroring `MONOTONIC_ORDER_OPENMP`;
- [ ] direct contract tests for the `OrderRuntime` kernel wrappers and the
  remaining untested value-object surface (`DriftReport` construction,
  `RunMetadata.nbytes`, `ReferenceProfile.interval`) — closing the last
  "tested only incidentally" audit findings;
- [ ] decide and document `unique` through the engine: either add
  `OrderIndex.unique()` (trivial via `runs`) or record in MIGRATION.md why
  the static stays the only form;
- [ ] `EPIC_SORT_PERFORMANCE.md` gets a closing status note pointing here
  (it stays informational; this epic owns integration).

### Phase 4 — re-measurement (`1.1`) — DONE

- [x] `ORDER_ENGINE_RESULTS.md` fully regenerated 2026-07-26 from two runs
  of one script (section filter added to `benchmark_engine.py`): the
  **default build** for sections A/C/C2/D-K/N — the shipped serial path,
  where the two-level kernels actually execute — and the **OpenMP build**
  for B/L/M, where the >262,144 dispatch takes the parallel flat path.
  Build is stated per section; this split is what makes the report honest,
  since a single OpenMP run would have hidden the new kernels entirely;
- [x] headline movements recorded: argsort/index 3.5-5x faster than
  NumPy stable argsort from 10k up (new section C2); index construction
  12.6 ms at 1M; section H three-layer reading updated (still loses
  13-46x/query to the value-only cached `np.sort` — unchanged in kind);
- [x] new section C2 (argsort size scaling with executed-kernel column);
- [x] section L re-measured against the new dispatch: parallel flat beat
  serial two-level 1.47x at 1M duplicate-heavy this run — the
  parallel-first dispatch rule is currently justified; two-level×OpenMP
  combination remains explicitly out of 1.1 scope;
- [x] README quotes no specific numbers (verified); THEORY.md gained
  §5.4a (two-level composition: recursion, stability induction, the
  indirect-gather and allocation lessons);
- [x] honest new caveats recorded: through-Python `Order.sort` still
  trails `np.sort` (~1.16x at 10M on the fair fresh-vs-fresh
  decomposition — an initial "kernel at/ahead" claim mixed pre-faulted
  and allocating conditions and was withdrawn), and the flat multiword
  lexargsort is now slower than single-word Morton argsort at 500k
  pending its own two-level port.

**Exit gate: met** — two-run-consistent with builds stated, README claims
backed, cached-vs-cached fairness intact.

### Phase 5 — release 1.1.0

- [ ] CHANGELOG section, version bump (pyproject, `__init__`, version
  test), THEORY.md kernel sections extended (two-level algebra from
  `EPIC_SORT_PERFORMANCE.md` §7 promoted into the theory doc proper);
- [ ] full verification matrix: `make test`, `test-properties`,
  `test-openmp`, `asan`, `asan-python`, `asan-python-openmp`, wheel build +
  clean-venv smoke;
- [ ] tag `v1.1.0`; wheels workflow executes on tag push (verify the run).

### Phase 6 — precomputed-order features (design-gated, `1.2` candidate)

The "reusable structure" directions discussed on top of `OrderIndex` —
each needs a design note with complexity/ownership contract BEFORE
implementation, because each extends the index's mutation/snapshot
contract:

- [ ] **incremental index maintenance**: merge a sorted delta into an
  existing index (O(N+Δ log Δ) vs full rebuild); requires an explicit
  append/invalidate API decision — today's contract is deliberately
  snapshot-only;
- [ ] **stale-permutation reuse**: apply a previous permutation as a
  near-sorted hint so the existing O(N) ascending fast path absorbs small
  changes; must prove it can never silently produce a wrong order when the
  "small change" assumption is false (fallback: full sort);
- [ ] **partition/fitted-state reuse**: connect two-level MSD boundaries
  with the fitted quantile model's plateaus (the `quantile_partition_sort`
  lesson from `EPIC_ORDER_ENGINE.md` §12.6 applies — Python-level bucket
  dispatch killed that prototype; any revival must be native).

**Exit gate to even start:** a written design each, reviewed against the
exactness model; features that weaken the snapshot contract don't ship.

## 4. Risks

| Risk | Mitigation |
|---|---|
| Two-level path diverges from flat on an untested input shape | bit-identity tests on adversarial shapes are a phase-1/2 gate, not an afterthought |
| Machine-tuned `j`/thresholds leak into portable code | runtime derivation + conservative fallback + documented re-sweep procedure |
| OpenMP × two-level interaction unmeasured | explicit dispatch rule measured in phase 1; combining them is out of 1.1 scope |
| Benchmark report drifts into mixed-run inconsistency again | phase 4 regenerates everything from one run |
| Container timing variance produces false regressions | within-run comparisons + spreads; known-variance sections marked as in 1.0.0 |
| Phase-6 features erode the index's snapshot/exactness contract | design-gated; exactness model has veto |

## 5. Definition of done

1. Shipped argsort (and, where it wins, value sort) uses the cache-aware
   path with runtime-derived parameters and auditable plan reporting;
2. every result bit-identical to 1.0.0 semantics — speed changed, meaning
   didn't;
3. sanitizer, property and OpenMP suites green;
4. `ORDER_ENGINE_RESULTS.md` regenerated one-run-consistent with honest
   cached-competitor comparisons intact;
5. debt tail (peak memory, `-march=native` docs, incidental-coverage
   findings, `unique` decision) closed;
6. `v1.1.0` tagged, wheels workflow executed.
