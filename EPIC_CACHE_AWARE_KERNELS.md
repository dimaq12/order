# Epic: Cache-aware kernels, precomputed-order features, release 1.1

**Target:** MonotonicOrder 1.1.0 (phases 1-5); phase 6 is design-gated and
may move to 1.2.0.

**Status:** planned, not started. Prototype evidence complete
(`EPIC_SORT_PERFORMANCE.md` §8, §11, §12 — reproduced, verified, honest).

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

### Phase 1 — two-level argsort kernel (`1.1`)

- [ ] port the pairs-based two-level argsort into `monotonic_order.c` as an
  internal static path of `monotonic_order_argsort_u64` (and evaluate the
  multiword `lexargsort_u64` analogue; if nontrivial, it may ship in a
  later phase with its own measurement);
- [ ] runtime `j` selection: derive from detected cache size, sweep-verify
  on this machine that the derived value lands on the measured j=16-18
  plateau; conservative fallback constant when detection fails;
- [ ] scratch capped at largest-bucket size; allocation failure falls back
  to the flat path (never an error the caller sees);
- [ ] explicit OpenMP dispatch rule per §2, measured;
- [ ] test laws: bit-identical permutation flat vs two-level on random,
  duplicate-heavy (incl. all-equal), single-bucket-concentrated, ascending,
  descending and NaN-bearing inputs; property tests extended; `make asan`,
  `make asan-python`, `make asan-python-openmp` all clean;
- [ ] `OrderPlan.kernel` reports the chosen path (`native-two-level-argsort`
  vs `native-lsd-u64`) so the choice is auditable from Python.

**Exit gate:** all suites green incl. sanitizers; measured end-to-end
`Order.argsort`/`Order.index` improvement through the real Python path (not
only the C harness); no benchmark regression at any N in section C sizes.

### Phase 2 — two-level value sort, adaptive (`1.1`)

- [ ] port the reduced-pass two-level value sort behind an adaptive
  dispatch: flat in the measured dip region, two-level elsewhere;
- [ ] bracket the 3M dip empirically on this machine (sweep 2.5M-4.5M) so
  the dispatch bounds are evidence, not guesses; document that the bounds
  are machine-specific and how to re-derive them;
- [ ] same test laws and sanitizer bar as phase 1;
- [ ] if the dip cannot be bracketed stably, ship two-level only above the
  5M-side crossover (the conservatively-proven win region) and record that
  decision honestly.

**Exit gate:** bit-identical outputs everywhere; `Order.sort` end-to-end
wins in the claimed regimes and regresses nowhere.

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

### Phase 4 — re-measurement (`1.1`)

- [ ] full `ORDER_ENGINE_RESULTS.md` regeneration on the new kernels — all
  14 sections from one run of the revised script, spreads included, so the
  report is internally consistent again (1.0.0's H/L/N refresh left mixed
  run dates, documented at the time);
- [ ] section A/C/E: expected headline movements — argsort rows improve
  ~2x+, index construction cost drops accordingly; verify section H's
  index-vs-cached-`np.sort` construction-cost gap narrows as predicted and
  update the honest three-layer reading;
- [ ] new section: argsort size scaling (the value-sort-only section C
  gains a twin), documenting the flat kernel's L3 cliff and its removal;
- [ ] parallel-argsort section L re-measured against the new dispatch rule;
- [ ] every changed number quoted in README/THEORY updated to the new run.

**Exit gate:** the report is one-run-consistent, every claim in README is
backed by a current number, and no comparison violates the cached-vs-cached
fairness rule.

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
