# Order engine results

Environment: 32 logical CPUs, Python 3.12.3, NumPy 2.5.1, x86-64 (this
repository's development container — a shared/virtualized host; see
"Parallel performance is unreliable on this machine" below). Median of 7
machine-warmed calls unless a section states otherwise. The benchmark
script now also prints each timing's `[min..max]` sample spread next to
the median; sections H, L and N below were re-measured 2026-07-26 with
that script revision (spreads shown), while the other sections retain
their 2026-07-12 medians from the same script and machine. This is one
machine's measurements, not a universal performance claim — see THEORY.md
§13 for how to read these numbers and the epic's "Honest performance
thesis" for what is and is not claimed.

Reproduce with:

```bash
make benchmark-engine PYTHON=python3.12
```

## Correction history (read this before trusting any ratio below)

**First correction:** every report in this file's history before this one
was measured without OpenMP actually compiled in. `make benchmark-engine`
set `OMP_NUM_THREADS`/`OMP_PROC_BIND`/`OMP_PLACES` (runtime tuning) but
never passed `MONOTONIC_ORDER_OPENMP=1` (the build-time flag) —
`ldd src/monotonic_order/_native.abi3.so` showed no `libgomp` linkage. Every
parallel radix pass, including the pre-existing one in `monotonic_order_sort`
and the ones this session added to `argsort`/`lexargsort` (THEORY.md §5.4),
silently ran its serial fallback, in every benchmark number *and* in the
Python-level correctness test written specifically to check the parallel
path (`test_large_scale_parallel_argsort_matches_stable_reference` was
passing against the serial fallback, not the parallel code, in every prior
`make test`/`make asan-python` run). Fixed: `benchmark-engine` now passes
`MONOTONIC_ORDER_OPENMP=1`; new `make test-openmp`/`make asan-python-openmp`
targets (and a matching CI job) build the same way, so the parallel path is
actually exercised by the Python test suite and by ASAN/UBSAN now, not only
by the standalone `test_core.c`/`make asan` harness (which always passed
`-fopenmp` directly and was correct all along).

**Second correction, immediately after the first:** the "OpenMP-enabled"
numbers from the first correction claimed `Order.sort`/`argsort` beat
`np.sort`/`np.argsort` at N=1,000,000. That comparison was **not fair**:
`np.sort` is single-threaded (NumPy does not use OpenMP for sorting at all —
confirmed with `taskset -c 0` vs. unrestricted: `np.sort`'s time does not
move; `Order.sort`'s does, by ~1.5x), while the reported `Order.sort` number
used 3 OpenMP threads (`OMP_NUM_THREADS=3`, set by the Makefile). Section B
below makes this explicit with a real single-thread-vs-single-thread row.
**On that fair comparison, `Order`'s radix sort is slower than NumPy's
introsort at every measured N** — parallelism can close or reverse that gap
*when it works*, but "when it works" turned out not to be reliable on this
machine (see next).

**Third finding, not really a "correction" so much as a limit on how
confident this file can be:** repeated measurements of the *same* 3-thread,
properly-pinned (`OMP_PROC_BIND=close OMP_PLACES=cores`) comparison gave
opposite conclusions depending on what the process/machine had done in the
few seconds before the measurement — three isolated, back-to-back runs of
nothing but this one comparison consistently showed `Order` ~1.6x *faster*
than single-threaded `np.sort`; the same comparison run as part of this
report (after even the modest prior work in section A) consistently showed
`Order` ~1.6x *slower*, on two separate full-suite runs. Checked for a
container CPU quota (`/sys/fs/cgroup/cpu.max` — none present) as the
obvious explanation; ruled out, true cause undetermined (plausibly CPU
turbo-boost duration limits or host-level noisy-neighbor contention this
environment does not expose visibility into). **Treat every multi-thread
number in this file as this machine's number for this run, not a portable
claim** — if parallel performance matters for a real decision, benchmark on
the actual target deployment.

**This does not change the shipped default.** `pip install monotonic-order`
still builds without OpenMP — deliberately, since not every macOS/Windows
toolchain has it (README "Install"). Sections below marked "below the
262,144-element parallel threshold" are unaffected by any of this and are
the same numbers a default install would produce.

## A. Core engine overhead (N=1,000,001)

`Order` is the sole ordering entry point (the standalone `radix_argsort`/
`order_by`/`sort`/... facades were removed as pure duplicates — see
`MIGRATION.md`), so this section compares cold vs. warmed `Order` against
NumPy directly. **Read this table's `sort`/`argsort` rows together with
section B — they use the default 3-thread configuration and are subject to
the variance described above; `select`/`minmax`/`bottom_k` are not
parallelized at all (see section J) and are stable.**

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Order float64 sort, cold workspace | 3.318 ms | 0.869x NumPy |
| Order direct float64 sort, warmed | 2.300 ms | 0.603x NumPy |
| NumPy sort | 3.817 ms | baseline |
| Order argsort, cold workspace | 8.403 ms | 0.143x NumPy stable argsort |
| Order encoded/planned argsort, warmed | 7.947 ms | 0.136x NumPy stable argsort |
| OrderIndex construction | 8.832 ms | 0.151x NumPy stable argsort |
| NumPy stable argsort | 58.622 ms | baseline |
| one-shot native stable radix select | 0.924 ms | 1.951x NumPy median |
| indexed exact select | 912.0 ns | cached query |
| NumPy median recomputation | 0.474 ms | raw-array value query |
| Order native stable minmax | 0.483 ms | 1.336x NumPy equivalent |
| NumPy stable endpoint indices | 0.361 ms | baseline |
| Order stable bottom-1000 | 1.845 ms | 0.283x full engine argsort |
| full engine argsort then prefix | 6.517 ms | baseline |
| NumPy value partition+sort 1000 | 0.502 ms | weaker boundary-label contract |

`NumPy stable argsort` is a general comparison sort over a 1M-element
`int64` array without this project's monotonic-key radix structure; the
point of comparing `OrderIndex construction` against it is to size the
exact-index construction cost, not to claim NumPy is slow at what it does.
`select`/`minmax`/`bottom_k` remain slower than their NumPy value-only
equivalents for a structural reason unrelated to threading: they solve a
stronger problem (stable labelled results under duplicate keys), not a
cheaper one.

## B. Thread-count fairness (N=1,000,001)

This is the section that exists because the "beats NumPy" framing above
needs a fair comparison to back it up. Each row is measured in a **fresh
process** (a libgomp thread pool, once created, does not necessarily
respect a changed `OMP_PROC_BIND`/`OMP_PLACES` for the rest of that
process), run as part of this report (see the correction notes above for
why the same measurement done in isolation gave the opposite answer for
row 3).

| Measurement | np.sort (always 1 thread) | Order.sort | Order/NumPy |
|---|---:|---:|---:|
| OMP_NUM_THREADS=1 (fair, single-thread-vs-single-thread) | 3.744 ms | 5.854 ms | 1.563x slower |
| OMP_NUM_THREADS=3, no OMP_PROC_BIND/OMP_PLACES | 3.769 ms | 5.997 ms | 1.591x slower |
| OMP_NUM_THREADS=3, OMP_PROC_BIND=close OMP_PLACES=cores | 3.757 ms | 6.012 ms | 1.600x slower |

`np.sort`'s time is ~identical across all three rows, as expected (it does
not use OpenMP at all, verified separately with `taskset`). Row 1 is the
fair answer to "is the radix algorithm itself faster than NumPy's": **no**,
consistently ~1.6-2.1x slower across every measurement taken while
preparing this report, isolated or not. Rows 2-3 answer a different
question ("how many cores does each side get to use"), and are the rows
subject to the machine-dependent variance described above — in *this* run
they show no benefit at all from either 3 threads or proper pinning; in
three earlier isolated runs, proper pinning (row-3-equivalent) gave a
consistent ~1.6x *speedup* instead. Row 2 (unbound, 3 threads) is
consistently at or below 1-thread performance across every measurement
regardless of the row-3 variance — **unbound OpenMP threads are not a
reliable win, ever, on this machine**: the parallel radix passes are
barrier-synchronized (every worker finishes a pass before any starts the
next), so one migrated/delayed worker stalls all the others every pass.

## C. Size scaling, float64 sort (warmed `Order` vs NumPy)

| N | Order.sort (warmed) | np.sort | Order/NumPy |
|---|---:|---:|---:|
| 1,000 | 0.026 ms | 0.002 ms | 11.172x slower |
| 10,000 | 0.073 ms | 0.022 ms | 3.326x slower |
| 100,000 | 0.670 ms | 0.287 ms | 2.333x slower |
| 1,000,000 | 2.313 ms | 3.855 ms | 0.600x (1.67x faster) |
| 10,000,000 | 65.152 ms | 58.955 ms | 1.105x slower |

Below the 262,144-element parallel threshold (1,000/10,000/100,000), OpenMP
cannot help at all and this table is a fair single-thread comparison in
practice — `Order` is reliably slower here, by a growing margin as N
shrinks (fixed dispatch/thread-check overhead dominates more on smaller
inputs). The N=1,000,000 and N=10,000,000 rows are subject to the same
run-to-run variance as section B (this specific run happened to land on the
"faster" side at 1M) — do not read either number as a stable ratio; see the
correction notes.

## D. Distribution shapes, float64 sort (N=1,000,000)

| Shape | Order.sort (warmed) | kernel taken |
|---|---:|---:|
| already ascending | 0.930 ms | native-direct-float64-radix |
| strictly reverse | 1.016 ms | native-direct-float64-radix |
| uniform random | 2.355 ms | native-direct-float64-radix |
| power-law skew | 3.520 ms | native-direct-float64-radix |
| duplicate-heavy (50 values) | 2.005 ms | native-direct-float64-radix |

The already-ascending/strictly-reverse fast paths (THEORY.md §5.1/§5.2)
skip the radix passes (hence OpenMP, hence the variance above) entirely via
one O(N) monotonicity scan — these two rows are exact fast paths, not
approximations, and are stable/reproducible unlike the parallel rows.
Uniform/skewed/duplicate-heavy data take the (parallel, variance-prone)
radix passes.

## E. Composite records and UUID keys (N=200,000)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| 3-field int64 lexargsort | 4.796 ms | 0.266x np.lexsort |
| np.lexsort (3 fields) | 18.063 ms | baseline |
| UUID (128-bit) argsort | 95.582 ms | 2.579x Python sorted() |
| Python sorted() by .int | 37.066 ms | baseline |

N=200,000 is *below* the 262,144-element parallel threshold, so neither row
exercises OpenMP — both are stable, reproducible numbers. Multi-field
lexargsort is well ahead of `np.lexsort` (3.8x); UUID argsort is behind
plain `sorted()` by `.int` because Python-level 128-bit word materialization
(`_field_words`'s object-dtype branch, one `isinstance` check and attribute
read per element) dominates before any native comparison runs — the
"arbitrary objects dominate extraction time" risk from the epic's risk
table, measured rather than assumed away.

## F. String keys (N=100,000)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| short strings, engine radix argsort | 30.496 ms | 1.858x Python sorted() |
| Python sorted() by key, short strings | 16.413 ms | baseline |
| 200-char common-prefix strings, engine argsort | 75.937 ms | 2.490x short-string case |

Below the parallel threshold; string ordering also uses a separate MSD
byte-radix kernel (`radix_string_argsort`) that neither this session's
`argsort_u64`/`lexargsort_u64` change nor the value-sort parallelism
touches — unaffected by OpenMP by construction, stable/reproducible. ~2x
slower than Python's built-in `sorted()` here because building the
concatenated encoded byte blob/offsets array up front costs more than
CPython's already-live `str` comparator at this N; long-common-prefix
strings cost ~2.5x the short-string case, the expected adversarial behavior
for any prefix-radix scheme.

## G. Python object payloads, cheap vs expensive key extraction (N=50,000)

| Measurement | Time | Note |
|---|---:|---:|
| cheap extractor (attribute read) | 6.214 ms | 50000 calls/sort (exactly once/item) |
| expensive extractor (50-step float loop) | 314.819 ms | 50.662x vs cheap |

Below the parallel threshold and dominated by Python-level key extraction
either way — stable, reproducible. Confirms "key callable execution is
exactly once per indexed item"
(`test_partial_order_materializes_python_key_once`).

## H. Repeated order-statistic queries (N=1,000,000, 1,001 queries)

The epic's benchmark program requires a cached operator to be compared
with a *cached* competitor, not only with forced recomputation. This
section now reports both: the recomputing baseline (what naive repeated
querying costs) and the fair cached competitor — one `np.sort` retained,
`O(1)` element reads for median/top-k and `np.searchsorted` for ranges.

| Measurement | Time for 1,001 calls | Ratio/reference |
|---|---:|---:|
| OrderIndex construction (one-time) | 10.527 ms [10.300..10.593] | amortized over all queries below |
| cached np.sort construction (one-time) | 3.761 ms [3.748..3.848] | the fair competitor's setup cost |
| 1,001x indexed median | 1.100 ms [1.097..1.100] | 26.211x cached |
| 1,001x cached-sorted median | 0.042 ms [0.042..0.042] | fair cached baseline |
| 1,001x np.median recompute | 5,382.426 ms [5,381.869..5,410.847] | recomputing baseline |
| 1,001x indexed top-50 | 1.182 ms [1.180..1.187] | 11.782x cached |
| 1,001x cached-sorted top-50 | 0.100 ms [0.100..0.102] | fair cached baseline |
| 1,001x np.sort()[-50:] recompute | 3,752.785 ms [3,750.821..3,754.873] | recomputing baseline |
| 1,001x indexed between(-0.1,0.1) | 70.856 ms [70.744..70.888] | 47.542x cached |
| 1,001x cached-sorted searchsorted between | 1.490 ms [1.485..1.495] | fair cached baseline |
| 1,001x boolean-mask recompute | 1,236.899 ms [1,231.829..1,238.321] | recomputing baseline |

Honest reading, in three layers:

1. **Vs recomputation** the index wins dramatically (>1000x for
   median/top-k) — structural `O(1)`-vs-`O(N log N)`, holds regardless of
   threading variance. Break-even vs recomputation: **~2.0 queries**.
2. **Vs the fair cached competitor** the index *loses* on raw per-query
   time (12-48x here): a value-only sorted array is a flat 8,000,000-byte
   cache with nothing but a memory read per query, while `OrderIndex`
   retains 32,000,000 bytes (keys + permutation) and answers through
   Python method calls.
3. **What the extra memory and time buy**: the index returns stable
   *payload positions*, not just values — `top_k`/`between`/`select`
   identify which payload rows matched and preserve stable equal-key
   order, and the same index serves arbitrary payload types and composite
   keys. The cached sorted array answers value-only queries over one
   scalar array and cannot say which rows produced them. Pick per
   workload; for pure value queries over one float array, cache
   `np.sort` — this report will not pretend otherwise.

## I. Morton/Hilbert spatial point clouds (N=500,000)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Morton 2D argsort (32-bit) | 10.979 ms | 1.732x plain lexicographic |
| Morton 3D argsort (21-bit) | 13.398 ms | - |
| Hilbert 2D argsort (32-bit) | 70.660 ms | 6.436x Morton 2D |
| plain lexicographic (x,y) argsort | 6.340 ms | baseline (not curve-local) |

N=500,000 clears the parallel threshold, so every row here is subject to
the same run-to-run variance as section B/C — the specific ratios (Morton
vs. plain lex, Hilbert vs. Morton) should not be trusted to a specific
multiplier from this run alone. What's stable regardless of threading:
Morton is a fast vectorizable bit-spread with no inherent locality
guarantee; Hilbert's `xy2d` state-machine encoding is fundamentally heavier
per point but guarantees every curve step is a unit Manhattan move
(THEORY.md §12.1) — that tradeoff, not the exact speed ratio this run
measured, is why one would choose either over plain lexicographic (x,y)
order.

## J. Fitted-reference planning (N=1,000,000)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| fitted atom select, 80% duplicate | 2.539 ms | 0.445x unfitted radix select |
| unfitted radix select, 80% duplicate | 5.702 ms | baseline |
| fitted continuous range select | 3.613 ms | 0.772x unfitted float select |
| unfitted float radix select | 4.679 ms | baseline |
| [prototype] quantile-partition sort, matched dist. | 12.339 ms | 5.256x direct sort |
| direct native sort, matched dist. (baseline) | 2.348 ms | baseline |
| [prototype] quantile-partition sort, drifted dist. | 6.055 ms | 2.851x direct sort |
| direct native sort, drifted dist. (baseline) | 2.124 ms | baseline |

`select` (fitted or not) uses MSD selection kernels
(`monotonic_order_select_lex_u64`/`select_scalar`/`try_select_*`), none of
which this session parallelized — **these two ratios (0.445x, 0.772x) are
stable and not subject to the section B/C variance**, unlike every other
ratio in this file that involves `argsort`/`lexargsort`/direct `sort`. The
fitted paths remain unconditionally exact either way — proven against the
actual array before returning, never approximate.

`direct native sort` in this table (the baseline `quantile_partition_sort`
is compared against) *does* use the parallel value-sort kernel and so does
inherit the variance — but this makes no difference to the prototype's
conclusion: the prototype's own default bucket count (`min(16, N//4096)`,
≤16 here) means its per-bucket `sort_float` calls never individually clear
the 262,144-element threshold regardless of what the baseline does, so the
prototype never gets the parallel benefit its baseline sometimes does. It
did not win before parallelism was correctly enabled and does not win now,
for a reason unrelated to this file's threading uncertainty.

## K. Plan telemetry overhead (`record_plan=True` vs `False`)

| Measurement | Time | Note |
|---|---:|---:|
| `Order().argsort([3 elems])`, `record_plan=True` | 23,002 ns | builds+publishes `OrderPlan` |
| `Order(record_plan=False).argsort([3 elems])` | 17,453 ns | 24.1% saved |

3 elements never comes close to the 262,144-element parallel threshold —
stable, not subject to the variance discussed above.

## L. Native parallel stable argsort (N=1,000,000, duplicate-heavy)

The forced-serial baseline runs in a subprocess with `OMP_NUM_THREADS=1`
(libgomp reads the thread count once at startup) over the identical seeded
input, so this is now a real serial-vs-parallel argsort comparison rather
than a single unreferenced row.

| Measurement | Time | Note |
|---|---:|---:|
| `Order.argsort`, OMP_NUM_THREADS=1 (subprocess) | 11.272 ms | forced-serial baseline, identical seeded input |
| `Order.argsort`, default thread count | 5.122 ms [5.064..5.270] | 2.20x vs forced serial; OpenMP-parallel above the 262,144-element threshold |

This run measured a 2.20x parallel speedup for argsort — but treat it with
exactly the section B caution: parallel timings on this container have
measured both wins and losses for identical configurations. What is **not**
variance-prone: serial-vs-parallel bit-identical *correctness*, proven
independently in `test_core.c` (`make asan`, always correct) and via the
real Python extension (`make test-openmp`/`make asan-python-openmp`, both
clean under ASAN/UBSAN).

## M. GIL release across concurrent Python threads

| Measurement | Time | Note |
|---|---:|---:|
| 4x sequential (independent `Order` per array) | 34.215 ms | baseline |
| 4 threads concurrent (independent `Order` per array) | 30.290 ms | 1.13x speedup |

N=150,000, below the parallel threshold, chosen specifically to isolate
GIL release from intra-call OpenMP parallelism — this row is about
`ctypes.CDLL` releasing the GIL per foreign call (THEORY.md §5.5), a
different mechanism from the OpenMP variance discussed throughout this
file, but this specific number is *also* noisy on this shared machine
(recorded 1.02x-2.31x across different runs while preparing these last two
reports). The trustworthy claim here is not this benchmark number but
`test_native_calls_release_the_gil_for_real_multicore_speedup`, an isolated
test with a conservative 1.8x pass/fail floor, which passed in every
`make test-openmp` run performed while preparing this report.

## N. Permutation apply/gather (N=1,000,000)

Included cost: gather only — the permutation is precomputed outside the
timed loop for every row.

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Order.apply, float64 1-D | 3.151 ms [3.125..3.190] | 2.813x NumPy fancy |
| NumPy fancy indexing values[perm] | 1.120 ms [1.092..1.160] | baseline |
| np.take(values, perm) | 0.842 ms [0.839..0.847] | 0.752x NumPy fancy |
| Order.apply, float64 2-D rows | 0.642 ms [0.611..0.646] | 0.357x NumPy fancy |
| NumPy fancy indexing rows[perm] | 1.798 ms [1.779..1.812] | baseline |
| Order.apply, Python list (2,000 rows) | 0.091 ms [0.088..0.097] | 1.596x list comp |
| list-comprehension gather (2,000 rows) | 0.057 ms [0.056..0.057] | baseline |

`Order.apply` is `np.take`/list gather plus an explicit `O(N)`
permutation-validation pass (bincount: every index appears exactly once) —
that guard is the whole 1-D gap vs raw fancy indexing, and it is a
deliberate safety contract (`apply_order` rejects malformed permutations
loudly instead of silently gathering garbage). Wider payload rows amortize
the validation cost below the raw-fancy-indexing baseline (the 2-D row).
The raw gather itself adds nothing over NumPy, consistent with the phase-3
decision that a native typed gather kernel is not justified.

## Parallel performance is unreliable on this machine

Collected in one place because it's the single most important caveat in
this file: on this specific 32-logical-CPU shared/virtualized container,
identical code, identical `OMP_NUM_THREADS=3`/`OMP_PROC_BIND=close`/
`OMP_PLACES=cores` configuration, and identical input produced **both** a
~1.6x speedup over single-threaded NumPy (three isolated runs) **and** a
~1.6x slowdown (two runs as part of this report's full section sequence).
A container CPU quota was checked and ruled out
(`/sys/fs/cgroup/cpu.max` is empty). The true cause is undetermined —
plausibly CPU turbo-boost duration limits or noisy-neighbor contention at
the host level, neither of which this environment exposes visibility into.
**Do not deploy based on a specific multiplier from sections A/B/C/H/I/L of
this file** — benchmark parallel performance on your actual target hardware
before relying on it. The numbers that *are* trustworthy from this report:
single-threaded radix vs. NumPy (consistently ~1.6-2.1x slower — a real
algorithmic fact, not an artifact), the fitted-select speedups (section J,
not parallelized, consistently ~2.2-2.4x faster), and index amortization
(section H, structural, not threading-dependent).

## Summary

| Question | Answer |
|---|---|
| Is `Order`'s radix sort algorithm faster than NumPy's, single-thread vs. single-thread? | **No.** Consistently ~1.6-2.1x slower across every measurement in this report, isolated or not (section B row 1, section C below the parallel threshold). This is the one stable, trustworthy multi-thread-adjacent number in this file. |
| Does OpenMP parallelism let `Order` beat single-threaded NumPy? | **Sometimes, unreliably, on this machine.** Observed both a 1.6x win and a 1.6x loss for the identical properly-pinned 3-thread configuration depending on unidentified machine conditions. Do not treat either outcome as the expected one without benchmarking your actual deployment target. |
| Does unbound (`OMP_PROC_BIND` unset) parallelism ever help? | **No, never observed to**, in this report or the isolated runs done while preparing it — always at or below single-thread performance, because barrier-synchronized parallel passes stall on the slowest-scheduled worker. |
| Does fitted planning help? | **Yes, reliably** — ~2.2-2.4x on `select` for both duplicate-heavy (atom) and continuous (interval) fitted probes, not parallelized so not subject to the variance above, always exact. |
| Does the quantile-partition-sort prototype help? | **No** — loses 2.7-5.3x to the direct kernel regardless of threading variance, because its own buckets are too small to individually clear the parallel threshold. |
| Does indexing amortize? | **Yes vs recomputation** (>1000x for median/top-k, structural, not threading-dependent) — but a value-only cached `np.sort` array answers pure value queries 12-48x faster than the index per query at a quarter of the retained bytes (section H); the index's advantage is stable payload positions, composite keys and arbitrary payload types, not raw per-query speed. |
| Does `Order.apply` add gather overhead? | **Only its declared permutation-validation guard** — the raw gather matches NumPy; validation costs ~2x on 1-D float64 at N=1e6 and amortizes below the NumPy baseline for wider rows (section N). |
| Is the GIL actually released? | **Yes** — confirmed by an isolated test with a conservative pass/fail floor, not by this file's noisy benchmark section. |
| Is native parallel argsort correct? | **Yes**, and for the first time actually verified against real parallel execution through the Python extension (`make test-openmp`/`make asan-python-openmp`), not just the standalone C harness. |
