# Order engine results

Environment: 32 logical CPUs, Python 3.12.3, NumPy 2.5.1, x86-64 (this
repository's development container — a shared/virtualized host; see
"Parallel performance is unreliable on this machine" below). Median of 7
machine-warmed calls with the `[min..max]` sample spread unless a section
states otherwise. Measured 2026-07-26 on the 1.1.0 cache-aware kernels
(`EPIC_CACHE_AWARE_KERNELS.md`), in **two runs of one script**
(`benchmark_engine.py`, section filter):

- sections A, C, C2, D-K, N: the **default build** (no OpenMP) — exactly
  what `pip install monotonic-order` ships, where the serial two-level
  kernels handle every input above 32,768 elements;
- sections B, L, M: the **OpenMP build** (`MONOTONIC_ORDER_OPENMP=1`,
  `OMP_NUM_THREADS=3`, pinned), where inputs above 262,144 elements take
  the parallel flat path instead (the dispatch rule in `monotonic_order.c`).

This is one machine's measurements, not a universal performance claim —
see THEORY.md §13 for how to read these numbers and the epic's "Honest
performance thesis" for what is and is not claimed. The correction
history from the 1.0.0 report (OpenMP silently disabled in early runs;
unfair thread-count comparisons; container variance) is preserved in git
history and its lessons are baked into the section notes below.

## A. Core engine overhead (N=1,000,001, default build)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Order float64 sort, cold workspace | 8.258 ms [7.969..8.713] | 2.326x NumPy |
| Order direct float64 sort, warmed | 6.064 ms [6.012..6.239] | 1.708x NumPy |
| NumPy sort | 3.550 ms [3.536..3.733] | baseline |
| Order argsort, cold workspace | 14.239 ms [14.042..14.469] | 0.252x NumPy stable argsort |
| Order encoded/planned argsort, warmed | 13.601 ms [13.407..13.857] | 0.241x NumPy stable argsort |
| OrderIndex construction | 15.295 ms [15.121..15.622] | 0.271x NumPy stable argsort |
| NumPy stable argsort | 56.408 ms [56.016..56.483] | baseline |
| one-shot native stable radix select | 0.960 ms [0.924..1.117] | 2.139x NumPy median |
| indexed exact select | 862.0 ns | cached query |
| NumPy median recomputation | 0.449 ms [0.440..0.507] | raw-array value query |
| Order native stable minmax | 0.454 ms [0.452..0.486] | 1.358x NumPy equivalent |
| NumPy stable endpoint indices | 0.334 ms [0.333..0.340] | baseline |
| Order stable bottom-1000 | 1.970 ms [1.947..2.163] | 0.173x full engine argsort |
| full engine argsort then prefix | 11.398 ms [11.086..12.023] | baseline |
| NumPy value partition+sort 1000 | 0.474 ms [0.464..0.610] | weaker boundary-label contract |

Retained state: OrderIndex 16,000,016 bytes; engine workspace high-water
16,000,016 bytes (grow-only pools). True native transient peak
(per-bucket scratch, bucket tables) is not observable from Python and is
bounded by the workspace figure plus O(2^j) tables.

Reading: stable **argsort/index construction is now ~4x faster than
NumPy's stable argsort** in the shipped default build (two-level kernel,
`native-two-level-argsort` in the executed plan). The value-sort rows are
honest the other way: 1.7x slower than `np.sort` at this N through the
Python path. `select`/`minmax`/`bottom_k` solve stronger labelled
problems than their value-only NumPy comparators (see the 1.0.0 notes,
unchanged).

## B. Thread-count fairness (N=1,000,001, OpenMP build)

Each row is a fresh process (a libgomp thread pool does not necessarily
respect `OMP_PROC_BIND`/`OMP_PLACES` changed mid-process).

| Measurement | np.sort (always 1 thread) | Order.sort | Order/NumPy |
|---|---:|---:|---:|
| OMP_NUM_THREADS=1 (fair, single-thread-vs-single-thread) | 3.767 ms | 5.707 ms | 1.515x slower |
| OMP_NUM_THREADS=3, no OMP_PROC_BIND/OMP_PLACES | 3.801 ms | 5.989 ms | 1.576x slower |
| OMP_NUM_THREADS=3, OMP_PROC_BIND=close OMP_PLACES=cores | 3.767 ms | 6.067 ms | 1.611x slower |

Row 1's serial path is now the two-level kernel — the fair single-thread
gap at 1M has narrowed from the 1.0.0 report's ~1.6-2.1x to ~1.5x, but it
has **not** closed: `np.sort`'s introsort still wins at this size. Rows
2-3 again show no parallel benefit in this run — same caution as the
1.0.0 report: this container has produced both parallel wins and losses
for identical pinned configurations.

## C. Size scaling, float64 sort (default build, through the Python path)

| N | Order.sort (warmed) | np.sort | Order/NumPy |
|---|---:|---:|---:|
| 1,000 | 0.024 ms [0.024..0.031] | 0.002 ms [0.002..0.003] | 12.053x slower |
| 10,000 | 0.073 ms [0.073..0.076] | 0.020 ms [0.020..0.021] | 3.654x slower |
| 100,000 | 0.733 ms [0.730..0.737] | 0.259 ms [0.255..0.437] | 2.827x slower |
| 1,000,000 | 6.353 ms [6.187..6.718] | 3.590 ms [3.561..3.731] | 1.770x slower |
| 10,000,000 | 84.219 ms [83.718..84.504] | 67.021 ms [66.230..67.213] | 1.257x slower |

Two readings, both true:

1. Through the Python path, `Order.sort` remains behind `np.sort` at
   every size, by a shrinking margin (12x at 1k, 1.26x at 10M).
2. At the **raw kernel** level the 10M story: a same-run interleaved A/B
   of `monotonic_order_sort` old-vs-new measured 146.7 → 60.9 ms (2.4x)
   with pre-faulted buffers. The fair fresh-vs-fresh comparison (each
   side allocating its result array, as real calls do) is ~78 ms vs
   `np.sort`'s ~67 ms — still ~1.16x behind, not ahead; result-array
   page faults cost ~13 ms either way and the residual Python overhead
   is ~5 ms. (A prior revision of this note compared the pre-faulted
   kernel against allocating `np.sort` and overclaimed — withdrawn.)

## C2. Size scaling, int64 stable argsort (default build)

| N | Order.argsort (warmed) | np.argsort stable | Order/NumPy | kernel |
|---|---:|---:|---:|---:|
| 1,000 | 0.028 ms [0.027..0.037] | 0.006 ms [0.006..0.014] | 4.392x slower | native-lsd-u64 |
| 10,000 | 0.092 ms [0.091..0.094] | 0.324 ms [0.316..0.333] | **3.5x faster** | native-lsd-u64 |
| 100,000 | 0.891 ms [0.877..0.904] | 4.418 ms [4.383..4.586] | **5.0x faster** | native-two-level-argsort |
| 1,000,000 | 13.432 ms [13.166..14.071] | 56.532 ms [56.444..57.044] | **4.2x faster** | native-two-level-argsort |
| 10,000,000 | 216.484 ms [215.366..220.593] | 831.200 ms [809.341..835.217] | **3.8x faster** | native-two-level-argsort |

The library's headline path (it also builds every `OrderIndex`): stable
argsort beats NumPy's stable mergesort argsort by 3.5-5x from 10k up.
Standalone-kernel A/B against the 1.0.0 flat kernel: 14.85 → 5.99 ms at
1M and 581 → 85 ms at 10M on duplicate-heavy keys (2.5x and 6.8x); the
two-level kernel additionally removed the flat argsort's per-pass
indirect key gather (THEORY.md §5.4a).

## D. Distribution shapes, float64 sort (N=1,000,000, default build)

| Shape | Order.sort (warmed) | kernel taken |
|---|---:|---:|
| already ascending | 0.924 ms [0.910..1.039] | native-direct-float64-radix |
| strictly reverse | 0.860 ms [0.841..0.885] | native-direct-float64-radix |
| uniform random | 6.022 ms [5.909..6.235] | native-direct-float64-radix |
| power-law skew | 6.272 ms [6.211..6.325] | native-direct-float64-radix |
| duplicate-heavy (50 values) | 1.904 ms [1.901..1.956] | native-direct-float64-radix |

The ascending/reverse fast paths and the bounded-integer counting path
are unchanged and stable. Naming caveat: the *plan* label for float sort
does not yet distinguish the flat, counting and two-level dispatch
branches (they are data/size-dependent inside one native call); the
argsort plan label does (section C2). Uniform/skewed rows above execute
the two-level path internally at this N.

## E. Composite records and UUID keys (N=200,000, default build)

Re-measured after the multiword two-level port landed (same day, a
noisier machine window — absolute times across the whole section ran
~15-20% above the morning run, so trust the within-table ratios):

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| 3-field int64 lexargsort (two-level) | 6.661 ms [6.409..7.126] | 0.307x np.lexsort |
| np.lexsort (3 fields) | 21.715 ms [21.102..21.764] | baseline |
| UUID (128-bit) argsort | 89.594 ms [89.464..90.880] | 2.451x Python sorted() |
| Python sorted() by .int | 36.548 ms [36.272..42.207] | baseline |

The trustworthy kernel-level signal is the same-process interleaved A/B
of the flat vs two-level lexargsort entries on identical data:
**1.58x** on this exact shape (3 low-cardinality int64 fields, 200k),
**1.62x** on 2-word float64 coordinates at 500k, and **0.97x** (a 3%
loss, accepted) on the worst case measured — 2 full-range int64 words at
1M, where uniform top bits spread the partition into tiny buckets. UUID
argsort is unchanged: Python-level 128-bit materialization dominates.

## F. String keys (N=100,000, default build)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| short strings, engine radix argsort | 30.717 ms [30.282..32.153] | 2.009x Python sorted() |
| Python sorted() by key, short strings | 15.289 ms [15.221..15.301] | baseline |
| 200-char common-prefix strings, engine argsort | 79.887 ms [78.607..81.719] | 2.601x short-string case |

Unchanged conclusions from 1.0.0: the byte-blob materialization cost
dominates at this N and the MSD byte kernel is untouched by this cycle.

## G. Python object payloads, cheap vs expensive key extraction (N=50,000)

| Measurement | Time | Note |
|---|---:|---:|
| cheap extractor (attribute read) | 6.101 ms [6.001..6.607] | 50000 calls/sort (exactly once/item) |
| expensive extractor (50-step float loop) | 311.097 ms [300.961..312.556] | 50.993x vs cheap |

Extraction dominates as designed; key callables run exactly once per
item (tested).

## H. Repeated order-statistic queries (N=1,000,000, 1,001 queries, default build)

| Measurement | Time for 1,001 calls | Ratio/reference |
|---|---:|---:|
| OrderIndex construction (one-time) | 12.645 ms [12.195..13.322] | amortized over all queries below |
| cached np.sort construction (one-time) | 3.657 ms [3.615..3.808] | the fair competitor's setup cost |
| 1,001x indexed median | 1.072 ms [1.071..1.078] | 27.948x cached |
| 1,001x cached-sorted median | 0.038 ms [0.038..0.040] | fair cached baseline |
| 1,001x np.median recompute | 6,758.056 ms [6,734.972..6,793.880] | recomputing baseline |
| 1,001x indexed top-50 | 1.136 ms [1.134..1.137] | 12.676x cached |
| 1,001x cached-sorted top-50 | 0.090 ms [0.089..0.091] | fair cached baseline |
| 1,001x np.sort()[-50:] recompute | 3,527.852 ms [3,526.365..3,539.837] | recomputing baseline |
| 1,001x indexed between(-0.1,0.1) | 64.014 ms [63.987..64.024] | 46.071x cached |
| 1,001x cached-sorted searchsorted between | 1.389 ms [1.381..1.390] | fair cached baseline |
| 1,001x boolean-mask recompute | 1,121.609 ms [1,120.982..1,123.881] | recomputing baseline |

Break-even vs recomputation: ~1.9 queries. Retained state: OrderIndex
32,000,000 bytes vs cached sorted array 8,000,000 bytes.

The three-layer honest reading from 1.0.0 stands unchanged: the index
wins structurally (>1000x) against recomputation, *loses* 13-46x per
query to a value-only cached `np.sort` array, and what the extra memory
and time buy is stable payload positions, composite keys and arbitrary
payload types. For pure value queries over one float array, cache
`np.sort`.

## I. Morton/Hilbert spatial point clouds (N=500,000, default build)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Morton 2D argsort (32-bit) | 15.485 ms [15.445..17.001] | 1.401x plain lexicographic |
| Morton 3D argsort (21-bit) | 20.906 ms [20.874..22.125] | - |
| Hilbert 2D argsort (32-bit) | 74.109 ms [73.992..74.268] | 4.786x Morton 2D |
| plain lexicographic (x,y) argsort | 11.052 ms [11.046..11.756] | baseline (not curve-local) |

(Re-measured after the multiword two-level port, same noisy-window
caveat as section E.) The brief inversion where Morton outran the plain
lexicographic baseline is resolved: with the two-word lexicographic path
on the two-level kernel the baseline is back in front (Morton at its
usual ~1.4x premium for curve locality).

## J. Fitted-reference planning (N=1,000,000, default build)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| fitted atom select, 80% duplicate | 2.339 ms [2.316..2.390] | 0.430x unfitted radix select |
| unfitted radix select, 80% duplicate | 5.442 ms [5.419..5.465] | baseline |
| fitted continuous range select | 3.470 ms [3.454..3.481] | 0.725x unfitted float select |
| unfitted float radix select | 4.784 ms [4.749..5.120] | baseline |
| [prototype] quantile-partition sort, matched dist. | 12.964 ms [12.736..13.117] | 2.071x direct sort |
| direct native sort, matched dist. (baseline) | 6.261 ms [6.177..6.265] | baseline |
| [prototype] quantile-partition sort, drifted dist. | 12.293 ms [12.235..12.558] | 1.927x direct sort |
| direct native sort, drifted dist. (baseline) | 6.379 ms [6.357..6.438] | baseline |

Fitted planning still delivers reliably (2.3x on duplicate-heavy atom
select, 1.4x on continuous range select), and the quantile-partition
prototype still loses to the direct kernel — now ~2x rather than the
recorded 2.8-7.3x, since its Python-level bucket dispatch overhead is
unchanged while it competes against the same improved direct kernel it
delegates to. The honest negative result stands.

## K. Plan telemetry overhead (`record_plan=True` vs `False`)

| Measurement | Time | Note |
|---|---:|---:|
| Order().argsort([3 elems]), record_plan=True | 22,612 ns | builds+publishes OrderPlan |
| Order(record_plan=False).argsort([3 elems]) | 17,272 ns | 23.6% saved |

## L. Native parallel stable argsort (N=1,000,000, duplicate-heavy, OpenMP build)

| Measurement | Time | Note |
|---|---:|---:|
| Order.argsort, OMP_NUM_THREADS=1 (subprocess) | 6.891 ms | forced-serial baseline (two-level kernel), identical seeded input |
| Order.argsort, default thread count | 4.694 ms [4.648..4.862] | 1.47x vs forced serial; OpenMP-parallel flat path above 262,144 elements |

This is now a genuinely interesting dispatch comparison: the forced-serial
row runs the *two-level* kernel, the default row the *parallel flat*
kernel, and at this N/shape the 3-thread parallel flat still wins (1.47x)
— which is why the dispatch keeps parallel first in OpenMP builds. The
combination (two-level per-worker) remains unexplored and out of 1.1
scope. Same run-to-run caution as section B; bit-identical correctness of
all paths is proven independently of timing.

## M. GIL release across concurrent Python threads (OpenMP build)

| Measurement | Time | Note |
|---|---:|---:|
| 4x sequential (independent Order per array) | 20.689 ms | baseline |
| 4 threads concurrent (independent Order per array) | 18.459 ms | 1.12x speedup |

Below the parallel threshold by construction; the trustworthy claim
remains the isolated GIL-release test with its conservative floor, not
this noisy number (recorded 1.02x-2.31x across historical runs).

## N. Permutation apply/gather (N=1,000,000, default build)

| Measurement | Time | Ratio/reference |
|---|---:|---:|
| Order.apply, float64 1-D | 4.559 ms [4.355..4.610] | 4.326x NumPy fancy |
| NumPy fancy indexing values[perm] | 1.054 ms [1.029..1.142] | baseline |
| np.take(values, perm) | 1.083 ms [0.974..1.194] | 1.028x NumPy fancy |
| Order.apply, float64 2-D rows | 0.640 ms [0.601..0.650] | 0.393x NumPy fancy |
| NumPy fancy indexing rows[perm] | 1.629 ms [1.624..1.661] | baseline |
| Order.apply, Python list (2,000 rows) | 0.087 ms [0.086..0.089] | 1.600x list comp |
| list-comprehension gather (2,000 rows) | 0.054 ms [0.054..0.054] | baseline |

`Order.apply` is `np.take`/list gather plus the explicit O(N)
permutation-validation guard (bincount: every index exactly once) — that
guard is the whole 1-D gap, amortized below the NumPy baseline for wider
rows. Unchanged conclusion.

## Parallel performance is unreliable on this machine

Carried forward verbatim in substance from the 1.0.0 report, because it
still applies: this shared/virtualized 32-CPU container has produced
both ~1.6x wins and ~1.6x losses for identical pinned OpenMP
configurations across runs (CPU quota checked and ruled out; true cause
undetermined). Do not deploy on any specific parallel multiplier from
sections B/L/M — benchmark on the actual target. The numbers that are
reproducible across runs on this machine: the serial two-level kernel
wins over the 1.0.0 flat kernels at every N ≥ ~50k (both kernels, both
key shapes tested), fitted-select speedups (section J), and index
amortization structure (section H).

## Summary

| Question | Answer |
|---|---|
| Is stable argsort faster than NumPy's stable argsort? | **Yes, 3.5-5x from 10k up** in the shipped default build (section C2) — the two-level kernel widened an existing win. This is the library's headline path: it also builds every `OrderIndex`. |
| Is `Order.sort` faster than `np.sort`? | **No** — 1.16-1.8x behind from 1M to 10M (section C), though the margin shrank substantially vs 1.0.0's 2.2x at 10M. Post-release decomposition: at 10M the kernel with pre-faulted buffers measures 60-65 ms, but the honest fresh-result-vs-fresh-result comparison (both sides allocate their output, as real calls do) is ~78 ms vs `np.sort`'s ~67 ms — an earlier note here claiming the raw kernel was "at/ahead" mixed those two conditions and is withdrawn. |
| Did the two-level kernels change any result? | **No** — bit-identical to the flat kernels by construction and by test (adversarial shapes, ASAN/UBSAN, C and Python suites). Speed only. |
| Does OpenMP parallelism beat the serial two-level kernel? | **At 1M duplicate-heavy argsort, yes (1.47x, section L) in this run** — hence parallel-first dispatch in OpenMP builds. With the standing caveat that parallel timings on this machine are not reproducible run to run (section B history). |
| Does fitted planning help? | **Yes, reliably** — 2.3x (atom) / 1.4x (interval) on select, not parallel, always exact (section J). |
| Does the quantile-partition-sort prototype help? | **Still no** (~2x behind the direct kernel it delegates to; section J). |
| Does indexing amortize? | **Yes vs recomputation** (>1000x, break-even ~2 queries); **no vs a value-only cached `np.sort`** on raw per-query time (13-46x behind) — the index buys stable payload positions, composite keys, arbitrary payloads (section H). |
| Does `Order.apply` add gather overhead? | Only its declared permutation-validation guard (section N). |
| What regressed? | Nothing in results. The transient Morton-vs-lexargsort inversion recorded on release day was resolved the same day by the multiword two-level port (section I); the port's one measured downside is a 3% loss on 2 full-range int64 words at 1M (section E note), against 1.6x wins on the common composite shapes. |
