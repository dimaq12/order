# Epic: Close the single-thread gap to NumPy

**Target:** informational/exploratory — no version bump implied.

**Status:** Phase 1 (profiling) done. Phase 2 (theory + prototype of the
cache-aware two-level hybrid from section 6's backlog) done and the
prototype **validated with a real, substantial win — but only above a
machine-dependent size threshold**; see section 9. Not yet integrated into
`monotonic_order.c` (section 10, next step, not started).

**Primary objective:** understand *why* `Order`'s single-threaded exact
`float64` radix sort is ~1.6-2.1x slower than `np.sort` at N=1,000,000
(`ORDER_ENGINE_RESULTS.md` section B, the fair single-thread comparison),
find genuinely self-inflicted bottlenecks vs. fundamental algorithmic cost,
and — if it's cheap and safe — close some of that gap without touching
correctness or the parallel path (`THEORY.md` §5.4/§5.5) at all.

## 1. Why this is a separate epic

`ORDER_ENGINE_RESULTS.md` established two things worth separating:

1. Multi-thread (OpenMP) performance on the development container is
   unreliable — identical code measured both a win and a loss over
   NumPy depending on unidentified machine conditions. That's an
   *environment* problem, already documented, and out of scope here.
2. Single-thread performance is *consistently* ~1.6-2.1x slower than NumPy,
   reproducibly, regardless of machine noise. That's a *code* question, and
   answerable by profiling — this epic does that.

## 2. Methodology

`perf` is installed but blocked (`perf_event_paranoid=4`, no
`CAP_PERFMON`) in this environment, and changing that is a system-wide
kernel setting change out of scope for a library repo. Used manual
phase-timing instrumentation instead: a scratch copy of
`monotonic_order.c`'s serial (non-OpenMP, non-NaN) radix path in
`monotonic_order_sort`, with `clock_gettime(CLOCK_MONOTONIC)` calls bracketing
five phases:

- **prescan**: the existing NaN scan + ascending/descending detection +
  bounded-integer fast-path sampling check, all of which run before any
  radix pass;
- **encode**: converting `double` to the sortable `uint64` total-order key
  (`order_key_u64`, one pass);
- **count**: the histogram-building read pass, summed across all radix
  passes;
- **scatter**: the bucket-write pass, summed across all radix passes;
- **decode**: converting the sorted `uint64` keys back to `double`.

Compiled standalone (`gcc -O3 -DNDEBUG -std=gnu11`, matching the shipped
wheel's flags unless a variant explicitly changes them, no ASAN/UBSAN, no
OpenMP) against N=1,000,000 non-integer `float64` values with no ties
(uniform-ish jittered data — deliberately avoids every documented exact
fast path: not ascending, not descending, not NaN-containing, not
bounded-integer-valued, so it always takes the general 5-pass radix path).
Median of 9 repetitions. This instrumentation and its harness are scratch
tooling (not committed) — see "Reproducing this" below to regenerate them.

## 3. Baseline breakdown (current production constants: `RADIX_BITS=13`, 5 passes)

| Phase | Time | Share |
|---|---:|---:|
| prescan | 0.197 ms | 3.2% |
| encode | 0.50 ms | 8.2% |
| count (5 passes) | 1.38 ms | 22.6% |
| **scatter (5 passes)** | **3.65-3.73 ms** | **59-62%** |
| decode | 0.31-0.37 ms | 5-6% |
| **total** | **6.09-6.24 ms** | 100% |

**Scatter dominates, by a wide margin, and this held across every variant
tested below.** This is the well-known LSD radix sort weakness: the write
target `key_dst + key_counts[digit]` is data-dependent per element, so for
N=1,000,000 (an 8MB output array — far past L2, likely past L3 on many
consumer parts), almost every scatter write is a cache miss. `count` is
cheaper because it's read-only with the same access pattern (reads still
miss cache, but there's no write-back/ownership cost, and the CPU can
pipeline more read misses in flight than write misses).

For calibration: `np.sort` on the same data/machine measured ~3.7-4.5ms
total (`ORDER_ENGINE_RESULTS.md` section B) — **less than this
implementation's scatter phase alone.** Closing the gap requires attacking
scatter specifically; the other four phases combined (encode+decode+count+
prescan, ~41%) are not, by themselves, enough to explain the deficit even
if reduced to zero.

## 4. Tested hypotheses

### 4.1 Radix digit width (`RADIX_BITS`) — no improvement available

Swept `RADIX_BITS` ∈ {8, 10, 11, 12, 13, 16} with the matching minimum
`RADIX_PASSES` for 64-bit coverage (`RADIX_BITS × RADIX_PASSES ≥ 64`; the
two constants are coupled — an LSD pass's last iteration assumes the
remaining bit count fits the histogram array, so mismatched values corrupt
memory, confirmed by a stack-buffer-overflow crash when first tested
naively with only `RADIX_BITS` changed).

| RADIX_BITS | Passes | Histogram size | Total (median) |
|---:|---:|---:|---:|
| 8 | 8 | 2 KB | 7.59 ms |
| 10 | 7 | 8 KB | 6.66 ms |
| 11 | 6 | 16 KB | 7.71 ms |
| 12 | 6 | 32 KB | 6.87 ms |
| **13 (current)** | **5** | **64 KB** | **6.20 ms** |
| 16 | 4 | 512 KB | 7.55 ms |

**The current production value (13) is already the fastest of everything
tested, at this N.** Fewer, wider passes reduce total scatter *operations*
(N writes × passes) enough to outweigh the larger histogram no longer
fitting L1 — 13 is close to the point where histogram size (64KB, fits L2)
and pass count (5) are both reasonable. This was a real, evidence-based
check, not just trusting the existing constant — it came back negative for
this project's remaining-work backlog: **no digit-width change is
recommended.**

### 4.2 Software prefetching in the scatter loop — net negative

The standard textbook fix for radix-sort scatter locality: read the key for
an element `LOOKAHEAD` positions ahead of the current one (cheap — that
read is sequential and already cache-resident from the count pass or
hardware prefetching), compute *its* digit, and issue
`__builtin_prefetch(key_dst + key_counts[future_digit], 1, 1)` before the
current element's actual write. Implemented and swept `LOOKAHEAD` ∈ {4, 8,
16, 32, 64}:

| LOOKAHEAD | Total (median) | vs. baseline (6.09ms) |
|---:|---:|---:|
| 4 | 6.41 ms | +5.3% (worse) |
| 8 | 6.41 ms | +5.3% (worse) |
| 16 | 6.72 ms | +10.4% (worse) |
| 32 | 6.84 ms | +12.3% (worse) |
| 64 | 6.73 ms | +10.6% (worse) |

**Every lookahead distance made it worse, consistently.** Two plausible
reasons, not independently isolated: (a) the extra branch and digit
computation per iteration costs more than the prefetch saves on this
memory-bound phase; (b) `key_counts[future_digit]` is read from the *same*
histogram array the main loop is concurrently mutating
(`key_counts[digit]++`), so the prefetch adds contention on that array
rather than only helping the destination write — a same-array read of a
value that's about to change is a weaker signal than the textbook
description assumes, because by the time the loop reaches that future
element the actual offset may have moved (other elements landing in the
same bucket in between). **Not recommending this as implemented**; a
version that separates the histogram read from the mutation (e.g., snapshot
offsets before the scatter loop starts, which the current code already
effectively does since `key_counts` is only mutated during scatter — so the
prefetch address readable ahead **is** already committed once scatter
starts) might behave differently and is a candidate for a more careful
follow-up, not ruled out in principle, only as tested here.

### 4.3 `-march=native` — real, safe, low-risk win (build flag only, no code change)

| Build | Total (median) | encode | decode |
|---|---:|---:|---:|
| `-O3` (current wheel default) | 6.05 ms | 0.50 ms | 0.32 ms |
| `-O3 -march=native` | **5.41 ms (−11%)** | **0.16 ms (−69%)** | **0.10 ms (−70%)** |

`encode`/`decode` are simple, branch-free, per-element bit manipulations —
exactly what auto-vectorization is good at, and GCC clearly does vectorize
them once given a concrete target ISA (`-march=native` on this machine
resolves to something with AVX2 or better). `count`/`scatter` barely move
(both memory-bound, not compute-bound, so SIMD doesn't help the bottleneck)
— consistent with section 3's conclusion that scatter needs an algorithmic
fix, not a compiler flag.

**This is already available, deliberately not the default**:
`README.md`/`setup.py` intentionally avoid `-march=native` for the
*portable, shipped wheel* (a wheel built for one CPU's exact feature set can
`SIGILL` on another). Nothing here changes that decision — the wheel must
stay portable. What this finding *does* support: documenting
`-march=native` (or a safer floor like `-mavx2 -mfma` covering
~2013+-era x86-64) as a supported **local/source build** optimization for
users who compile for their own machine, alongside the existing
`MONOTONIC_ORDER_OPENMP=1` opt-in — this project already has a precedent
for "opt-in, not default, for portability" flags.

## 5. What this rules in / rules out

- **Ruled out as the cause:** current radix digit width (already
  near-optimal, tested against 5 alternatives).
- **Ruled out, at least as naively implemented:** software prefetching
  (made every tested variant slower).
- **Confirmed real but partial:** `-march=native` closes ~11% of the gap
  via better encode/decode vectorization, without touching the dominant
  scatter cost at all.
- **Confirmed as the actual bottleneck, not yet fixed:** scatter-phase
  cache locality, ~60% of total time, structurally inherent to
  single-pass LSD radix sort at this N. NumPy's total time (~3.7-4.5ms) is
  *less than this implementation's scatter phase alone* (~3.65-3.73ms) —
  closing the full gap requires an algorithmic change to the scatter
  strategy, not a tuning pass on the current one.

## 6. Backlog for a future profiling/optimization pass (not started)

Ordered roughly by expected effort-to-benefit, most promising first,
untested — each needs the same rigor as section 4 (implement, measure,
report honestly even if negative) before being adopted:

- [x] **Two-level (MSD-then-LSD) hybrid** — prototyped and validated,
  section 8 below. **Real win (~40-44%) above a machine-dependent size
  threshold (~8M elements here); a real loss (up to ~47% slower) below
  it.** Not yet integrated into `monotonic_order.c` — section 10 is the
  concrete next step (adaptive dispatch by N, plus the stability/exactness
  proof this needs before it can ship, per THEORY.md §11 "Test laws").
- [ ] **Buffered/burst scatter writes**: accumulate a small number of
  elements per bucket in a cache-line-sized software buffer, flush in bulk
  once full, instead of one scattered write per element — amortizes the
  cache-miss latency across a burst. Compatible with the existing single-
  pass LSD structure (smaller change than the two-level hybrid above).
- [ ] **Re-test prefetching with the histogram read/write separated more
  explicitly** (a variant of §4.2 not yet tried) — snapshot `key_counts`
  into a read-only copy for the prefetch address computation, distinct from
  the array being mutated by the actual scatter, to test whether that
  removes the contention hypothesized as the reason §4.2 lost.
  Given it needs an extra `O(buckets)` copy per pass, best not pursued if
  the two-level hybrid above lands first.
  * ⚠️Not started — no measurement exists yet either way.
- [ ] **Document `-march=native` (or a versioned floor like `-mavx2 -mfma`)
  as a supported local-build performance flag**, next to the existing
  `MONOTONIC_ORDER_OPENMP=1` opt-in in README/THEORY, backed by section 4.3's
  numbers. Lowest-effort item here: no code change, just documentation +
  maybe a `Makefile`/`setup.py` env-var toggle mirroring the existing
  OpenMP one.
- [ ] **Re-run this whole profiling pass on real `perf`** (`perf stat`
  cache-miss/branch-miss counters, `perf record`/`report` for a proper
  flame graph) on a machine/container where `perf_event_paranoid` allows it
  — would confirm or refine the "scatter = cache misses" diagnosis with
  hardware counters instead of inferring it from phase timing alone, and
  might surface a bottleneck this pass's five-phase breakdown is too coarse
  to see (e.g., branch mispredictions inside the count/scatter loops
  specifically).
- [ ] **Investigate whether NumPy's `np.sort` on this build uses a
  vectorized sort network** (recent NumPy ships AVX-512 quicksort/qsort
  variants contributed by Intel's `x86-simd-sort` for numeric dtypes) —
  if so, matching it purely by tuning the current scalar radix
  implementation may have a hard ceiling, and genuine parity might require
  either a SIMD-sort-network approach for the comparison-sort-shaped part
  of the problem, or accepting the tradeoff and leaning on this project's
  actual differentiators (stability, exact composite/indexed operations,
  fitted planning — `ORDER_ENGINE_RESULTS.md`'s summary table) rather than
  chasing raw single-array `float64` sort throughput specifically.

## 7. Theoretical foundation for the two-level hybrid: the external-memory model

Section 6's "two-level hybrid" bullet was originally a plausible-sounding
idea borrowed from radix-sort folklore. Before spending implementation
effort on it, it's worth grounding in the actual theory it's an instance
of: the **external-memory / cache-oblivious model** (Aggarwal & Vitter
1988; Frigo, Leiserson, Prokop & Ramachandran 1999). That model measures
an algorithm's cost in *block transfers* between a fast memory of size `M`
words and a slow memory, moved in blocks of `B` words — i.e., cache misses,
not instructions. Its sorting lower bound is

\[
\Omega\!\left(\frac{N}{B}\log_{M/B}\frac{N}{B}\right)
\]

block transfers, for **any** comparison-based or radix-based sort.

**The current flat LSD radix (§4.2) does not meet this bound.** Every one
of its 5 passes performs a full scatter, `key_dst[key_counts[digit]++]`,
whose destination is data-dependent across the *entire* N-element array. In
the external-memory model that costs Θ(N) transfers per pass (not Θ(N/B) —
consecutive elements essentially never land in the same block), so the
whole sort costs Θ(5N), not the optimal Θ((N/B)log_{M/B}(N/B)).

**A cache-aware recursive partition closes this gap.** Define an MSD
partition operator `ρ_j : X* → (X*)^{2^j}` (split a sequence into `2^j`
buckets by its top `j` still-undetermined bits, via one stable counting
pass — the existing algorithm, applied MSD-first instead of LSD-first).
Then the stable permutation from THEORY.md §4.2/§12 can be rewritten
recursively instead of flatly:

\[
\boxed{
\Pi_\kappa(x)=
\begin{cases}
\Pi_\kappa^{\text{LSD}}(x) & |x|\cdot w \le M \quad\text{(cache-resident: today's §4.2 algorithm, unchanged)}\\[4pt]
\biguplus_{b=0}^{2^j-1}\;\mathrm{Offset}_b\!\big(\Pi_{\kappa'}(\rho_j(x)_b)\big) & \text{otherwise (recurse)}
\end{cases}
}
\]

where `κ'` is `κ` restricted to the remaining lower bits, `Offset_b` is the
same counting-sort cumulative-offset already used throughout this codebase,
and `⊎` is ordered concatenation. **This is a wrapper, not a competing
algorithm**: the base case is the exact, already-proven-stable §4.2 kernel,
called on a smaller, cache-resident sub-problem; stability follows by the
same induction §4.2 already uses, one level higher (a stable reordering
composed with per-bucket-stable refinements is stable — the standard
radix-sort stability argument, just applied to a coarser first digit).
Choosing `2^j ≈ M/B` gives Θ((N/B)log_{M/B}(N/B)) transfers overall — the
theoretical optimum, up to constants.

## 8. Prototype: does the theory actually pay off here?

Built a scratch prototype (`two_level.c`, not committed — see "Reproducing
this" below): one stable MSD-partition pass over the top `j` bits, then the
*existing* 5-pass LSD radix run independently on each resulting bucket
(falling back to a stable insertion sort below 128 elements/bucket, after
an initial version paid a full 8192-slot histogram clear per tiny bucket
and lost badly as a result — a self-inflicted rake in the prototype itself,
caught by comparing against the flat baseline rather than assuming the fix
worked). Verified byte-for-byte against an independent stable reference
(labelled-and-`qsort`-with-index-tiebreak) at every configuration below —
**always correct**, only speed varied.

**At N=1,000,000 (this codebase's usual benchmark size): the hybrid never
wins.** Best case (`j=14`, 61 elements/bucket): 6.55ms vs. 6.09-6.24ms flat
— *slower*. Worked out why: at this N the flat algorithm's whole working
set is `2×N×8` bytes = 16MB, comfortably inside this machine's 16MB-per-core
L2 (and trivially inside the 128MB shared L3) — the "cache miss" scatter
cost measured in section 3 is real, but it's mostly **L2 or L3** hits, not
DRAM round-trips, so there isn't much locality penalty left for a
cache-aware partition to *remove*, while the partition step itself is a
pure, unavoidable added cost (~15-20% of total time). The theory's lower
bound is about block transfers to *slow* memory — on a machine with a
generously large L3, "slow" doesn't start until well past 1M elements.

**At N=10,000,000, where the flat algorithm's 160MB working set exceeds
this machine's 128MB L3: the hybrid wins by ~40-44%.**

| N | Flat (median) | Two-level (best `j`, median) | Improvement |
|---:|---:|---:|---:|
| 1,000,000 | 6.09-6.24 ms | 6.55 ms (`j=14`) | **−5% (worse)** |
| 3,000,000 | 19.6 ms | 28.8 ms (`j=17`) | **−47% (worse)** |
| 5,000,000 | 69.5 ms* | 43.0 ms (`j=17`) | +38% |
| 8,000,000 | 108.4 ms | 63.4 ms (`j=17`) | +42% |
| 10,000,000 | 139.9 ms | 78.1 ms (`j=17`) | **+44%** |

\* this specific number looks disproportionate versus the 3M/8M trend and
was not re-measured for stability (`ORDER_ENGINE_RESULTS.md` already
documents this machine having real run-to-run variance) — treat the 5M row
as lower-confidence than 3M/8M/10M, which were consistent across the `j`
sweep used to find each row's best bucket count.

At N=10,000,000, the best two-level result (78.1ms) is much closer to
`np.sort`'s ~59-66ms (`ORDER_ENGINE_RESULTS.md` section C) than the flat
kernel's 139.9ms was — **1.2-1.35x slower than NumPy, down from 2.1-2.4x.**
Not full parity, but roughly half the remaining gap closed by this one
change, exactly in the size regime (large N) where it should theoretically
matter, and confirmed empirically rather than assumed. Bucket count `j`
matters: too few buckets (`j≤6` at N=10M) under-partitions and barely beats
flat; too many (`j≥19`) re-introduces the original prototype's per-bucket
fixed-cost problem even with the insertion-sort fallback. `j≈16-17`
(bucket size ~76-152 elements) was the empirical sweet spot at N=10M — this
tracks the `2^j ≈ M/B` guidance from section 7 given this machine's L1/L2
sizes, but was found by sweeping, not derived a priori, and should be
re-swept per target machine rather than hardcoded from this one's numbers.

## 9. Recommendation

**The theory holds, is now empirically confirmed on this machine, and
crosses over from a loss to a real win somewhere between N=3M and N=5M**
(exact crossover not pinned down beyond that bracket — see the confidence
note on the 5M row above). Given the epic owner's stated bar ("меня в
принципе устраивает," parity would be "прикольно" but isn't required): this
is now worth landing, but as an **adaptive** dispatch — use the existing
flat kernel below the crossover (it already wins there, per section 8's
first two rows) and the two-level hybrid above it — not a wholesale
replacement. Concrete next step, not yet started:

- [ ] Port `two_level.c`'s logic into `monotonic_order.c` as an internal
  static function, gated by `n` above a threshold (calibrate per-build via
  `sysconf`/`/sys/devices/system/cpu/cpu0/cache/index*/size` where
  available, falling back to a conservative fixed constant — do **not**
  hardcode this machine's specific 8M-ish crossover as a portability
  assumption; THEORY.md's honest-performance-thesis precedent (§2) is to
  measure, not assume, on any given deployment target);
- [ ] Add the same test-law coverage every other kernel here has
  (THEORY.md §11): permutation validity, agreement with an independent
  stable reference, and — since this is a stability argument one level
  deeper than §4.2's — dedicated adversarial tests for duplicate-heavy data
  that lands many elements in the same MSD bucket (the case most likely to
  expose a stability bug specific to the two-level composition);
  bit-identical output between the flat and two-level code paths, both
  ASAN/UBSAN-checked, matching the standard this codebase already holds
  itself to for the OpenMP parallel path (THEORY.md §5.4);
- [ ] Re-run `ORDER_ENGINE_RESULTS.md` section C (size scaling) once
  integrated, to get real end-to-end numbers instead of this epic's
  standalone-C-harness numbers (Python/ctypes dispatch overhead is a few
  percent at these N, per `ORDER_ENGINE_RESULTS.md` section A, but should
  be measured through the real path before claiming a final ratio);
  multi-thread interaction with THEORY.md §5.4's existing OpenMP path also
  needs its own check — the two are currently orthogonal (this prototype is
  single-threaded throughout) and combining them is unexplored.
- [ ] The `-march=native` finding (§4.3) is unrelated engineering effort
  (a build flag, not an algorithm) and can land independently, whenever
  convenient, as documentation for the local/source-build path.

Multi-thread performance (`ORDER_ENGINE_RESULTS.md`) remains a separate,
larger uncertainty than anything found here — that gap (when parallelism
*does* engage favorably) is much bigger than this single-thread structural
change closes on its own, and the two haven't been combined or tested
together yet.

## 10. Reproducing this

Not committed to the repository (scratch instrumentation adds overhead and
has no place in the shipped kernel). To regenerate:

**Phase-timing harness (section 3):**

1. Copy `monotonic_order.c` to a scratch file; add
   `clock_gettime(CLOCK_MONOTONIC)`-based timers around the five phases
   inside `monotonic_order_sort`'s serial (`!has_nan`, non-OpenMP) branch,
   as described in section 2.
2. Write a small `main()` that allocates N `double`s of non-integer,
   non-monotonic, tie-free data (jittered uniform is enough — avoid every
   exact fast path so the general radix loop always runs), calls
   `monotonic_order_sort` 9 times, and reports the median of each phase's
   accumulated time alongside the total.
3. `gcc -O3 -DNDEBUG -std=gnu11 -fPIC <scratch>.c <harness>.c -lm -o
   profile_sort` (add `-march=native` or swap `RADIX_BITS`/`RADIX_PASSES`
   for the variants in section 4).

**Two-level prototype (section 8):**

1. Implement `ρ_j` as one stable counting-sort pass keyed on the top `j`
   bits of `order_key_u64`, writing into a bucket-grouped output array
   (same technique as the existing scatter, just MSD instead of LSD).
2. For each bucket `[offsets[b], offsets[b+1])`, either run the existing
   5-pass LSD radix scoped to that sub-range, or (below ~128 elements, to
   avoid paying a full `RADIX_SIZE`-slot histogram clear on a handful of
   elements) a stable insertion sort.
3. Decode back to `double`. Verify against an independent stable reference
   (labelled values sorted by `qsort` with the original index as an
   explicit tiebreaker) before trusting any timing number.
4. Sweep `j` and `N` independently — the optimal `j` and the crossover `N`
   are both machine-cache-size-dependent, not universal constants; do not
   port this epic's specific `j`/`N` numbers to a different machine without
   re-sweeping.
