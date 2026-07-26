# MonotonicOrder: Mathematical Specification

This document defines the operator system implemented by `monotonic-order`,
separates its exact and approximate parts, and records its algebraic, numerical
and information-theoretic contracts.

The package exposes one compositional runtime engine, `Order`, with two
mathematical components:

1. a compact projection of an empirical distribution onto `K+1` quantile
   knots and a small set of exact statistics;
2. an exact stable order operator over values with a declared monotonic codec.

The composition is

\[
\operatorname{Order}
=\operatorname{Gather}\circ\Pi\circ\operatorname{Plan}\circ\kappa,
\]

where `kappa` maps semantic values to monotonic key words, `Plan` chooses an
exact execution path, `Pi` constructs a stable permutation, and `Gather`
applies it to a payload. A fitted distribution may inform `Plan`; it never
defines correctness. The same engine can also materialize an `OrderIndex` for
exact repeated queries over one dataset snapshot.

## 1. Domain and notation

Let

\[
x=(x_0,\ldots,x_{N-1})\in\mathbb R^N
\]

be a finite training sample. Training currently requires every value to be a
finite `float64`. Write its nondecreasing order statistics as

\[
x_{(0)}\le x_{(1)}\le\cdots\le x_{(N-1)}.
\]

The empirical probability measure is

\[
\mu_N=\frac1N\sum_{i=0}^{N-1}\delta_{x_i}.
\]

For a probability `q in [0,1]`, the implementation uses the linear sample
quantile convention

\[
p=q(N-1),\qquad
\ell=\lfloor p\rfloor,\qquad
h=\min(\ell+1,N-1),
\]

\[
Q_N(q)=x_{(\ell)}+(p-\ell)(x_{(h)}-x_{(\ell)}).
\]

This is NumPy's default linear quantile convention.

## 2. Compact distribution operator

Choose an integer resolution `K >= 2`. Define uniform probability nodes

\[
u_j=\frac jK,\qquad j=0,\ldots,K,
\]

and quantile knots

\[
q_j=Q_N(u_j).
\]

The fitted MonotonicOrder projection is

\[
\boxed{
\mathcal P_K(\mu_N)
=\left(
N,K,(q_0,\ldots,q_K),Q_N(1/4),Q_N(1/2),Q_N(3/4),\operatorname{MAD}
\right).
}
\]

Here

\[
\operatorname{MAD}
=Q_{|x-Q_N(1/2)|}(1/2).
\]

The original sample and its full sorted copy are destroyed after construction.
Only this projected state remains.

### 2.1 Stored exact functionals

The following values are exact for the supplied finite training sample under
the quantile convention above:

\[
\min x,\quad \max x,\quad Q_1,\quad Q_2,\quad Q_3,\quad
\operatorname{IQR}=Q_3-Q_1,\quad \operatorname{MAD}.
\]

They are exact because they are computed from the temporary fully ordered
sample during fitting and stored explicitly. Reading them later is `O(1)`.

This is precomputation, not a claim that the mathematical statistic itself can
be obtained from an arbitrary new array in constant time.

### 2.2 Approximate quantile operator

For an arbitrary `u in [0,1]`, let

\[
t=Ku,\qquad j=\min(\lfloor t\rfloor,K-1),\qquad \alpha=t-j.
\]

The fitted quantile is the piecewise-linear interpolant

\[
\boxed{
\widehat Q_K(u)=(1-\alpha)q_j+\alpha q_{j+1}.
}
\]

At every stored probability node it is exact:

\[
\widehat Q_K(j/K)=Q_N(j/K).
\]

Between knots it is an approximation to the full empirical quantile curve.

### 2.3 Approximate rank operator

For a query value `y`, locate the largest knot index `j` satisfying

\[
q_j\le y,
\]

clamped to a valid interval. If `q_{j+1}>q_j`, define

\[
\boxed{
\widehat F_K(y)
=\frac jK+rac1K\frac{y-q_j}{q_{j+1}-q_j}.
}
\]

The endpoints are fixed as

\[
\widehat F_K(y)=0\quad(y\le q_0),
\qquad
\widehat F_K(y)=1\quad(y\ge q_K).
\]

If neighboring knots coincide, the implementation returns the lower
probability coordinate for that selected flat interval. Thus `rank()` is a
monotone **distribution coordinate**, not an exact count of training elements.

For strictly increasing knots, both the fitted coordinate and the generalized
inverse of the full quantile curve lie inside the same probability cell, so
the knot discretization contributes at most

\[
\frac1K
\]

of normalized rank uncertainty, up to the chosen finite-sample endpoint/rank
convention. For empirical atoms and repeated values, a point has a rank
interval whose width equals its atom mass; that width can exceed `1/K`.
Consequently no unconditional `1/K` point-rank bound is claimed for arbitrary
tie-heavy distributions.

## 3. Storage and fitting complexity

The persistent C state contains a fixed header and `K+1` doubles:

\[
\boxed{M_{\rm model}=\Theta(K),}
\]

independent of training size `N`. With `K=256` the measured state is 2,128
bytes.

A fitted runtime `Order` currently mirrors those `K+1` knots in a read-only
Python `ReferenceProfile` so the planner can inspect probability plateaus.
This adds another `8(K+1)` bytes plus a small header and remains `Theta(K)`.

Construction currently uses comparison sorting:

\[
T_{\rm fit}=O(N\log N),\qquad
M_{\rm temporary}=O(N).
\]

The temporary array is released before construction returns. Scalar reads are
`O(1)`, approximate quantiles are `O(1)`, and scalar ranks use binary search
over knots:

\[
T_{\rm rank}=O(\log K).
\]

For `M` rank queries the current implementation costs `O(M log K)`.

## 4. Exact IEEE-754 order operator

Let `b(x)` be the 64-bit payload of a `float64`. For every non-NaN value define
the unsigned order key

\[
\tau(x)=
\begin{cases}
\neg b(x),&\text{if the sign bit is 1},\\
b(x)\oplus 2^{63},&\text{if the sign bit is 0}.
\end{cases}
\]

All NaNs are assigned the maximal key

\[
\tau(\operatorname{NaN})=2^{64}-1.
\]

For ordinary non-NaN values,

\[
\boxed{x<y\iff\tau(x)<\tau(y).}
\]

The transform reverses the negative IEEE bit region and moves the positive
region above it. Its resulting order is

```text
-infinity < negative finite < -0 < +0 < positive finite < +infinity < NaNs.
```

Signed zeros therefore occupy distinct total-order positions. All NaNs share
one ordering key and are placed last.

### 4.1 The sorting operator

For an input sequence `a in F64^N`, define

\[
\boxed{
\mathcal S_N(a)=\tau^{-1}\!\left(
\operatorname{stable\_sort}(\tau(a_0),\ldots,\tau(a_{N-1}))
\right).
}
\]

For NaNs the implementation moves the original floating payloads instead of
inverting the common maximal key. Stability therefore preserves the original
relative order and payloads of NaN values.

Stability means that elements with equal order keys preserve their input
order. `-0` and `+0` have different keys, so their mutual ordering is defined
by the total order rather than by equality under ordinary floating comparison.

### 4.2 Radix factorization

The key is factored into five least-significant radix digits:

\[
64=13+13+13+13+12.
\]

The first four passes use `2^13=8192` buckets and the final pass uses `2^12`
buckets. Every pass is a stable counting scatter. The standard LSD-radix
induction gives:

- after pass one, values are ordered by the lowest digit;
- after pass `r`, values are ordered by the lowest `r` digits;
- stability preserves the already established lower-digit order inside every
  new higher-digit bucket;
- after five passes, values are ordered by the complete 64-bit key.

Therefore the output is exact under the declared total-order policy.

### 4.3 Complexity

Because the number of digits and bucket count are constants for `float64`,

\[
\boxed{T_{\rm sort}=\Theta(N),}
\]

with approximately five histogram passes and five scatter passes after key
conversion. Out-of-place Python sorting allocates:

\[
M_{\rm output+workspace}=16N\ \text{bytes},
\]

excluding the input and small fixed histograms.

The asymptotic statement does not guarantee a speed win for every `N`.
Allocation, memory bandwidth, OpenMP startup and NumPy's optimized kernels
matter. Current measurements show NumPy faster around `N=100,000`, while this
implementation wins on the tested machine for general arrays around one
million elements and above.

## 5. Exact fast paths

Before radix execution, the implementation tests several exact cases.

### 5.1 Already ordered input

If keys are nondecreasing, the output is a direct copy:

\[
T=\Theta(N).
\]

### 5.2 Strict reverse order

If keys are nonincreasing and all keys are distinct, reversing the sequence is
the exact sorted output. The distinctness condition prevents reversal from
breaking stability inside equal-key groups.

### 5.3 Bounded integer-valued floats

If every value is an exactly represented integer, no value is negative zero,
and

\[
\max a-\min a\le65535,
\]

counting sort is used:

\[
T=O(N+R),\qquad M=O(R),\qquad R\le65536.
\]

The full array is validated before this path is accepted, so sampling is only
an early rejection optimization and cannot make the result inexact.

### 5.4 Parallel stable radix

With OpenMP enabled and a sufficiently large non-NaN input, every worker owns
a contiguous source slice and private histogram. Global bucket offsets are
assigned in worker order. Since worker slices follow source order, equal keys
from an earlier slice are written before equal keys from a later slice. This
preserves global stability.

OpenMP changes execution strategy, not the mathematical output.

The same per-thread-histogram technique now also drives the *index*-producing
kernels `monotonic_order_argsort_u64`/`monotonic_order_lexargsort_u64` above
their own size threshold (`radix_parallel_threads`, 262,144 elements),
extending a scheme that previously only accelerated the direct *value* sort.
Each worker's histogram pass counts digit occurrences over `keys[src[i]]` for
its slice of the *index* array (not the raw keys directly, since indices may
already be partially permuted by an earlier pass); the same worker-ordered
prefix sum preserves stability identically to the single-threaded case.
Bit-for-bit agreement with an independent stable reference is checked for
both the direct-value and index-producing parallel paths (`test_core.c`,
ASAN/UBSAN-checked, and
`tests/test_package.py::test_large_scale_parallel_argsort_matches_stable_reference`).
*Correctness* of the parallel path is therefore established independent of
hardware; *speed* is not — `ORDER_ENGINE_RESULTS.md` ("Parallel performance
is unreliable on this machine") records the same properly-pinned
configuration producing both a ~1.6x speedup and a ~1.6x slowdown over
single-threaded NumPy across different runs on one shared development
container, root cause undetermined. Do not treat any specific parallel
speedup multiplier in this repository's documentation as a portable
guarantee; the stable/reproducible finding is that unbound OpenMP threads
(no `OMP_PROC_BIND`/`OMP_PLACES`) are never an improvement, because the
barrier-synchronized passes above stall on whichever worker the OS schedules
last each pass.

### 5.4a Cache-aware two-level composition

The flat LSD factorization of §4.2 performs, in every pass, a scatter whose
destination is data-dependent across the whole `N`-element array. In the
external-memory model (fast memory `M`, block size `B`) that costs `Θ(N)`
block transfers per pass — not the optimal
`Θ((N/B)·log_{M/B}(N/B))` — because consecutive writes essentially never
share a block. The shipped kernels therefore rewrite the stable permutation
recursively rather than flatly:

```text
Pi(x) = Pi_LSD(x)                                      if |x|·w <= M   (cache-resident base case)
Pi(x) = ⊎_b Offset_b( Pi'(rho_j(x)_b) )               otherwise
```

where `rho_j` is one stable MSD counting partition over the top `j`
still-undetermined bits, `Pi'` is the same operator restricted to the
remaining low bits (the *reduced* refinement — the top `j` bits are equal
within a bucket by construction, so re-scanning them orders nothing), and
`⊎` is ordered concatenation with the usual counting-sort offsets. One
level of recursion suffices at the sizes this library targets; buckets
below a small cutoff use a stable insertion sort instead of paying a full
histogram clear.

**Stability** follows by the same induction as §4.2 one level higher: a
stable coarse partition composed with per-bucket-stable refinements is
stable. **Exactness** is untouched — the composition is a wrapper around
the proven base kernel, and the dispatch between flat and two-level paths
(`monotonic_order_argsort_path`) may change speed only, never results;
this is checked bit-for-bit against independent stable references on
adversarial shapes (all-equal, single-hot-bucket, duplicate-heavy,
descending, NaN-bearing) in `test_core.c` and the Python suite, under
ASAN/UBSAN.

Two implementation facts matter as much as the asymptotics
(EPIC_SORT_PERFORMANCE.md §11-12, EPIC_CACHE_AWARE_KERNELS.md):

1. For the argsort kernels the two-level form additionally eliminates the
   flat path's per-pass *indirect gather* `keys[src[i]]` by carrying keys
   next to indices through the partition — on this development machine
   that was worth more than the locality argument itself (2-7x measured).
2. All `O(N)` state lives in the caller-provided output/workspace buffers;
   the earlier prototype's per-call buffer allocation was itself a
   measurable cost regime (misdiagnosed for a while as an algorithmic
   "dip" — it was mmap/page-fault cost, not the algorithm).

### 5.5 GIL release across concurrent Python threads

The Python layer loads the native library with `ctypes.CDLL` (not
`ctypes.PyDLL`) and declares full `argtypes`/`restype` on every entry point.
`ctypes` releases the GIL around every `CDLL` foreign call by default, so one
Python thread's native radix pass runs with the interpreter lock free for the
duration of that call; a second Python thread can execute Python bytecode, or
enter its own native call, concurrently. `OrderRuntime` additionally holds a
Python-level lock around calls that touch its reusable scratch buffers, so
sharing one `OrderRuntime` across threads (`Order(runtime=shared)`)
correctly serializes only the native calls that would otherwise race on that
buffer (`test_runtime_can_be_shared_and_serializes_native_workspace`) — it
does not by itself demonstrate GIL release, since the lock alone would
serialize those calls even with the GIL held throughout.

Independent `Order` instances (the default; each owns its own `OrderRuntime`
and lock) have no such shared state, so their native calls are free to
overlap. `test_native_calls_release_the_gil_for_real_multicore_speedup`
measures wall-clock time for the same workload run serially versus across
four threads with four independent engines, on an input below the OpenMP
parallel-argsort threshold so the effect measured is thread-level GIL
release, not the intra-call OpenMP parallelism from §5.4. Measured on a
32-core development machine: ~7x wall-clock speedup with 4 threads (serial
0.127s vs. concurrent 0.018s) — a GIL-held native call could not exceed
roughly 1x here, so this is direct evidence of real concurrent native
execution, not scheduling noise. The test asserts a conservative >1.8x floor
to stay robust on shared/noisy CI hardware.

## 6. Derived exact array operators

All array methods below operate on the supplied array, not on discarded
training data.

### `is_sorted(a)`

Tests

\[
\tau(a_i)\le\tau(a_{i+1})
\]

for every adjacent pair. Cost is `O(N)` and storage is `O(1)`.

### `unique(a)`

Computes `S_N(a)` and keeps the first element of every new key. Equality is
key equality:

- `-0` and `+0` are distinct;
- all NaNs form one unique class;
- ordinary identical payloads form one class.

### `bottom_k(a)` and `top_k(a)`

For fixed-width monotonic keys, MSD radix selection first identifies the
boundary key. A stable scan retains every strictly better key plus the required
prefix of boundary-equal keys, then LSD radix sorts only those `k` indices.
Thus the result agrees with the corresponding prefix of full stable ordering
without materializing an `N`-element output permutation. The reusable scratch
remains `O(N)` and the returned permutation is `O(k)`. Variable-width strings
currently perform a full stable sort and slice.

`bottom_k` returns stable ascending order. `top_k` applies descending key
encoding first and therefore returns stable descending order while preserving
the independently requested null policy.

### `select(a,r)` and `median(a)`

For fixed-width monotonic words, exact selection uses most-significant radix
filtering. At each digit it retains only the bucket containing rank `r`.
Filtering preserves source order, so after the final word equal complete keys
remain in their original order and the selected labelled payload agrees with
full stable argsort. The worst case remains linear in `N` for fixed word count,
uses one reusable `N`-index workspace and returns no `N`-element permutation.

`median(a, method="lower"|"higher")` chooses the corresponding middle rank.
For arbitrary objects it is an order statistic, not an arithmetic average.
Variable-width strings currently fall back to a complete stable permutation.

When a fitted reference profile contains a quantile plateau wider than the
configured atom threshold, the planner may propose its value as a selection
pivot. A native probe counts keys strictly better than and equal to that pivot
in the newly supplied array. It returns directly only if rank `r` is proven to
lie inside the new equality class; otherwise ordinary exact radix selection
runs. Therefore a reference hit can reduce work on duplicate-heavy data, while
distribution drift changes performance and telemetry but never the result.

For a continuous fitted profile, the planner may instead propose neighboring
quantile knots around the requested probability. A native scan measures the
actual count preceding that interval and materializes candidate indices only
inside it. Selection proceeds on those candidates only when the measured
global rank lies inside the interval; otherwise the universal path runs.

The interval drift score is

\[
D=|p_{\rm before}^{\rm observed}-p_{\rm before}^{\rm fitted}|
 +|p_{\rm interval}^{\rm observed}-p_{\rm interval}^{\rm fitted}|.
\]

Individual misses always fall back exactly. After a configured number of
consecutive misses the runtime disables further fitted probes, preventing a
persistently shifted workload from repeatedly paying failed-probe overhead.
`reset_planner()` re-enables them. A later successful probe resets the
consecutive-miss counter.

### `minmax(a)`

Fixed-width scalar or lexicographic keys are scanned once. The result is the
first and last endpoint of the declared stable order, including its explicit
null placement. This distinction matters for labelled records with duplicate
extreme keys.

### `count_between(a,lo,hi)`

Sorts and then uses two binary searches:

\[
\#\{i:lo\le a_i\le hi\}.
\]

The query after sorting is `O(log N)`; the complete one-shot operation remains
`Theta(N)` because it does not retain the sorted array.

## 7. Algebraic properties

For the declared total order, the exact sorting operator satisfies:

### Idempotence

\[
\boxed{\mathcal S_N(\mathcal S_N(a))=\mathcal S_N(a).}
\]

### Multiset preservation

The output is a permutation of the original 64-bit payloads, including NaN
payloads on the NaN-preserving path.

### Permutation invariance of values

For any permutation `pi`, the ordered value multiset is unchanged:

\[
\mathcal S_N(a_\pi)=\mathcal S_N(a),
\]

apart from the intentionally stable relative ordering of equal-key labelled
records if labels are considered external to the numeric array.

### Positive affine equivariance

In exact real arithmetic, for `c>0`,

\[
\mathcal S_N(ca+d)=c\mathcal S_N(a)+d.
\]

For actual `float64`, this holds when the transformation introduces no
overflow, NaN or rounding collision that changes payload-level distinctions.

The compact quantile model has the corresponding real-arithmetic law

\[
Q_{ca+d}(u)=cQ_a(u)+d,
\qquad
\operatorname{MAD}(ca+d)=c\operatorname{MAD}(a).
\]

## 8. Warmed-object semantics

Fitting `Order(reference)` creates a runtime engine and an attached
`MonotonicOrder` projection containing immutable statistics and quantile knots
for **that reference sample**. Constructing `MonotonicOrder(reference)`
directly remains the compact-model compatibility API. After fitting:

- `min`, `max`, quartiles, median, IQR and MAD are immediate stored reads;
- `rank` and `quantile` query the compressed reference model;
- the same runtime engine dispatches exact ordering of later supported keys;
- the reference model is not automatically updated by new arrays;
- the reference distribution does not make ordering exact—the monotonic codec
  and verified kernel do;
- an `OrderIndex` may retain keys and a permutation for one dataset, trading
  `O(N)` storage for fast exact repeated order-statistic queries.

Thus “warming” has four meanings that must not be conflated:

1. statistical warming: reference summaries have already been computed;
2. runtime warming: a grow-only `OrderRuntime` workspace has reached the
   required high-water capacity and can be reused by later native calls;
3. machine warming: code pages, allocator, caches and OpenMP workers have
   already been initialized before a benchmark sample;
4. dataset indexing: exact `O(N)` order state has been retained for reuse.

Runtime workspace reuse removes repeated native scratch allocation, not the
returned result allocation or domain-specific key materialization. Calls on a
shared runtime are serialized while touching its buffers, so reuse cannot
introduce a workspace race.

`OrderPlan.reference_used`, `reference_hit` and `fallback_used` make fitted
planning observable. A fitted hint is not an assertion about later data: every
successful shortcut proves its precondition against that later input.
`drift_score` and `drifted` expose continuous interval disagreement, while
`Order.planner_stats` records accumulated hits, misses and deactivation state.

NumPy can also provide `O(1)` reads if an application manually caches every
desired statistic. MonotonicOrder packages a specific immutable cache together
with a compressed CDF and the exact order kernel.

## 9. Information-theoretic boundary

An `O(K)` state with fixed `K << N` cannot answer every exact rank or membership
query about an arbitrary discarded `N`-element sample.

For distinct values selected from a finite universe of size `U`, merely
identifying the stored set requires at least

\[
\log_2\binom UN
\]

bits in the worst case. Exact ranks contain enough information to distinguish
many such sets. When `U` is large relative to `N`, this lower bound grows on
the order of the sample information itself, not `O(K)`.

MonotonicOrder chooses the explicit trade-off:

\[
\boxed{
O(K)\ \text{persistent memory}
\quad\Longleftrightarrow\quad
\text{approximate arbitrary reference ranks/quantiles}.
}
\]

Exact stored scalar summaries and exact operations on newly supplied arrays do
not violate this boundary because they answer different, finite questions or
read the new data again.

## 10. Exactness ledger

| Operation | Data source | Contract |
|---|---|---|
| `min/max/q1/median/q3/iqr/mad` | fitted reference | exact stored values |
| `quantile(j/K)` | fitted reference | exact stored knot |
| arbitrary `quantile(u)` | fitted reference | piecewise-linear approximation |
| `rank(y)` / `rank_array` | fitted reference | monotone compressed coordinate |
| `sort` (`descending=True` for reverse) | supplied array | exact declared total order |
| `is_sorted` | supplied array | exact |
| `unique` | supplied array | exact key-equivalence classes |
| `top_k` / `bottom_k` | supplied keys/payload | exact stable partial order |
| `select` / `median(lower,higher)` | supplied keys/payload | exact stable order statistic |
| `minmax` / `minimum` / `maximum` | supplied keys/payload | exact stable endpoints |
| `count_between` | supplied array | exact numeric interval count |
| statistics of a later array | later array | not cached unless a new model is fitted |

## 11. API correspondence

The mathematical objects map to Python as follows:

```python
from monotonic_order import Order, MonotonicOrder

engine = Order.fit(reference, n_bins=K)      # runtime composition
model = engine.model                         # P_K(mu_N)
model.quantile(u)                         # Q_hat_K(u)
model.rank(y)                             # F_hat_K(y)
model.median                              # exact cached Q_N(1/2)
engine.argsort(keys)                      # Pi_kappa(keys)
engine.sort(payload, keys=keys)           # Order_kappa(payload)
engine.index(payload, keys=keys)          # I_kappa(payload)
engine.explain(keys)                      # inspect kappa and Plan

index = engine.index(payload, keys=keys, level="aggregates")
index.inverse_permutation                 # Pi_kappa^{-1}(payload), section 12.4
index.runs                                # R, section 12.4
index.between(lo, hi)                     # A, section 12.4
engine.quantile_partition_sort(values)    # prototype, section 12.6
Order(record_plan=False)                  # skip OrderPlan cost, section 12.5
```

The C API in `monotonic_order.h` exposes the same core without requiring Python.

## 12. Monotonic-key engine

Version 0.3 exposes the key-level operator underlying ordering. For a payload
sequence `z` and a supported monotonic key sequence `kappa(z)`, define

\[
\Pi_\kappa(z)=\operatorname{stable\_argsort}(\kappa(z)).
\]

The ordered payload is

\[
\boxed{\operatorname{Order}_\kappa(z)=z[\Pi_\kappa(z)].}
\]

The native kernel moves `size_t` indices rather than payload objects. This
separates the universal order computation from representation-specific gather
cost. Current exact codecs are:

- `uint64`: identity key;
- `int64`: sign-bit flip;
- `float64`: the IEEE transform `tau` defined above;
- `datetime64/timedelta64`: signed tick order with separate `NaT` placement;
- UUID: two lexicographic `uint64` words representing the full 128-bit integer.
- bytes/Unicode: stable variable-length MSD radix with an explicit end-of-string
  digit; Unicode is ordered by its selected encoded/normalized representation.

For fixed-width 64-bit keys, stable radix argsort remains `Theta(N)` and uses
two index arrays, or `16N` bytes on a 64-bit platform, excluding input keys.
Arbitrary Python payloads are supported by materializing one supported key per
object; no Python comparator runs inside the native radix passes.

Multiple fields can be composed by stable multiword radix passes. Enum ranks
are explicit integers. A NumPy structured-dtype array or a dict of
equal-length columns is accepted anywhere a composite key is: both are
normalized (`_normalize_keys`) to the same tuple-of-one-dimensional-fields
representation, most-significant field first, before dispatch — this is a
notational convenience over the composite operator above, not a distinct
codec.

`OrderCodec` (the `encode: keys -> EncodedKeys` interface in section "Public
API direction" of the epic) makes `kappa` itself extensible: Morton and
Hilbert spatial encoding (below) are exposed as `MortonOrderCodec`/
`HilbertOrderCodec`, producing a single `uint64` word with `exact=False` and
quantization-loss metadata (bits, clipped-coordinate count, bounds), so
spatial ordering runs through the same `argsort`/`sort`/`select`/`index`
machinery — and the same auditable `OrderPlan` — as every scalar domain,
rather than a parallel code path.

For a point `x` inside explicit axis bounds, Morton encoding first quantizes
each coordinate to

\[
q_j=\left\lfloor
\frac{x_j-a_j}{b_j-a_j}(2^r-1)+\frac12
\right\rfloor
\]

and interleaves their bits. Ordering of these finite cell keys is exact, while
the map from continuous coordinates is explicitly lossy. Morton is a spatial
curve order, not lexicographic coordinate order and not a metric-isometry.

### 12.1 Hilbert 2D state operator

Hilbert uses the same explicit bounds and quantizer, followed by the classical
two-dimensional `xy2d` state transition. At scale `s`, let

\[
r_x=[q_x\mathbin{\&}s\ne0],\qquad
r_y=[q_y\mathbin{\&}s\ne0].
\]

The base-four digit contributed at that scale is

\[
\delta_s=(3r_x)\mathbin{\oplus}r_y,
\qquad d\leftarrow d+s^2\delta_s.
\]

If `r_y=0`, the coordinate frame rotates: when `r_x=1`, both axes are first
reflected across the grid, then the axes are exchanged. Repeating this from
the most-significant scale to the least-significant scale yields

\[
H_r(q_x,q_y)\in\{0,\ldots,2^{2r}-1\}.
\]

For a fixed `r`, this is a bijection on the `2^r` by `2^r` integer grid and
consecutive curve cells share an edge. The implementation accepts
`1 <= r <= 32`, so the complete distance fits one `uint64`. Its native state machine is
verified exhaustively against an independent scalar implementation for grids
through 32 by 32, including the unit-Manhattan-step invariant.

The exactness boundary is the same as Morton: stable ordering of `H_r` is exact
for quantized cells, but quantization of continuous points is lossy. Hilbert's
stronger traversal locality is not a metric isometry and does not preserve all
nearest-neighbor relations. It also performs more work than Morton's
vectorizable bit interleaving; the benchmark therefore reports locality and
encoding time as separate objectives.

### 12.2 Ownership and mutation contract

`Order` and `OrderIndex` retain object references, not deep copies, except
where exactness would otherwise be silently violated:

- `Order.argsort`/`sort`/`select`/`median`/`minmax`/`bottom_k`/`top_k` are
  stateless per call: every returned array is freshly allocated and owned by
  the caller. They read the supplied keys/payload once during the call and
  retain nothing afterward.
- `Order.index(payload, keys=...)` takes an explicit private copy of the
  *materialized keys* (`_snapshot_keys`), because `OrderIndex` answers
  repeated exact queries against that specific snapshot; mutating the
  original key array after indexing must not change already-computed exact
  order statistics. It does **not** copy `payload`: `OrderIndex.payload` is
  the same object the caller passed in. Gathers (`.ordered()`, `.select()`,
  `.top_k()`, `.between()`, ...) read `payload` at query time through the
  retained permutation, so mutating a mutable NumPy `payload` in place after
  indexing is visible on the next query, exactly like any other live Python
  reference. Rebuild the index (or pass an explicit copy as `payload`) if
  isolation from later payload mutation is required.
- `EncodedKeys.source` and `OrderPlan` are diagnostic snapshots returned by
  `Order.explain()`/`Order.encode()`/`Order.last_plan` for inspection; they
  may alias the caller's input array when no transformation was needed
  (`np.ascontiguousarray` is a no-op on already-contiguous input) and are not
  meant to be retained across further mutation of that input.
- `OrderRuntime` workspace buffers (`_index_workspace`, `_float_workspace`)
  are never the array returned to the caller; every public result is copied
  out of the reusable scratch buffer before it is returned, so sharing one
  `OrderRuntime` across concurrent `Order` instances (`Order(runtime=...)`)
  cannot leak scratch state into a caller's result, only serialize concurrent
  native calls through the runtime's lock (see phase 3, GIL-release note).

### 12.3 Decision: Python-owned workspace, not a native engine handle

The epic's phase 3 lists "move workspace ownership into a native engine
handle if profiling justifies removing the Python owner" as a candidate.
Profiling does not justify it, so this is a recorded decision, not a
deferred task:

- The reusable buffers (`OrderRuntime._index_workspace`/`_float_workspace`)
  are already grow-only NumPy arrays passed to native code as raw pointers
  through `ctypes.ndpointer` — there is no marshaling/copy cost a native
  handle would remove; `ORDER_ENGINE_RESULTS.md` shows warmed repeated calls
  already allocate no additional `O(N)` scratch once capacity is reached.
- §5.5 shows the GIL is released per native call regardless of who owns the
  backing memory (a property of `ctypes.CDLL`, not of buffer ownership), so
  moving ownership to native code would not unlock additional concurrency
  that Python-owned buffers block today.
- A native handle would reintroduce exactly the manual lifecycle burden
  (`create`/`destroy`, use-after-free risk, no GC backstop) that
  `MonotonicOrder`'s native handle already carries and that `OrderRuntime`
  deliberately avoided by staying plain NumPy + a Python lock (§12.2).
- The measured per-call overhead that *is* addressable (`Order(record_plan=
  False)`, §12.5 below) is dominated by `OrderPlan` dataclass construction,
  not workspace pointer handoff — fixing that captures the available win
  without the added ownership/safety complexity.

This may be revisited if a future workload's profile isolates numpy-side
bookkeeping (dtype/contiguity checks, `ndpointer` argtype validation) as a
distinct bottleneck from dispatch overhead — no such workload has been
measured.

### 12.4 `OrderIndex` retained exact state

Extending the index operator from EPIC_ORDER_ENGINE.md section 4, the full
retained state is

\[
\mathcal I_\kappa(x)=(\kappa(x),\ \Pi_\kappa(x),\ \Pi_\kappa^{-1}(x),\ R,\ A),
\]

where `kappa(x)` is a private copy of the materialized keys (§12.2),
`Pi_kappa(x)` the stable ascending permutation, and:

- `Pi_kappa^{-1}(x)` (`OrderIndex.inverse_permutation`): for each payload
  position, its ascending rank, computed in `O(N)` by scatter
  (`inverse[permutation] = arange(N)`) rather than a second sort.
- `R` (`OrderIndex.runs`, a `RunMetadata`): equal-key run boundaries over the
  ascending permutation, `R=(b_0,\dots,b_m)` with `b_0=0`, `b_m=N`, and every
  `[b_i,b_{i+1})` a maximal run of encoded-word-equal keys. The stable
  *descending* view (`ordered(descending=True)`, `top_k`) is derived from `R`
  without a second full sort: reverse `Pi_kappa(x)` wholesale (correct
  run *order*, since it puts the largest-key run first), then reverse each
  run's slice of the result back (restores each run's original relative
  input order — the definition of "stable" applies to descending order too,
  not just ascending). This is `O(N+|R|)`, not a second `O(N log N)`/radix
  pass.
- `A` (`OrderIndex.between`): exact range count and gather for a scalar,
  one-dimensional key domain, via one `O(log N)` `searchsorted` into the
  cached sorted key array (`Pi_kappa(x)` applied to `kappa(x)`) plus an
  `O(M)` gather of the `M` matches. Composite/multi-dimensional keys are out
  of scope for `A` (no single total order over a range is implied).

`Order.index(..., level=...)` controls only what is built *eagerly* at
construction (`"permutation"` -> just `kappa(x)`/`Pi_kappa(x)`;
`"bidirectional"` adds `Pi_kappa^{-1}`; `"runs"` adds `R`; `"aggregates"`
adds the cached sorted-key array `A` depends on) — every field is still
computed and cached lazily on first access regardless of level, so `level`
is a construction-time cost/eagerness knob, not a feature gate.

**Derived snapshots.** Two operations produce a *new* index from an
existing one without weakening the snapshot contract (both source and
result stay immutable):

- `merged_with(delta)`: for the concatenation `x ⧺ d`, the stable
  permutation factors as a positional merge of the two stable orders —
  original element `i` (ascending) lands at `i + |{d < x_i}|` and delta
  element `j` at `j + |{x <= d_j}|`; the asymmetric tie sides encode
  exactly "originals before equals", which is stability for concatenated
  positions. Both position vectors come from one `searchsorted` each, so
  the merge is `O(N + D)` with no radix pass over `N`. Keys are extracted
  only for `d` — on payloads with Python-level key extraction this beats
  re-indexing by roughly the extraction ratio `N/D`; on raw key arrays it
  is measured ~parity with the two-level rebuild (the rebuild is
  memory-bound at a similar pass count).
- `refresh(x')`: `Pi` is reused for new data `x'` iff one `O(N)` pass
  proves `kappa(x')[Pi_t] < kappa(x')[Pi_{t+1}]` or (equal and
  `Pi_t < Pi_{t+1}`) for all `t`. Because the stable order is unique,
  passing this predicate makes `Pi` *the* answer for `x'` — including tie
  order, which a plain sortedness check cannot certify. Any failure
  rebuilds; no partial-repair path exists (a stable repair would order
  ties by stale-permutation position, silently violating the §11 test
  laws).

### 12.5 Plan telemetry as an optional cost

`OrderPlan` construction is `O(1)` but not free — a ~15-field frozen
dataclass built and (by default) published to `Order.last_plan` on every
`argsort`/`select`/`sort`/`minmax`/`bottom_k`/`top_k`/`index` call. For
inputs large enough that native `O(N)` work dominates this is immaterial;
for tiny, high-call-rate hot loops it is a measurable fraction of total call
cost (§13 section J). `Order(record_plan=False)` skips the *construction*
entirely for the leaf operations (`argsort`, `select`, `minmax`,
`bottom_k`/`top_k`, direct-float `sort`) where nothing else depends on the
result; `index`/generic `sort` still build the real plan internally even
with `record_plan=False`, because `OrderIndex.plan` is part of that
object's own returned state, not transient per-call telemetry — only
`Order.last_plan`'s publication is skipped for those two.

### 12.6 Quantile-partition-sort prototype (not yet competitive)

`Order.quantile_partition_sort` is the Phase 5 roadmap's "quantile-guided
partition followed by exact per-partition ordering," applied to a full
`float64` sort rather than a single-rank probe. For `B` buckets over the
fitted range `[\hat\imath_0,\hat\imath_K]=(\text{knots}[0],\text{knots}[-1])`,
each finite element `v` is assigned bucket
`\lfloor (v-\hat\imath_0)/(\hat\imath_K-\hat\imath_0)\cdot B\rfloor`
(clamped to `[0,B)`) — `O(1)` vectorized arithmetic, not a per-element
search. Exactness does not depend on `B` or on how evenly populated the
buckets are: every element lands in exactly one bucket, buckets are
processed in ascending order, and each bucket's contents are sorted exactly
by the same native kernel `Order.sort` uses, so concatenation is exactly
sorted by construction regardless of drift or skew (only balance, hence
performance, degrades under those). §13 section I records this prototype
losing to the direct single-call kernel by 2-3x at every measured `B`,
root-caused to `B` separate native FFI calls plus surrounding NumPy
bookkeeping outweighing the reduced per-bucket digit-pass work — an
unresolved, explicitly reported negative result, not a claimed win.

## 13. Benchmark interpretation

The current recorded benchmark is evidence for one hardware/software regime,
not an asymptotic proof of universal superiority:

- exact general sort at `N=1,000,000`: approximately `1.7x` faster than the
  tested NumPy build;
- reversed input: approximately `4.6x` through the exact reverse fast path;
- `N=100,000`: NumPy remains faster;
- compact reference state at `K=256`: 2,128 bytes versus an 8 MB exact sorted
  cache for one million values;
- bulk approximate ranks: lower memory and faster in the recorded test, with
  nonzero approximation error;
- stored statistics: large apparent speedups only because computation occurred
  during fitting and NumPy was asked to recompute from the raw array.

The honest computational claim is therefore:

\[
\boxed{
\text{a compact immutable order model plus a competitive exact linear-time
float64 sorting kernel},
}
\]

not “all order queries become exact and constant-time” and not “every array is
faster than NumPy.”
