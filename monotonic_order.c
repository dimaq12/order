#include "monotonic_order.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define RADIX_BITS 13u
#define RADIX_SIZE (1u << RADIX_BITS)
#define RADIX_PASSES 5u

struct MonotonicOrder {
    size_t n;
    size_t n_bins;
    double min_value;
    double max_value;
    double q1;
    double median;
    double q3;
    double mad;
    double *knots; /* n_bins + 1 approximate quantile knots */
};

static int compare_double(const void *lhs, const void *rhs) {
    const double a = *(const double *)lhs;
    const double b = *(const double *)rhs;
    return (a > b) - (a < b);
}

static double exact_quantile(const double *x, size_t n, double q) {
    const double position = q * (double)(n - 1u);
    const size_t lo = (size_t)position;
    const size_t hi = lo + 1u < n ? lo + 1u : lo;
    const double fraction = position - (double)lo;
    return x[lo] + fraction * (x[hi] - x[lo]);
}

MonotonicOrder *monotonic_order_create(const double *data, size_t n, size_t n_bins) {
    if (data == NULL || n == 0u || n_bins < 2u) {
        return NULL;
    }

    double *scratch = (double *)malloc(n * sizeof(double));
    MonotonicOrder *order = (MonotonicOrder *)calloc(1u, sizeof(*order));
    if (scratch == NULL || order == NULL) {
        free(scratch);
        free(order);
        return NULL;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(data[i])) {
            free(scratch);
            free(order);
            return NULL;
        }
        scratch[i] = data[i];
    }
    qsort(scratch, n, sizeof(double), compare_double);

    order->knots = (double *)malloc((n_bins + 1u) * sizeof(double));
    if (order->knots == NULL) {
        free(scratch);
        free(order);
        return NULL;
    }
    order->n = n;
    order->n_bins = n_bins;
    order->min_value = scratch[0];
    order->max_value = scratch[n - 1u];
    order->q1 = exact_quantile(scratch, n, 0.25);
    order->median = exact_quantile(scratch, n, 0.50);
    order->q3 = exact_quantile(scratch, n, 0.75);
    for (size_t i = 0; i <= n_bins; ++i) {
        const double q = (double)i / (double)n_bins;
        order->knots[i] = exact_quantile(scratch, n, q);
    }

    for (size_t i = 0; i < n; ++i) {
        scratch[i] = fabs(data[i] - order->median);
    }
    qsort(scratch, n, sizeof(double), compare_double);
    order->mad = exact_quantile(scratch, n, 0.50);
    free(scratch);
    return order;
}

void monotonic_order_destroy(MonotonicOrder *order) {
    if (order != NULL) {
        free(order->knots);
        free(order);
    }
}

size_t monotonic_order_size(const MonotonicOrder *order) { return order ? order->n : 0u; }
size_t monotonic_order_bins(const MonotonicOrder *order) { return order ? order->n_bins : 0u; }
size_t monotonic_order_storage_bytes(const MonotonicOrder *order) {
    return order ? sizeof(*order) + (order->n_bins + 1u) * sizeof(double) : 0u;
}
double monotonic_order_min(const MonotonicOrder *o) { return o ? o->min_value : NAN; }
double monotonic_order_max(const MonotonicOrder *o) { return o ? o->max_value : NAN; }
double monotonic_order_q1(const MonotonicOrder *o) { return o ? o->q1 : NAN; }
double monotonic_order_median(const MonotonicOrder *o) { return o ? o->median : NAN; }
double monotonic_order_q3(const MonotonicOrder *o) { return o ? o->q3 : NAN; }
double monotonic_order_mad(const MonotonicOrder *o) { return o ? o->mad : NAN; }

static size_t knot_interval(const MonotonicOrder *order, double value) {
    size_t lo = 0u;
    size_t hi = order->n_bins + 1u;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (order->knots[mid] <= value) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == 0u) return 0u;
    if (lo > order->n_bins) return order->n_bins - 1u;
    return lo - 1u;
}

double monotonic_order_rank(const MonotonicOrder *order, double value) {
    if (order == NULL || isnan(value)) return NAN;
    if (value <= order->min_value) return 0.0;
    if (value >= order->max_value) return 1.0;
    const size_t j = knot_interval(order, value);
    const double left = order->knots[j];
    const double right = order->knots[j + 1u];
    const double base = (double)j / (double)order->n_bins;
    if (!(right > left)) return base;
    const double fraction = (value - left) / (right - left);
    return base + fraction / (double)order->n_bins;
}

double monotonic_order_quantile(const MonotonicOrder *order, double q) {
    if (order == NULL || isnan(q)) return NAN;
    if (q <= 0.0) return order->min_value;
    if (q >= 1.0) return order->max_value;
    const double position = q * (double)order->n_bins;
    size_t j = (size_t)position;
    if (j >= order->n_bins) j = order->n_bins - 1u;
    const double fraction = position - (double)j;
    return order->knots[j] + fraction * (order->knots[j + 1u] - order->knots[j]);
}

void monotonic_order_rank_array(const MonotonicOrder *order, const double *values,
                            size_t n, double *out) {
    if (order == NULL || values == NULL || out == NULL) return;
    for (size_t i = 0; i < n; ++i) out[i] = monotonic_order_rank(order, values[i]);
}

static inline uint64_t order_key_u64(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint64_t exponent = bits & UINT64_C(0x7ff0000000000000);
    const uint64_t mantissa = bits & UINT64_C(0x000fffffffffffff);
    if (exponent == UINT64_C(0x7ff0000000000000) && mantissa != 0u) {
        return UINT64_MAX; /* all NaNs last; stable radix preserves their order */
    }
    return (bits & UINT64_C(0x8000000000000000)) ? ~bits
                                                  : (bits ^ UINT64_C(0x8000000000000000));
}

static inline uint64_t payload_key(const double *slot) {
    uint64_t key;
    memcpy(&key, slot, sizeof(key));
    return key;
}

static inline void store_payload(double *slot, uint64_t key) {
    memcpy(slot, &key, sizeof(key));
}

static inline double value_from_key(uint64_t key) {
    const uint64_t bits = (key & UINT64_C(0x8000000000000000))
                            ? (key ^ UINT64_C(0x8000000000000000))
                            : ~key;
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* Cache-aware two-level paths (defined after the flat kernels below). */
#define TWO_LEVEL_MIN_N 32768u
static int radix_sort_two_level(const double *values, size_t n, double *out,
                                double *workspace);

/* Exact fast path for dense integer-valued float64 domains. */
static int try_integer_counting_sort(const double *values, size_t n, double *out) {
    const size_t sample = n < 64u ? n : 64u;
    for (size_t i = 0; i < sample; ++i) {
        const double v = values[i];
        if (!isfinite(v) || trunc(v) != v || fabs(v) > 4503599627370496.0 ||
            (v == 0.0 && signbit(v))) return 0;
    }
    int64_t lo = (int64_t)values[0];
    int64_t hi = lo;
    for (size_t i = 0; i < n; ++i) {
        const double v = values[i];
        if (!isfinite(v) || trunc(v) != v || fabs(v) > 4503599627370496.0 ||
            (v == 0.0 && signbit(v))) return 0;
        const int64_t x = (int64_t)v;
        if (x < lo) lo = x;
        if (x > hi) hi = x;
        if ((uint64_t)(hi - lo) > UINT64_C(65535)) return 0;
    }
    const size_t range = (size_t)(hi - lo) + 1u;
    size_t *counts = (size_t *)calloc(range, sizeof(size_t));
    if (counts == NULL) return 0;
    for (size_t i = 0; i < n; ++i) ++counts[(size_t)((int64_t)values[i] - lo)];
    size_t w = 0u;
    for (size_t i = 0; i < range; ++i) {
        size_t count = counts[i];
        while (count-- != 0u) out[w++] = (double)(lo + (int64_t)i);
    }
    free(counts);
    return 1;
}

int monotonic_order_sort(const double *values, size_t n, double *out,
                     double *workspace) {
    if ((n != 0u && (values == NULL || out == NULL || workspace == NULL)) ||
        values == out || out == workspace || values == workspace) {
        return 0;
    }
    if (n == 0u) return 1;

    int has_nan = 0;
    for (size_t i = 0; i < n; ++i) {
        if (isnan(values[i])) { has_nan = 1; break; }
    }
    int ascending = 1;
    int descending = 1;
    int all_distinct = 1;
    uint64_t previous_key = order_key_u64(values[0]);
    for (size_t i = 1; i < n && (ascending || descending); ++i) {
        const uint64_t key = order_key_u64(values[i]);
        if (key < previous_key) ascending = 0;
        if (key > previous_key) descending = 0;
        if (key == previous_key) all_distinct = 0;
        previous_key = key;
    }
    if (ascending) {
        memcpy(out, values, n * sizeof(double));
        return 1;
    }
    if (descending && all_distinct) {
        for (size_t i = 0; i < n; ++i) out[i] = values[n - 1u - i];
        return 1;
    }
    if (!has_nan && try_integer_counting_sort(values, n, out)) return 1;

#ifdef _OPENMP
    /* Stable parallel radix: every worker owns a contiguous input slice and
       a private histogram. Per-worker offsets preserve original order. */
    if (!has_nan && n >= 262144u) {
        int threads = omp_get_max_threads();
        if (threads > 16) threads = 16;
        const int useful = (int)(n / 131072u);
        if (threads > useful) threads = useful;
        if (threads < 2) threads = 2;
        size_t *hist = (size_t *)calloc((size_t)threads * RADIX_SIZE, sizeof(size_t));
        if (hist != NULL) {
            const double *parallel_src = values;
            double *parallel_dst = workspace;
#pragma omp parallel num_threads(threads) shared(parallel_src, parallel_dst, hist)
            {
                const int tid = omp_get_thread_num();
                const size_t begin = n * (size_t)tid / (size_t)threads;
                const size_t end = n * (size_t)(tid + 1) / (size_t)threads;
                size_t *local = hist + (size_t)tid * RADIX_SIZE;
                for (size_t i = begin; i < end; ++i) {
                    store_payload(workspace + i, order_key_u64(values[i]));
                }
#pragma omp barrier
#pragma omp single
                {
                    parallel_src = workspace;
                    parallel_dst = out;
                }
#pragma omp barrier
                for (unsigned pass = 0u; pass < RADIX_PASSES; ++pass) {
                    const unsigned shift = pass * RADIX_BITS;
                    const size_t buckets = pass == RADIX_PASSES - 1u
                                             ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
                    const uint64_t mask = (uint64_t)(buckets - 1u);
                    memset(local, 0, buckets * sizeof(size_t));
#pragma omp barrier
                    for (size_t i = begin; i < end; ++i) {
                        const size_t digit = (size_t)((payload_key(parallel_src + i) >> shift) & mask);
                        ++local[digit];
                    }
#pragma omp barrier
#pragma omp single
                    {
                        size_t global = 0u;
                        for (size_t b = 0; b < buckets; ++b) {
                            size_t cursor = global;
                            size_t total = 0u;
                            for (int t = 0; t < threads; ++t) {
                                size_t *cell = hist + (size_t)t * RADIX_SIZE + b;
                                const size_t count = *cell;
                                *cell = cursor;
                                cursor += count;
                                total += count;
                            }
                            global += total;
                        }
                    }
#pragma omp barrier
                    for (size_t i = begin; i < end; ++i) {
                        const uint64_t key = payload_key(parallel_src + i);
                        const size_t digit = (size_t)((key >> shift) & mask);
                        store_payload(parallel_dst + local[digit]++, key);
                    }
#pragma omp barrier
#pragma omp single
                    {
                        parallel_src = parallel_dst;
                        parallel_dst = (parallel_dst == workspace) ? out : workspace;
                    }
#pragma omp barrier
                }
                for (size_t i = begin; i < end; ++i) {
                    out[i] = value_from_key(payload_key(parallel_src + i));
                }
            }
            free(hist);
            return 1;
        }
    }
#endif

    if (!has_nan && n >= TWO_LEVEL_MIN_N &&
        radix_sort_two_level(values, n, out, workspace)) {
        return 1;
    }

    if (!has_nan) {
        for (size_t i = 0; i < n; ++i) {
            store_payload(workspace + i, order_key_u64(values[i]));
        }
        const double *key_src = workspace;
        double *key_dst = out;
        size_t key_counts[RADIX_SIZE];
        for (unsigned pass = 0u; pass < RADIX_PASSES; ++pass) {
            const unsigned shift = pass * RADIX_BITS;
            const size_t buckets = pass == RADIX_PASSES - 1u
                                     ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
            const uint64_t mask = (uint64_t)(buckets - 1u);
            memset(key_counts, 0, buckets * sizeof(size_t));
            for (size_t i = 0; i < n; ++i)
                ++key_counts[(payload_key(key_src + i) >> shift) & mask];
            size_t offset = 0u;
            for (size_t b = 0; b < buckets; ++b) {
                const size_t count = key_counts[b];
                key_counts[b] = offset;
                offset += count;
            }
            for (size_t i = 0; i < n; ++i) {
                const uint64_t key = payload_key(key_src + i);
                const size_t digit = (size_t)((key >> shift) & mask);
                store_payload(key_dst + key_counts[digit]++, key);
            }
            key_src = key_dst;
            key_dst = (key_dst == out) ? workspace : out;
        }
        for (size_t i = 0; i < n; ++i) out[i] = value_from_key(payload_key(key_src + i));
        return 1;
    }

    const double *src = values;
    double *dst = workspace;
    size_t counts[RADIX_SIZE];

    for (unsigned pass = 0u; pass < RADIX_PASSES; ++pass) {
        const unsigned shift = pass * RADIX_BITS;
        const size_t buckets = pass == RADIX_PASSES - 1u
                                 ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
        const uint64_t mask = (uint64_t)(buckets - 1u);
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0; i < n; ++i) {
            const size_t digit = (size_t)((order_key_u64(src[i]) >> shift) & mask);
            ++counts[digit];
        }
        size_t offset = 0u;
        for (size_t b = 0; b < buckets; ++b) {
            const size_t count = counts[b];
            counts[b] = offset;
            offset += count;
        }
        for (size_t i = 0; i < n; ++i) {
            const size_t digit = (size_t)((order_key_u64(src[i]) >> shift) & mask);
            dst[counts[digit]++] = src[i];
        }
        src = dst;
        dst = (dst == workspace) ? out : workspace;
    }
    if (src != out) memcpy(out, src, n * sizeof(double));
    return 1;
}

int monotonic_order_is_sorted(const double *values, size_t n) {
    if (values == NULL && n != 0u) return 0;
    for (size_t i = 1u; i < n; ++i) {
        if (order_key_u64(values[i]) < order_key_u64(values[i - 1u])) return 0;
    }
    return 1;
}

size_t monotonic_order_unique_sorted(const double *sorted, size_t n, double *out) {
    if (n == 0u) return 0u;
    if (sorted == NULL || out == NULL) return 0u;
    size_t written = 1u;
    out[0] = sorted[0];
    uint64_t previous = order_key_u64(sorted[0]);
    for (size_t i = 1u; i < n; ++i) {
        const uint64_t key = order_key_u64(sorted[i]);
        if (key != previous) {
            out[written++] = sorted[i];
            previous = key;
        }
    }
    return written;
}

/* Cache-aware two-level argsort (EPIC_CACHE_AWARE_KERNELS.md phase 1).
   The flat index-permuting radix pays an indirect random gather
   keys[src[i]] per element per pass on top of the index scatter; carrying
   explicit (key, index) pairs through one stable MSD partition and then a
   short per-bucket LSD removes that gather entirely. Transient pair
   buffers are allocated per call (their cost is included in every
   measured win); any allocation failure falls back to the flat path. */
#define INSERTION_CUTOFF 128u

#ifdef _OPENMP
static int radix_parallel_threads(size_t n);
#endif

static unsigned two_level_partition_bits(size_t n) {
    unsigned bits = 0u;
    while ((n >> bits) > 1u) ++bits; /* floor(log2 n) */
    bits = bits > 3u ? bits - 3u : 1u;
    if (bits < 8u) bits = 8u;
    if (bits > 18u) bits = 18u; /* measured plateau top on both key shapes */
    return bits;
}

/* SoA two-level argsort state: bucketed keys live in the caller's
   workspace (as size_t values — value-preserving for 64-bit size_t, see
   the SIZE_MAX guard below) and bucketed indices in the caller's output
   array, so no O(N) allocation happens per call (the same lesson as the
   value sort's "3M dip": per-call buffer allocation, not the algorithm,
   was the cost). Only the O(2^j) tables and an O(largest bucket) scratch
   are transient. */
static void insertion_sort_soa(size_t *keys, size_t *idx, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        const size_t key = keys[i];
        const size_t index = idx[i];
        size_t j = i;
        while (j > 0u && keys[j - 1u] > key) {
            keys[j] = keys[j - 1u];
            idx[j] = idx[j - 1u];
            --j;
        }
        keys[j] = key;
        idx[j] = index;
    }
}

static void lsd_radix_soa(size_t *keys, size_t *idx, size_t n,
                          size_t *key_scratch, size_t *idx_scratch,
                          unsigned bit_count) {
    size_t counts[RADIX_SIZE];
    const unsigned passes = (bit_count + RADIX_BITS - 1u) / RADIX_BITS;
    size_t *key_src = keys, *key_dst = key_scratch;
    size_t *idx_src = idx, *idx_dst = idx_scratch;
    for (unsigned pass = 0u; pass < passes; ++pass) {
        const unsigned shift = pass * RADIX_BITS;
        const unsigned remaining = bit_count - shift;
        const size_t buckets = remaining < RADIX_BITS
                                 ? ((size_t)1u << remaining) : (size_t)RADIX_SIZE;
        const size_t mask = buckets - 1u;
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0u; i < n; ++i)
            ++counts[(key_src[i] >> shift) & mask];
        size_t offset = 0u;
        for (size_t bucket = 0u; bucket < buckets; ++bucket) {
            const size_t count = counts[bucket];
            counts[bucket] = offset;
            offset += count;
        }
        for (size_t i = 0u; i < n; ++i) {
            const size_t slot = counts[(key_src[i] >> shift) & mask]++;
            key_dst[slot] = key_src[i];
            idx_dst[slot] = idx_src[i];
        }
        size_t *swap = key_src; key_src = key_dst; key_dst = swap;
        swap = idx_src; idx_src = idx_dst; idx_dst = swap;
    }
    if (key_src != keys) {
        memcpy(keys, key_src, n * sizeof(size_t));
        memcpy(idx, idx_src, n * sizeof(size_t));
    }
}

static int radix_argsort_two_level(const uint64_t *keys, size_t n,
                                   size_t *indices, size_t *workspace) {
#if SIZE_MAX < UINT64_MAX
    /* size_t cannot hold the 64-bit keys; use the flat path. */
    (void)keys; (void)n; (void)indices; (void)workspace;
    return 0;
#else
    const unsigned top_bits = two_level_partition_bits(n);
    const unsigned shift = 64u - top_bits;
    const size_t bucket_count = (size_t)1u << top_bits;
    size_t *offsets = (size_t *)calloc(bucket_count + 1u, sizeof(size_t));
    size_t *cursor = (size_t *)malloc(bucket_count * sizeof(size_t));
    if (offsets == NULL || cursor == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    for (size_t i = 0u; i < n; ++i) ++offsets[(size_t)(keys[i] >> shift) + 1u];
    size_t largest = 0u;
    for (size_t b = 0u; b < bucket_count; ++b) {
        if (offsets[b + 1u] > largest) largest = offsets[b + 1u];
        offsets[b + 1u] += offsets[b];
    }
    size_t *scratch = largest >= INSERTION_CUTOFF
        ? (size_t *)malloc(2u * largest * sizeof(size_t)) : NULL;
    if (largest >= INSERTION_CUTOFF && scratch == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    memcpy(cursor, offsets, bucket_count * sizeof(size_t));
    for (size_t i = 0u; i < n; ++i) {
        const size_t slot = cursor[(size_t)(keys[i] >> shift)]++;
        workspace[slot] = (size_t)keys[i];
        indices[slot] = i;
    }
    for (size_t b = 0u; b < bucket_count; ++b) {
        const size_t begin = offsets[b];
        const size_t size = offsets[b + 1u] - begin;
        if (size < 2u) continue;
        if (size < INSERTION_CUTOFF) {
            insertion_sort_soa(workspace + begin, indices + begin, size);
        } else {
            lsd_radix_soa(workspace + begin, indices + begin, size,
                          scratch, scratch + largest, shift);
        }
    }
    free(offsets);
    free(cursor);
    free(scratch);
    return 1;
#endif
}

/* Two-level value sort over encoded keys stored in double payload slots.
   Uses only the caller's out/workspace buffers for the O(N) state (the
   EPIC_SORT_PERFORMANCE §11 "3M dip" was per-call allocation cost in the
   prototype, not the algorithm — phase timing shows the algorithm wins at
   every N once buffers are reused); the transient extras are the O(2^j)
   bucket tables and an O(largest bucket) scratch. */
static void insertion_sort_slots(double *slots, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        const uint64_t key = payload_key(slots + i);
        size_t j = i;
        while (j > 0u && payload_key(slots + j - 1u) > key) {
            store_payload(slots + j, payload_key(slots + j - 1u));
            --j;
        }
        store_payload(slots + j, key);
    }
}

static void lsd_radix_slots(double *slots, size_t n, double *scratch,
                            unsigned bit_count) {
    size_t counts[RADIX_SIZE];
    const unsigned passes = (bit_count + RADIX_BITS - 1u) / RADIX_BITS;
    double *src = slots;
    double *dst = scratch;
    for (unsigned pass = 0u; pass < passes; ++pass) {
        const unsigned shift = pass * RADIX_BITS;
        const unsigned remaining = bit_count - shift;
        const size_t buckets = remaining < RADIX_BITS
                                 ? ((size_t)1u << remaining) : (size_t)RADIX_SIZE;
        const uint64_t mask = (uint64_t)(buckets - 1u);
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0u; i < n; ++i)
            ++counts[(size_t)((payload_key(src + i) >> shift) & mask)];
        size_t offset = 0u;
        for (size_t bucket = 0u; bucket < buckets; ++bucket) {
            const size_t count = counts[bucket];
            counts[bucket] = offset;
            offset += count;
        }
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t key = payload_key(src + i);
            store_payload(dst + counts[(size_t)((key >> shift) & mask)]++, key);
        }
        double *swap = src; src = dst; dst = swap;
    }
    if (src != slots) memcpy(slots, src, n * sizeof(double));
}

static int radix_sort_two_level(const double *values, size_t n, double *out,
                                double *workspace) {
    const unsigned top_bits = two_level_partition_bits(n);
    const unsigned shift = 64u - top_bits;
    const size_t bucket_count = (size_t)1u << top_bits;
    size_t *offsets = (size_t *)calloc(bucket_count + 1u, sizeof(size_t));
    size_t *cursor = (size_t *)malloc(bucket_count * sizeof(size_t));
    if (offsets == NULL || cursor == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = order_key_u64(values[i]);
        store_payload(workspace + i, key);
        ++offsets[(size_t)(key >> shift) + 1u];
    }
    size_t largest = 0u;
    for (size_t b = 0u; b < bucket_count; ++b) {
        if (offsets[b + 1u] > largest) largest = offsets[b + 1u];
        offsets[b + 1u] += offsets[b];
    }
    double *scratch = largest >= INSERTION_CUTOFF
        ? (double *)malloc(largest * sizeof(double)) : NULL;
    if (largest >= INSERTION_CUTOFF && scratch == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    memcpy(cursor, offsets, bucket_count * sizeof(size_t));
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = payload_key(workspace + i);
        store_payload(out + cursor[(size_t)(key >> shift)]++, key);
    }
    for (size_t b = 0u; b < bucket_count; ++b) {
        const size_t begin = offsets[b];
        const size_t size = offsets[b + 1u] - begin;
        if (size < 2u) continue;
        if (size < INSERTION_CUTOFF) {
            insertion_sort_slots(out + begin, size);
        } else {
            lsd_radix_slots(out + begin, size, scratch, shift);
        }
    }
    for (size_t i = 0u; i < n; ++i) {
        out[i] = value_from_key(payload_key(out + i));
    }
    free(offsets);
    free(cursor);
    free(scratch);
    return 1;
}

/* Two-level multiword lexicographic argsort. The flat kernel pays five
   indirect-gather passes per word; here one stable MSD partition on the
   most-significant word's top bits scatters ALL words bucket-grouped into
   the caller's n_words*n workspace (one sequential-read scatter per word,
   total), after which every refinement pass is bucket-local and
   cache-resident: LSD by each lower word (full width, least-significant
   word first) then the most-significant word's remaining bits, all via a
   local permutation. Transient state is O(largest bucket) only. */
static int radix_lexargsort_two_level(const uint64_t *words, size_t n_words,
                                      size_t n, size_t *indices,
                                      size_t *workspace) {
#if SIZE_MAX < UINT64_MAX
    (void)words; (void)n_words; (void)n; (void)indices; (void)workspace;
    return 0;
#else
    const unsigned top_bits = two_level_partition_bits(n);
    const unsigned shift = 64u - top_bits;
    const size_t bucket_count = (size_t)1u << top_bits;
    const uint64_t *msw = words; /* word 0 is most significant */
    size_t *offsets = (size_t *)calloc(bucket_count + 1u, sizeof(size_t));
    size_t *cursor = (size_t *)malloc(bucket_count * sizeof(size_t));
    if (offsets == NULL || cursor == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    for (size_t i = 0u; i < n; ++i) ++offsets[(size_t)(msw[i] >> shift) + 1u];
    size_t largest = 0u;
    for (size_t b = 0u; b < bucket_count; ++b) {
        if (offsets[b + 1u] > largest) largest = offsets[b + 1u];
        offsets[b + 1u] += offsets[b];
    }
    /* key_local + perm + two lsd_radix_soa scratch halves */
    size_t *local = largest >= 2u
        ? (size_t *)malloc(4u * largest * sizeof(size_t)) : NULL;
    if (largest >= 2u && local == NULL) {
        free(offsets);
        free(cursor);
        return 0;
    }
    memcpy(cursor, offsets, bucket_count * sizeof(size_t));
    for (size_t i = 0u; i < n; ++i) {
        const size_t slot = cursor[(size_t)(msw[i] >> shift)]++;
        for (size_t w = 0u; w < n_words; ++w) {
            workspace[w * n + slot] = (size_t)words[w * n + i];
        }
        indices[slot] = i;
    }
    size_t *key_local = local;
    size_t *perm = local == NULL ? NULL : local + largest;
    size_t *scratch = local == NULL ? NULL : local + 2u * largest;
    for (size_t b = 0u; b < bucket_count; ++b) {
        const size_t begin = offsets[b];
        const size_t size = offsets[b + 1u] - begin;
        if (size < 2u) continue;
        for (size_t k = 0u; k < size; ++k) perm[k] = k;
        for (size_t w = n_words; w-- > 0u;) {
            const unsigned bit_count = w == 0u ? shift : 64u;
            if (bit_count == 0u) continue;
            const size_t *bucket_word = workspace + w * n + begin;
            for (size_t k = 0u; k < size; ++k) {
                key_local[k] = bucket_word[perm[k]];
            }
            if (size < INSERTION_CUTOFF) {
                insertion_sort_soa(key_local, perm, size);
            } else {
                lsd_radix_soa(key_local, perm, size, scratch,
                              scratch + largest, bit_count);
            }
        }
        for (size_t k = 0u; k < size; ++k) {
            key_local[k] = indices[begin + perm[k]];
        }
        memcpy(indices + begin, key_local, size * sizeof(size_t));
    }
    free(offsets);
    free(cursor);
    free(local);
    return 1;
#endif
}

int monotonic_order_lexargsort_two_level_u64(const unsigned long long *raw_words,
                                             size_t n_words, size_t n,
                                             size_t *indices,
                                             size_t *workspace) {
    const uint64_t *words = (const uint64_t *)raw_words;
    if (n_words == 0u ||
        (n != 0u && (words == NULL || indices == NULL || workspace == NULL)) ||
        indices == workspace || (n != 0u && n_words > SIZE_MAX / n)) return 0;
    if (n == 0u) return 1;
#ifdef _OPENMP
    if (radix_parallel_threads(n) != 0) {
        return monotonic_order_lexargsort_u64(raw_words, n_words, n,
                                              indices, workspace);
    }
#endif
    if (n >= TWO_LEVEL_MIN_N &&
        radix_lexargsort_two_level(words, n_words, n, indices, workspace)) {
        return 1;
    }
    return monotonic_order_lexargsort_u64(raw_words, n_words, n,
                                          indices, workspace);
}

int monotonic_order_argsort_path(size_t n) {
#ifdef _OPENMP
    if (n >= 262144u && radix_parallel_threads(n) != 0) return 1;
#endif
    if (n >= TWO_LEVEL_MIN_N) return 2;
    return 0;
}

static void radix_argsort_word(const uint64_t *keys, size_t n,
                               size_t **source, size_t **destination) {
    size_t *src = *source;
    size_t *dst = *destination;
    size_t counts[RADIX_SIZE];
    for (unsigned pass = 0u; pass < RADIX_PASSES; ++pass) {
        const unsigned shift = pass * RADIX_BITS;
        const size_t buckets = pass == RADIX_PASSES - 1u
                                 ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
        const uint64_t mask = (uint64_t)(buckets - 1u);
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0u; i < n; ++i)
            ++counts[(keys[src[i]] >> shift) & mask];
        size_t offset = 0u;
        for (size_t bucket = 0u; bucket < buckets; ++bucket) {
            const size_t count = counts[bucket];
            counts[bucket] = offset;
            offset += count;
        }
        for (size_t i = 0u; i < n; ++i) {
            const size_t index = src[i];
            const size_t digit = (size_t)((keys[index] >> shift) & mask);
            dst[counts[digit]++] = index;
        }
        size_t *swap = src;
        src = dst;
        dst = swap;
    }
    *source = src;
    *destination = dst;
}

#ifdef _OPENMP
/* Thread count for a parallel counting-sort pass, or 0 when not worthwhile.
   Mirrors the threshold/cap heuristic already proven in monotonic_order_sort. */
static int radix_parallel_threads(size_t n) {
    if (n < 262144u) return 0;
    int threads = omp_get_max_threads();
    if (threads > 16) threads = 16;
    const int useful = (int)(n / 131072u);
    if (threads > useful) threads = useful;
    if (threads < 2) return 0;
    return threads;
}

/* One LSD radix argsort word, computed with per-thread histograms. Each
   worker owns a contiguous, order-preserving slice of the index array; the
   single-threaded exclusive prefix sum assigns earlier chunks the lower
   offsets first, so equal-digit indices keep their original relative order
   exactly as the serial pass does. Bit-identical to radix_argsort_word. */
static void radix_argsort_word_parallel(const uint64_t *keys, size_t n,
                                        size_t **source, size_t **destination,
                                        int threads) {
    size_t *src = *source;
    size_t *dst = *destination;
    size_t *hist = (size_t *)calloc((size_t)threads * RADIX_SIZE, sizeof(size_t));
    if (hist == NULL) {
        radix_argsort_word(keys, n, source, destination);
        return;
    }
#pragma omp parallel num_threads(threads) shared(src, dst, keys, hist)
    {
        const int tid = omp_get_thread_num();
        const size_t begin = n * (size_t)tid / (size_t)threads;
        const size_t end = n * (size_t)(tid + 1) / (size_t)threads;
        size_t *local = hist + (size_t)tid * RADIX_SIZE;
        for (unsigned pass = 0u; pass < RADIX_PASSES; ++pass) {
            const unsigned shift = pass * RADIX_BITS;
            const size_t buckets = pass == RADIX_PASSES - 1u
                                     ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
            const uint64_t mask = (uint64_t)(buckets - 1u);
            memset(local, 0, buckets * sizeof(size_t));
#pragma omp barrier
            for (size_t i = begin; i < end; ++i) {
                const size_t digit = (size_t)((keys[src[i]] >> shift) & mask);
                ++local[digit];
            }
#pragma omp barrier
#pragma omp single
            {
                size_t global = 0u;
                for (size_t b = 0; b < buckets; ++b) {
                    size_t cursor = global;
                    size_t total = 0u;
                    for (int t = 0; t < threads; ++t) {
                        size_t *cell = hist + (size_t)t * RADIX_SIZE + b;
                        const size_t count = *cell;
                        *cell = cursor;
                        cursor += count;
                        total += count;
                    }
                    global += total;
                }
            }
#pragma omp barrier
            for (size_t i = begin; i < end; ++i) {
                const size_t index = src[i];
                const size_t digit = (size_t)((keys[index] >> shift) & mask);
                dst[local[digit]++] = index;
            }
#pragma omp barrier
#pragma omp single
            {
                size_t *swap = src;
                src = dst;
                dst = swap;
            }
#pragma omp barrier
        }
    }
    free(hist);
    *source = src;
    *destination = dst;
}
#endif

int monotonic_order_argsort_u64(const unsigned long long *raw_keys, size_t n,
                            size_t *indices, size_t *workspace) {
    const uint64_t *keys = (const uint64_t *)raw_keys;
    if ((n != 0u && (keys == NULL || indices == NULL || workspace == NULL)) ||
        indices == workspace) return 0;
    if (n == 0u) return 1;

    int ascending = 1;
    for (size_t i = 1u; i < n; ++i) {
        if (keys[i] < keys[i - 1u]) { ascending = 0; break; }
    }
    if (ascending) {
        for (size_t i = 0u; i < n; ++i) indices[i] = i;
        return 1;
    }

    /* Two-level writes indices itself; only the flat/parallel permuting
       paths need the identity initialization. */
#ifdef _OPENMP
    const int threads = radix_parallel_threads(n);
    if (threads != 0) {
        size_t *src = indices;
        size_t *dst = workspace;
        for (size_t i = 0u; i < n; ++i) indices[i] = i;
        radix_argsort_word_parallel(keys, n, &src, &dst, threads);
        if (src != indices) memcpy(indices, src, n * sizeof(size_t));
        return 1;
    }
#endif
    if (n >= TWO_LEVEL_MIN_N && radix_argsort_two_level(keys, n, indices, workspace)) {
        return 1;
    }
    size_t *src = indices;
    size_t *dst = workspace;
    for (size_t i = 0u; i < n; ++i) indices[i] = i;
    radix_argsort_word(keys, n, &src, &dst);
    if (src != indices) memcpy(indices, src, n * sizeof(size_t));
    return 1;
}

int monotonic_order_lexargsort_u64(const unsigned long long *raw_words,
                               size_t n_words, size_t n,
                               size_t *indices, size_t *workspace) {
    const uint64_t *words = (const uint64_t *)raw_words;
    if (n_words == 0u || (n != 0u && (words == NULL || indices == NULL || workspace == NULL)) ||
        indices == workspace || (n != 0u && n_words > SIZE_MAX / n)) return 0;
    if (n == 0u) return 1;
    for (size_t i = 0u; i < n; ++i) indices[i] = i;
    size_t *src = indices;
    size_t *dst = workspace;
#ifdef _OPENMP
    const int threads = radix_parallel_threads(n);
#endif
    for (size_t word = n_words; word-- > 0u;) {
#ifdef _OPENMP
        if (threads != 0) {
            radix_argsort_word_parallel(words + word * n, n, &src, &dst, threads);
            continue;
        }
#endif
        radix_argsort_word(words + word * n, n, &src, &dst);
    }
    if (src != indices) memcpy(indices, src, n * sizeof(size_t));
    return 1;
}

int monotonic_order_select_lex_u64(const unsigned long long *raw_words,
                               size_t n_words, size_t n, size_t rank,
                               size_t *index, size_t *workspace) {
    const uint64_t *words = (const uint64_t *)raw_words;
    if (words == NULL || n_words == 0u || n == 0u || rank >= n ||
        index == NULL || workspace == NULL || n_words > SIZE_MAX / n) return 0;

    for (size_t i = 0u; i < n; ++i) workspace[i] = i;
    size_t candidates = n;
    size_t selected_rank = rank;
    size_t counts[RADIX_SIZE];

    /* Select from the most-significant word and digit downwards. Filtering is
       stable, so a final tie is resolved by original input position. */
    for (size_t word = 0u; word < n_words; ++word) {
        const uint64_t *keys = words + word * n;
        for (unsigned pass = RADIX_PASSES; pass-- > 0u;) {
            const unsigned shift = pass * RADIX_BITS;
            const size_t buckets = pass == RADIX_PASSES - 1u
                                     ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
            const uint64_t mask = (uint64_t)(buckets - 1u);
            memset(counts, 0, buckets * sizeof(size_t));
            for (size_t i = 0u; i < candidates; ++i) {
                ++counts[(keys[workspace[i]] >> shift) & mask];
            }
            size_t bucket = 0u;
            while (bucket < buckets && selected_rank >= counts[bucket]) {
                selected_rank -= counts[bucket];
                ++bucket;
            }
            if (bucket == buckets) return 0;
            size_t written = 0u;
            for (size_t i = 0u; i < candidates; ++i) {
                const size_t candidate = workspace[i];
                if (((keys[candidate] >> shift) & mask) == bucket) {
                    workspace[written++] = candidate;
                }
            }
            candidates = written;
        }
    }
    if (selected_rank >= candidates) return 0;
    *index = workspace[selected_rank];
    return 1;
}

static int compare_lex_index(const uint64_t *words, size_t n_words, size_t n,
                             size_t lhs, size_t rhs) {
    for (size_t word = 0u; word < n_words; ++word) {
        const uint64_t a = words[word * n + lhs];
        const uint64_t b = words[word * n + rhs];
        if (a < b) return -1;
        if (a > b) return 1;
    }
    return 0;
}

int monotonic_order_minmax_lex_u64(const unsigned long long *raw_words,
                               size_t n_words, size_t n,
                               size_t *min_index, size_t *max_index) {
    const uint64_t *words = (const uint64_t *)raw_words;
    if (words == NULL || n_words == 0u || n == 0u || min_index == NULL ||
        max_index == NULL || min_index == max_index || n_words > SIZE_MAX / n) return 0;
    size_t minimum = 0u;
    size_t maximum = 0u;
    for (size_t i = 1u; i < n; ++i) {
        if (compare_lex_index(words, n_words, n, i, minimum) < 0) minimum = i;
        if (compare_lex_index(words, n_words, n, i, maximum) >= 0) maximum = i;
    }
    *min_index = minimum;
    *max_index = maximum;
    return 1;
}

int monotonic_order_bottom_k_lex_u64(const unsigned long long *raw_words,
                                 size_t n_words, size_t n, size_t k,
                                 size_t *indices, size_t *workspace) {
    const uint64_t *words = (const uint64_t *)raw_words;
    if (n_words == 0u || k > n || (n != 0u && words == NULL) ||
        (k != 0u && (indices == NULL || workspace == NULL || indices == workspace)) ||
        (n != 0u && n_words > SIZE_MAX / n)) return 0;
    if (k == 0u) return 1;

    size_t threshold;
    if (!monotonic_order_select_lex_u64(raw_words, n_words, n, k - 1u,
                                     &threshold, workspace)) return 0;

    size_t less = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (compare_lex_index(words, n_words, n, i, threshold) < 0) ++less;
    }
    if (less > k) return 0;
    size_t equal_needed = k - less;
    size_t written = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const int comparison = compare_lex_index(words, n_words, n, i, threshold);
        if (comparison < 0) {
            indices[written++] = i;
        } else if (comparison == 0 && equal_needed != 0u) {
            indices[written++] = i;
            --equal_needed;
        }
    }
    if (written != k) return 0;

    size_t *src = indices;
    size_t *dst = workspace;
    for (size_t word = n_words; word-- > 0u;) {
        radix_argsort_word(words + word * n, k, &src, &dst);
    }
    if (src != indices) memcpy(indices, src, k * sizeof(size_t));
    return 1;
}

static inline uint64_t scalar_numeric_key(const void *raw_keys, size_t index,
                                          int is_signed, int descending) {
    uint64_t key;
    if (is_signed) {
        const int64_t value = ((const int64_t *)raw_keys)[index];
        key = ((uint64_t)value) ^ UINT64_C(0x8000000000000000);
    } else {
        key = ((const uint64_t *)raw_keys)[index];
    }
    return descending ? ~key : key;
}

static int select_scalar_numeric(const void *keys, size_t n, size_t rank,
                                 int is_signed, int descending,
                                 size_t *index, size_t *workspace) {
    if (keys == NULL || n == 0u || rank >= n || index == NULL || workspace == NULL) return 0;
    for (size_t i = 0u; i < n; ++i) workspace[i] = i;
    size_t candidates = n;
    size_t selected_rank = rank;
    size_t counts[RADIX_SIZE];
    for (unsigned pass = RADIX_PASSES; pass-- > 0u;) {
        const unsigned shift = pass * RADIX_BITS;
        const size_t buckets = pass == RADIX_PASSES - 1u
                                 ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
        const uint64_t mask = (uint64_t)(buckets - 1u);
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0u; i < candidates; ++i) {
            const uint64_t key = scalar_numeric_key(keys, workspace[i], is_signed, descending);
            ++counts[(key >> shift) & mask];
        }
        size_t bucket = 0u;
        while (bucket < buckets && selected_rank >= counts[bucket]) {
            selected_rank -= counts[bucket];
            ++bucket;
        }
        if (bucket == buckets) return 0;
        size_t written = 0u;
        for (size_t i = 0u; i < candidates; ++i) {
            const size_t candidate = workspace[i];
            const uint64_t key = scalar_numeric_key(keys, candidate, is_signed, descending);
            if (((key >> shift) & mask) == bucket) workspace[written++] = candidate;
        }
        candidates = written;
    }
    if (selected_rank >= candidates) return 0;
    *index = workspace[selected_rank];
    return 1;
}

int monotonic_order_select_u64(const unsigned long long *keys, size_t n, size_t rank,
                           int descending, size_t *index, size_t *workspace) {
    return select_scalar_numeric(keys, n, rank, 0, descending != 0, index, workspace);
}

int monotonic_order_select_i64(const long long *keys, size_t n, size_t rank,
                           int descending, size_t *index, size_t *workspace) {
    return select_scalar_numeric(keys, n, rank, 1, descending != 0, index, workspace);
}

int monotonic_order_minmax_u64(const unsigned long long *keys, size_t n, int descending,
                           size_t *min_index, size_t *max_index) {
    if (keys == NULL || n == 0u || min_index == NULL || max_index == NULL ||
        min_index == max_index) return 0;
    size_t minimum = 0u, maximum = 0u;
    uint64_t min_value = (uint64_t)keys[0], max_value = min_value;
    for (size_t i = 1u; i < n; ++i) {
        const uint64_t value = (uint64_t)keys[i];
        if ((!descending && value < min_value) || (descending && value > min_value)) {
            min_value = value; minimum = i;
        }
        if ((!descending && value >= max_value) || (descending && value <= max_value)) {
            max_value = value; maximum = i;
        }
    }
    *min_index = minimum;
    *max_index = maximum;
    return 1;
}

int monotonic_order_minmax_i64(const long long *keys, size_t n, int descending,
                           size_t *min_index, size_t *max_index) {
    if (keys == NULL || n == 0u || min_index == NULL || max_index == NULL ||
        min_index == max_index) return 0;
    size_t minimum = 0u, maximum = 0u;
    int64_t min_value = (int64_t)keys[0], max_value = min_value;
    for (size_t i = 1u; i < n; ++i) {
        const int64_t value = (int64_t)keys[i];
        if ((!descending && value < min_value) || (descending && value > min_value)) {
            min_value = value; minimum = i;
        }
        if ((!descending && value >= max_value) || (descending && value <= max_value)) {
            max_value = value; maximum = i;
        }
    }
    *min_index = minimum;
    *max_index = maximum;
    return 1;
}

static int try_select_pivot_keys(const uint64_t *encoded, size_t n, uint64_t pivot,
                                 size_t rank, int descending, int nan_last,
                                 size_t *index) {
    if (encoded == NULL || n == 0u || rank >= n || index == NULL) return 0;
    size_t better = 0u;
    size_t equal = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = encoded[i];
        if (key == pivot) {
            ++equal;
        } else if ((!descending && key < pivot) ||
                   (descending && key > pivot && !(nan_last && key == UINT64_MAX))) {
            ++better;
        }
    }
    if (rank < better || rank >= better + equal) return 0;
    size_t offset = rank - better;
    for (size_t i = 0u; i < n; ++i) {
        if (encoded[i] == pivot) {
            if (offset == 0u) { *index = i; return 1; }
            --offset;
        }
    }
    return 0;
}

int monotonic_order_try_select_u64(const unsigned long long *raw_keys, size_t n,
                               unsigned long long raw_pivot, size_t rank,
                               int descending, size_t *index) {
    return try_select_pivot_keys((const uint64_t *)raw_keys, n, (uint64_t)raw_pivot,
                                 rank, descending != 0, 0, index);
}

int monotonic_order_try_select_i64(const long long *raw_keys, size_t n,
                               long long raw_pivot, size_t rank,
                               int descending, size_t *index) {
    if (raw_keys == NULL || n == 0u || rank >= n || index == NULL) return 0;
    const uint64_t pivot = ((uint64_t)(int64_t)raw_pivot) ^ UINT64_C(0x8000000000000000);
    size_t better = 0u, equal = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = ((uint64_t)(int64_t)raw_keys[i]) ^ UINT64_C(0x8000000000000000);
        if (key == pivot) ++equal;
        else if ((!descending && key < pivot) || (descending && key > pivot)) ++better;
    }
    if (rank < better || rank >= better + equal) return 0;
    size_t offset = rank - better;
    for (size_t i = 0u; i < n; ++i) {
        if ((int64_t)raw_keys[i] == (int64_t)raw_pivot) {
            if (offset == 0u) { *index = i; return 1; }
            --offset;
        }
    }
    return 0;
}

int monotonic_order_try_select_f64(const double *values, size_t n, double pivot_value,
                               size_t rank, int descending, size_t *index) {
    if (values == NULL || n == 0u || rank >= n || index == NULL || isnan(pivot_value)) return 0;
    const uint64_t pivot = order_key_u64(pivot_value);
    size_t better = 0u, equal = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = order_key_u64(values[i]);
        if (key == pivot) ++equal;
        else if ((!descending && key < pivot) ||
                 (descending && key > pivot && key != UINT64_MAX)) ++better;
    }
    if (rank < better || rank >= better + equal) return 0;
    size_t offset = rank - better;
    for (size_t i = 0u; i < n; ++i) {
        if (order_key_u64(values[i]) == pivot) {
            if (offset == 0u) { *index = i; return 1; }
            --offset;
        }
    }
    return 0;
}

static int select_float_candidates(const double *values, size_t candidates, size_t rank,
                                   int descending, size_t *workspace, size_t *index) {
    size_t selected_rank = rank;
    size_t counts[RADIX_SIZE];
    for (unsigned pass = RADIX_PASSES; pass-- > 0u;) {
        const unsigned shift = pass * RADIX_BITS;
        const size_t buckets = pass == RADIX_PASSES - 1u
                                 ? ((size_t)1u << (64u - shift)) : RADIX_SIZE;
        const uint64_t mask = (uint64_t)(buckets - 1u);
        memset(counts, 0, buckets * sizeof(size_t));
        for (size_t i = 0u; i < candidates; ++i) {
            uint64_t key = order_key_u64(values[workspace[i]]);
            if (descending) key = ~key;
            ++counts[(key >> shift) & mask];
        }
        size_t bucket = 0u;
        while (bucket < buckets && selected_rank >= counts[bucket]) {
            selected_rank -= counts[bucket];
            ++bucket;
        }
        if (bucket == buckets) return 0;
        size_t written = 0u;
        for (size_t i = 0u; i < candidates; ++i) {
            const size_t candidate = workspace[i];
            uint64_t key = order_key_u64(values[candidate]);
            if (descending) key = ~key;
            if (((key >> shift) & mask) == bucket) workspace[written++] = candidate;
        }
        candidates = written;
    }
    if (selected_rank >= candidates) return 0;
    *index = workspace[selected_rank];
    return 1;
}

int monotonic_order_try_select_range_f64(const double *values, size_t n,
                                     double lower_value, double upper_value,
                                     size_t rank, int descending,
                                     size_t *index, size_t *before,
                                     size_t *candidate_count, size_t *workspace) {
    if (values == NULL || n == 0u || rank >= n || index == NULL || before == NULL ||
        candidate_count == NULL || workspace == NULL || !isfinite(lower_value) ||
        !isfinite(upper_value)) return 0;
    const uint64_t lower = order_key_u64(lower_value);
    const uint64_t upper = order_key_u64(upper_value);
    if (lower > upper) return 0;
    size_t preceding = 0u;
    size_t candidates = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t key = order_key_u64(values[i]);
        if ((!descending && key < lower) ||
            (descending && key > upper && key != UINT64_MAX)) {
            ++preceding;
        } else if (key >= lower && key <= upper) {
            workspace[candidates++] = i;
        }
    }
    *before = preceding;
    *candidate_count = candidates;
    if (rank < preceding || rank >= preceding + candidates) return 0;
    return select_float_candidates(values, candidates, rank - preceding,
                                   descending != 0, workspace, index);
}

typedef struct ByteSegment {
    size_t begin;
    size_t end;
    size_t depth;
} ByteSegment;

static size_t byte_digit(const unsigned char *data, const size_t *offsets,
                         size_t index, size_t depth, int descending) {
    const size_t length = offsets[index + 1u] - offsets[index];
    if (depth >= length) return descending ? 256u : 0u;
    const unsigned value = data[offsets[index] + depth];
    return descending ? (size_t)(255u - value) : (size_t)(value + 1u);
}

int monotonic_order_argsort_bytes(const unsigned char *data, size_t data_size,
                              const size_t *offsets, size_t n, int descending,
                              size_t *indices, size_t *workspace) {
    if ((n != 0u && (offsets == NULL || indices == NULL || workspace == NULL)) ||
        indices == workspace || (data_size != 0u && data == NULL)) return 0;
    if (n == 0u) return 1;
    if (offsets[0] != 0u || offsets[n] > data_size) return 0;
    for (size_t i = 0u; i < n; ++i) {
        if (offsets[i] > offsets[i + 1u]) return 0;
        indices[i] = i;
    }

    size_t capacity = 64u;
    size_t stack_size = 0u;
    ByteSegment *stack = (ByteSegment *)malloc(capacity * sizeof(*stack));
    if (stack == NULL) return 0;
    stack[stack_size++] = (ByteSegment){0u, n, 0u};

    while (stack_size != 0u) {
        const ByteSegment segment = stack[--stack_size];
        const size_t length = segment.end - segment.begin;
        if (length < 2u) continue;
        size_t counts[257] = {0u};
        for (size_t pos = segment.begin; pos < segment.end; ++pos) {
            ++counts[byte_digit(data, offsets, indices[pos], segment.depth, descending)];
        }
        size_t starts[257];
        size_t cursor = segment.begin;
        for (size_t bucket = 0u; bucket < 257u; ++bucket) {
            starts[bucket] = cursor;
            cursor += counts[bucket];
        }
        size_t write[257];
        memcpy(write, starts, sizeof(write));
        for (size_t pos = segment.begin; pos < segment.end; ++pos) {
            const size_t index = indices[pos];
            const size_t digit = byte_digit(data, offsets, index, segment.depth, descending);
            workspace[write[digit]++] = index;
        }
        memcpy(indices + segment.begin, workspace + segment.begin, length * sizeof(size_t));

        const size_t terminal = descending ? 256u : 0u;
        for (size_t bucket = 0u; bucket < 257u; ++bucket) {
            if (bucket == terminal || counts[bucket] < 2u) continue;
            if (stack_size == capacity) {
                if (capacity > SIZE_MAX / (2u * sizeof(*stack))) {
                    free(stack);
                    return 0;
                }
                capacity *= 2u;
                ByteSegment *grown = (ByteSegment *)realloc(stack, capacity * sizeof(*stack));
                if (grown == NULL) {
                    free(stack);
                    return 0;
                }
                stack = grown;
            }
            stack[stack_size++] = (ByteSegment){starts[bucket],
                                                starts[bucket] + counts[bucket],
                                                segment.depth + 1u};
        }
    }
    free(stack);
    return 1;
}

int monotonic_order_hilbert2d_u64(const unsigned long long *raw_x,
                              const unsigned long long *raw_y,
                              size_t n, unsigned bits,
                              unsigned long long *raw_out) {
    if (bits == 0u || bits > 32u ||
        (n != 0u && (raw_x == NULL || raw_y == NULL || raw_out == NULL))) return 0;
    const uint64_t *xs = (const uint64_t *)raw_x;
    const uint64_t *ys = (const uint64_t *)raw_y;
    uint64_t *out = (uint64_t *)raw_out;
    const uint64_t side = UINT64_C(1) << bits;
    const uint64_t maximum = side - 1u;
    for (size_t i = 0u; i < n; ++i) {
        uint64_t x = xs[i];
        uint64_t y = ys[i];
        if (x > maximum || y > maximum) return 0;
        uint64_t distance = 0u;
        for (uint64_t scale = side >> 1u; scale != 0u; scale >>= 1u) {
            const uint64_t rx = (x & scale) != 0u;
            const uint64_t ry = (y & scale) != 0u;
            distance += scale * scale * ((3u * rx) ^ ry);
            if (ry == 0u) {
                if (rx != 0u) {
                    x = maximum - x;
                    y = maximum - y;
                }
                const uint64_t swap = x;
                x = y;
                y = swap;
            }
        }
        out[i] = distance;
    }
    return 1;
}
