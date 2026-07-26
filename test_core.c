#include "monotonic_order.h"
#include "ideal_order.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned long long key; size_t index; } LabeledKey;

static int compare_labeled_key(const void *lhs, const void *rhs) {
    const LabeledKey *a = (const LabeledKey *)lhs;
    const LabeledKey *b = (const LabeledKey *)rhs;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return a->index < b->index ? -1 : (a->index > b->index ? 1 : 0);
}

/* Independent O(n log n) stable-by-construction reference: qsort with the
   original index as an explicit tiebreaker reproduces the same order a
   stable sort would, without depending on the radix implementation. */
static void reference_stable_argsort(const unsigned long long *keys, size_t n,
                                     size_t *out) {
    LabeledKey *labeled = (LabeledKey *)malloc(n * sizeof(*labeled));
    assert(labeled != NULL);
    for (size_t i = 0; i < n; ++i) { labeled[i].key = keys[i]; labeled[i].index = i; }
    qsort(labeled, n, sizeof(*labeled), compare_labeled_key);
    for (size_t i = 0; i < n; ++i) out[i] = labeled[i].index;
    free(labeled);
}

/* Large-N, duplicate-heavy inputs exercise the OpenMP-parallel radix passes
   (threshold n >= 262144) and prove they stay bit-identical to an
   independent stable reference, not just to the serial radix path. */
static void test_large_scale_parallel_argsort_matches_reference(void) {
    const size_t n = 300000u;
    unsigned long long *keys = (unsigned long long *)malloc(n * sizeof(*keys));
    unsigned long long *words = (unsigned long long *)malloc(2u * n * sizeof(*words));
    size_t *permutation = (size_t *)malloc(n * sizeof(*permutation));
    size_t *workspace = (size_t *)malloc(n * sizeof(*workspace));
    size_t *expected = (size_t *)malloc(n * sizeof(*expected));
    assert(keys && words && permutation && workspace && expected);

    unsigned long long state = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        keys[i] = (state >> 33) % 97u; /* small alphabet: many duplicates */
        words[i] = keys[i] % 5u;             /* most-significant word: coarser */
        words[n + i] = keys[i];              /* least-significant word: finer */
    }

    assert(monotonic_order_argsort_u64(keys, n, permutation, workspace));
    reference_stable_argsort(keys, n, expected);
    assert(memcmp(permutation, expected, n * sizeof(size_t)) == 0);

    assert(monotonic_order_lexargsort_u64(words, 2u, n, permutation, workspace));
    /* Independent reference for the two-word lexicographic composite: sort
       by (words[0], words[1]) with the original index as the final tiebreaker. */
    {
        LabeledKey *labeled = (LabeledKey *)malloc(n * sizeof(*labeled));
        assert(labeled != NULL);
        for (size_t i = 0; i < n; ++i) {
            labeled[i].key = words[i] * 100000ULL + words[n + i];
            labeled[i].index = i;
        }
        qsort(labeled, n, sizeof(*labeled), compare_labeled_key);
        for (size_t i = 0; i < n; ++i) expected[i] = labeled[i].index;
        free(labeled);
    }
    assert(memcmp(permutation, expected, n * sizeof(size_t)) == 0);

    free(keys); free(words); free(permutation); free(workspace); free(expected);
}

/* The cache-aware two-level argsort engages at n >= 32768 (serial builds
   and, in OpenMP builds, the 32768..262143 window). A stable sort has a
   unique correct permutation, so reference equality on every adversarial
   shape IS bit-identity with the flat path. Shapes stress the MSD
   partition: all-equal keys (one bucket holds everything), keys sharing
   the top bits (one hot bucket), heavy duplicates, and strict descending. */
static void test_two_level_argsort_adversarial_shapes(void) {
    const size_t n = 40000u;
    unsigned long long *keys = (unsigned long long *)malloc(n * sizeof(*keys));
    size_t *permutation = (size_t *)malloc(n * sizeof(*permutation));
    size_t *workspace = (size_t *)malloc(n * sizeof(*workspace));
    size_t *expected = (size_t *)malloc(n * sizeof(*expected));
    assert(keys && permutation && workspace && expected);
    assert(monotonic_order_argsort_path(n) != 0); /* not the flat path */
    assert(monotonic_order_argsort_path(1000u) == 0);

    unsigned long long state = 0x243F6A8885A308D3ULL;
    for (int shape = 0; shape < 4; ++shape) {
        for (size_t i = 0; i < n; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            switch (shape) {
            case 0: keys[i] = 42u; break;                       /* all equal */
            case 1: keys[i] = 0xFFFF000000000000ULL |
                              ((state >> 33) & 0xFFFFFULL); break; /* one hot MSD bucket */
            case 2: keys[i] = (state >> 33) % 13u; break;       /* heavy duplicates */
            default: keys[i] = (unsigned long long)(n - i); break; /* descending */
            }
        }
        assert(monotonic_order_argsort_u64(keys, n, permutation, workspace));
        reference_stable_argsort(keys, n, expected);
        assert(memcmp(permutation, expected, n * sizeof(size_t)) == 0);
    }
    free(keys); free(permutation); free(workspace); free(expected);
}

static int compare_double_value(const void *a, const void *b) {
    const double da = *(const double *)a, db = *(const double *)b;
    return da < db ? -1 : (da > db ? 1 : 0);
}

/* Two-level float64 sort (n >= 32768, non-NaN serial path) against qsort. */
static void test_two_level_value_sort_matches_reference(void) {
    const size_t n = 40000u;
    double *values = (double *)malloc(n * sizeof(double));
    double *out = (double *)malloc(n * sizeof(double));
    double *workspace = (double *)malloc(n * sizeof(double));
    double *expected = (double *)malloc(n * sizeof(double));
    assert(values && out && workspace && expected);
    unsigned long long state = 0x452821E638D01377ULL;
    for (int shape = 0; shape < 3; ++shape) {
        for (size_t i = 0; i < n; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            switch (shape) {
            case 0: values[i] = (double)((state >> 33) % 13u) + 0.5; break;
            case 1: values[i] = 1e300 + (double)(state >> 40); break;
            default: values[i] = (double)(state >> 33) * 1e-6 - 1000.0; break;
            }
        }
        memcpy(expected, values, n * sizeof(double));
        qsort(expected, n, sizeof(double), compare_double_value);
        assert(monotonic_order_sort(values, n, out, workspace));
        assert(memcmp(out, expected, n * sizeof(double)) == 0);
    }
    free(values); free(out); free(workspace); free(expected);
}

/* Two-level multiword lexargsort (n >= 32768 serial) against the labelled
   reference; the wide workspace holds n_words*n bucket-grouped words. */
static void test_two_level_lexargsort_matches_reference(void) {
    const size_t n = 40000u;
    unsigned long long *words = (unsigned long long *)malloc(2u * n * sizeof(*words));
    size_t *permutation = (size_t *)malloc(n * sizeof(*permutation));
    size_t *workspace = (size_t *)malloc(2u * n * sizeof(*workspace));
    size_t *expected = (size_t *)malloc(n * sizeof(*expected));
    assert(words && permutation && workspace && expected);
    unsigned long long state = 0x13198A2E03707344ULL;
    for (size_t i = 0; i < n; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        words[i] = (state >> 33) % 5u;       /* coarse most-significant word */
        words[n + i] = (state >> 13) % 97u;  /* finer least-significant word */
    }
    assert(monotonic_order_lexargsort_two_level_u64(words, 2u, n,
                                                    permutation, workspace));
    {
        LabeledKey *labeled = (LabeledKey *)malloc(n * sizeof(*labeled));
        assert(labeled != NULL);
        for (size_t i = 0; i < n; ++i) {
            labeled[i].key = words[i] * 100000ULL + words[n + i];
            labeled[i].index = i;
        }
        qsort(labeled, n, sizeof(*labeled), compare_labeled_key);
        for (size_t i = 0; i < n; ++i) expected[i] = labeled[i].index;
        free(labeled);
    }
    assert(memcmp(permutation, expected, n * sizeof(size_t)) == 0);
    /* all-equal most-significant word: everything lands in one bucket */
    for (size_t i = 0; i < n; ++i) words[i] = 7u;
    assert(monotonic_order_lexargsort_two_level_u64(words, 2u, n,
                                                    permutation, workspace));
    {
        LabeledKey *labeled = (LabeledKey *)malloc(n * sizeof(*labeled));
        assert(labeled != NULL);
        for (size_t i = 0; i < n; ++i) {
            labeled[i].key = words[n + i];
            labeled[i].index = i;
        }
        qsort(labeled, n, sizeof(*labeled), compare_labeled_key);
        for (size_t i = 0; i < n; ++i) expected[i] = labeled[i].index;
        free(labeled);
    }
    assert(memcmp(permutation, expected, n * sizeof(size_t)) == 0);
    free(words); free(permutation); free(workspace); free(expected);
}

int main(void) {
    test_two_level_value_sort_matches_reference();
    test_two_level_lexargsort_matches_reference();
    test_large_scale_parallel_argsort_matches_reference();
    test_two_level_argsort_adversarial_shapes();
    const size_t n = 10000u;
    double *x = malloc(n * sizeof(double));
    double *out = malloc(n * sizeof(double));
    double *tmp = malloc(n * sizeof(double));
    assert(x && out && tmp);
    for (size_t i = 0; i < n; ++i) x[i] = sin((double)i) * (double)(i % 97u);
    MonotonicOrder *order = monotonic_order_create(x, n, 128u);
    assert(order != NULL);
    IdealOrder *legacy_order = ideal_order_create(x, n, 128u);
    assert(legacy_order != NULL);
    assert(ideal_order_bins(legacy_order) == 128u);
    ideal_order_destroy(legacy_order);
    assert(monotonic_order_storage_bytes(order) < 4096u);
    assert(monotonic_order_sort(x, n, out, tmp));
    assert(monotonic_order_is_sorted(out, n));
    const unsigned long long keys[] = {3u, 1u, 3u, 2u, 1u};
    size_t permutation[5], index_workspace[5];
    assert(monotonic_order_argsort_u64(keys, 5u, permutation, index_workspace));
    const size_t expected[] = {1u, 4u, 3u, 0u, 2u};
    for (size_t i = 0; i < 5u; ++i) assert(permutation[i] == expected[i]);
    size_t scalar_selected = 99u;
    for (size_t rank = 0u; rank < 5u; ++rank) {
        assert(monotonic_order_select_u64(keys, 5u, rank, 0,
                                       &scalar_selected, index_workspace));
        assert(scalar_selected == expected[rank]);
    }
    size_t scalar_min = 99u, scalar_max = 99u;
    assert(monotonic_order_minmax_u64(keys, 5u, 0, &scalar_min, &scalar_max));
    assert(scalar_min == 1u && scalar_max == 2u);
    assert(monotonic_order_try_select_u64(keys, 5u, 3u, 3u, 0, &scalar_selected));
    assert(scalar_selected == 0u);
    assert(monotonic_order_try_select_u64(keys, 5u, 3u, 4u, 0, &scalar_selected));
    assert(scalar_selected == 2u);
    assert(!monotonic_order_try_select_u64(keys, 5u, 3u, 2u, 0, &scalar_selected));
    const long long signed_keys[] = {-1, 7, -5, 7, 0};
    const size_t signed_expected[] = {2u, 0u, 4u, 1u, 3u};
    for (size_t rank = 0u; rank < 5u; ++rank) {
        assert(monotonic_order_select_i64(signed_keys, 5u, rank, 0,
                                       &scalar_selected, index_workspace));
        assert(scalar_selected == signed_expected[rank]);
    }
    assert(monotonic_order_minmax_i64(signed_keys, 5u, 0, &scalar_min, &scalar_max));
    assert(scalar_min == 2u && scalar_max == 3u);
    assert(monotonic_order_try_select_i64(signed_keys, 5u, 7, 4u, 0, &scalar_selected));
    assert(scalar_selected == 3u);
    const double zero_keys[] = {-0.0, 0.0, -0.0, 1.0};
    assert(monotonic_order_try_select_f64(zero_keys, 4u, -0.0, 1u, 0,
                                       &scalar_selected));
    assert(scalar_selected == 2u);
    assert(!monotonic_order_try_select_f64(zero_keys, 4u, -0.0, 2u, 0,
                                        &scalar_selected));
    const double range_keys[] = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0};
    size_t range_workspace[7];
    size_t before = 99u, candidates = 99u;
    assert(monotonic_order_try_select_range_f64(range_keys, 7u, -1.0, 1.0,
                                             3u, 0, &scalar_selected, &before,
                                             &candidates, range_workspace));
    assert(scalar_selected == 3u && before == 2u && candidates == 3u);
    assert(monotonic_order_try_select_range_f64(range_keys, 7u, 1.0, 2.0,
                                             1u, 1, &scalar_selected, &before,
                                             &candidates, range_workspace));
    assert(scalar_selected == 5u && before == 1u && candidates == 2u);
    assert(!monotonic_order_try_select_range_f64(range_keys, 7u, 1.0, 2.0,
                                              0u, 0, &scalar_selected, &before,
                                              &candidates, range_workspace));
    const unsigned long long words[] = {
        1u, 0u, 1u, 0u, 1u,
        2u, 3u, 1u, 3u, 1u
    };
    assert(monotonic_order_lexargsort_u64(words, 2u, 5u, permutation, index_workspace));
    const size_t lex_expected[] = {1u, 3u, 2u, 4u, 0u};
    for (size_t i = 0; i < 5u; ++i) assert(permutation[i] == lex_expected[i]);
    size_t selected = 99u;
    for (size_t rank = 0u; rank < 5u; ++rank) {
        assert(monotonic_order_select_lex_u64(words, 2u, 5u, rank,
                                           &selected, index_workspace));
        assert(selected == lex_expected[rank]);
    }
    size_t min_index = 99u, max_index = 99u;
    assert(monotonic_order_minmax_lex_u64(words, 2u, 5u, &min_index, &max_index));
    assert(min_index == 1u);
    assert(max_index == 0u); /* first stable occurrence of key (1,2) */
    for (size_t k = 0u; k <= 5u; ++k) {
        assert(monotonic_order_bottom_k_lex_u64(words, 2u, 5u, k,
                                             permutation, index_workspace));
        for (size_t i = 0u; i < k; ++i) assert(permutation[i] == lex_expected[i]);
    }
    const unsigned char text[] = {'b', 'a', 'a', 'a', 'b'};
    const size_t offsets[] = {0u, 1u, 2u, 4u, 5u}; /* b, a, aa, b */
    size_t text_permutation[4], text_workspace[4];
    assert(monotonic_order_argsort_bytes(text, sizeof(text), offsets, 4u, 0,
                                     text_permutation, text_workspace));
    const size_t text_expected[] = {1u, 2u, 0u, 3u};
    for (size_t i = 0; i < 4u; ++i) assert(text_permutation[i] == text_expected[i]);
    const unsigned long long hx[] = {0u, 0u, 1u, 1u};
    const unsigned long long hy[] = {0u, 1u, 0u, 1u};
    unsigned long long hd[4];
    assert(monotonic_order_hilbert2d_u64(hx, hy, 4u, 1u, hd));
    const unsigned long long hd_expected[] = {0u, 1u, 3u, 2u};
    for (size_t i = 0; i < 4u; ++i) assert(hd[i] == hd_expected[i]);
    monotonic_order_destroy(order);
    free(tmp); free(out); free(x);
    return 0;
}
