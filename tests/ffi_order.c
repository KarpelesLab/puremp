/* Order queries retain their shapes and results own their storage. */
#include "puremp.h"
#include <assert.h>

static void value(PurempFloat *actual, double expected) {
    assert(actual && puremp_float_to_double(actual) == expected);
    puremp_float_free(actual);
}

static void count(PurempInt *actual, int64_t expected) {
    PurempInt *ref = puremp_int_from_i64(expected);
    assert(actual && ref && puremp_int_cmp(actual, ref) == 0);
    puremp_int_free(ref);
    puremp_int_free(actual);
}

int main(void) {
    PurempFloat *a = puremp_float_from_double(1, 100);
    PurempFloat *b = puremp_float_from_double(5, 100);
    PurempFloat *c = puremp_float_from_double(9, 100);
    PurempFloat *q = puremp_float_from_double(0.5, 100);
    PurempRat *r = puremp_rat_from_str("9/4");
    value(puremp_float_sqrt_rational(r, 60, 0), 1.5);
    value(puremp_float_sqrt_ratio(c, a, 60, 0), 3);
    value(puremp_float_midpoint(a, c, 60, 0), 5);
    value(puremp_float_lerp(a, c, q, 60, 0), 5);
    assert(!puremp_float_lerp(a, c, NULL, 60, 0));
    assert(!puremp_float_midpoint(a, b, 60, 5));
    assert(!puremp_float_sqrt_rational(r, 0, 0));
    puremp_rat_free(r);
    const PurempFloat *data[] = {a, b, a, c};
    const PurempFloat *probs[] = {q, a};
    PurempFMatrix *xs = puremp_fmatrix_new(2, 2, data, 4);
    PurempFMatrix *qs = puremp_fmatrix_new(1, 2, probs, 2);
    value(puremp_float_mean(data, 4, 80, 0), 4);
    value(puremp_float_mean_square(data, 4, 80, 0), 27);
    value(puremp_float_root_mean_square(data, 4, 2, 3), 4);
    value(puremp_float_mean_parallel(data, 4, 80, 0, 0), 4);
    value(puremp_float_mean_square_parallel(data, 4, 80, 0, 0), 27);
    value(puremp_float_root_mean_square_parallel(data, 4, 2, 2, 0), 6);
    value(puremp_fmatrix_mean_square(xs, 64), 27);
    value(puremp_fmatrix_root_mean_square(xs, 2), 6);
    assert(!puremp_float_mean(NULL, 0, 80, 0));
    assert(!puremp_float_mean_square(data, 4, 80, 5));
    assert(!puremp_float_root_mean_square_parallel(NULL, 1, 80, 0, 0));
    assert(!puremp_fmatrix_quantiles(xs, qs, -1, 80, 0));
    assert(!puremp_fmatrix_quantiles(xs, xs, 0, 80, 0));
    assert(!puremp_fmatrix_quantiles(xs, qs, 0, 80, 5));
    assert(!puremp_fmatrix_rank_data(xs, 5, 80));
    assert(!puremp_fmatrix_kendall_counts(xs, qs));
    assert(!puremp_fmatrix_spearman_correlation(xs, qs, 80));
    assert(!puremp_empirical_new(NULL));
    PurempFMatrix *linear = puremp_fmatrix_quantiles(xs, qs, PUREMP_QUANTILE_LINEAR, 80, 0);
    PurempFMatrix *ranks = puremp_fmatrix_rank_data(xs, PUREMP_TIES_AVERAGE, 80);
    PurempEmpirical *e = puremp_empirical_new(xs);
    PurempKendall *k = puremp_fmatrix_kendall_counts(xs, xs);
    value(puremp_fmatrix_spearman_correlation(xs, xs, 80), 1);
    puremp_fmatrix_free(xs);
    assert(e && k && linear && ranks);
    assert(puremp_fmatrix_rows(linear) == 1 && puremp_fmatrix_cols(linear) == 2);
    value(puremp_fmatrix_get(linear, 0, 0), 3);
    value(puremp_fmatrix_get(linear, 0, 1), 9);
    assert(puremp_fmatrix_rows(ranks) == 2 && puremp_fmatrix_cols(ranks) == 2);
    value(puremp_fmatrix_get(ranks, 1, 0), 1.5);
    count(puremp_kendall_concordant(k), 5);
    count(puremp_kendall_discordant(k), 0);
    count(puremp_kendall_tied_x(k), 0);
    count(puremp_kendall_tied_y(k), 0);
    count(puremp_kendall_tied_both(k), 1);
    value(puremp_kendall_tau_b(k, 80), 1);
    value(puremp_kendall_gamma(k, 80), 1);
    value(puremp_kendall_tau_a(k, 2), 0.75);
    puremp_kendall_free(k);
    value(puremp_empirical_pmf(e, a, 80, 0), 0.5);
    value(puremp_empirical_cdf(e, a, 80, 0), 0.5);
    value(puremp_empirical_sf(e, b, 80, 0), 0.25);
    value(puremp_empirical_quantile(e, q, 80, 0), 1);
    value(puremp_empirical_isf(e, q, 80, 0), 1);
    value(puremp_empirical_median(e, 80), 3);
    value(puremp_empirical_interquartile_range(e, 80), 5);
    value(puremp_empirical_median_absolute_deviation(e, 80), 2);
    value(puremp_empirical_trimmed_mean(e, 1, 80), 3);
    assert(!puremp_empirical_trimmed_mean(e, 2, 80));
    assert(!puremp_empirical_isf(e, b, 80, 0));
    assert(!puremp_empirical_cdf(e, a, 80, -1));
    PurempFMatrix *values = puremp_empirical_values(e);
    PurempFMatrix *summary = puremp_empirical_five_number_summary(e, 80);
    PurempFMatrix *steps = puremp_empirical_quantiles(e, qs, PUREMP_QUANTILE_INVERTED_CDF, 80, 0);
    puremp_empirical_free(e);
    puremp_fmatrix_free(qs);
    value(puremp_fmatrix_get(values, 1, 0), 1);
    value(puremp_fmatrix_get(summary, 3, 0), 6);
    value(puremp_fmatrix_get(steps, 0, 0), 1);
    value(puremp_fmatrix_get(steps, 0, 1), 9);
    puremp_fmatrix_free(steps);
    puremp_fmatrix_free(values);
    puremp_fmatrix_free(summary);
    puremp_fmatrix_free(linear);
    puremp_fmatrix_free(ranks);
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(c);
    puremp_float_free(q);
    puremp_kendall_free(NULL);
    puremp_empirical_free(NULL);
    return 0;
}
