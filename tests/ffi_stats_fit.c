#include <assert.h>
#include <math.h>
#include "puremp.h"

static double number(PurempFloat *x) {
    assert(x);
    double value = puremp_float_to_double(x);
    puremp_float_free(x);
    return value;
}

int main(void) {
    PurempFloat *a = puremp_float_from_double(1, 80);
    PurempFloat *b = puremp_float_from_double(3, 80);
    const PurempFloat *samples[] = {a, b, NULL};
    assert(!puremp_distribution_fit_normal(samples, 3, 80));
    assert(!puremp_distribution_fit_normal(NULL, 2, 80));
    assert(!puremp_distribution_fit_normal(samples, SIZE_MAX, 80));
    assert(!puremp_distribution_fit_normal(samples, 2, 0));
    assert(!puremp_distribution_fit_normal(samples, 0, 80));
    PurempDistribution *model = puremp_distribution_fit_normal(samples, 2, 80);
    assert(model && !puremp_distribution_parameter(model, 2));
    PurempFloat *mu = puremp_distribution_parameter(model, 0);
    assert(number(puremp_distribution_parameter(model, 1)) == 1);
    assert(number(puremp_distribution_cdf(model, mu, 80)) == 0.5);
    PurempSeedRng *rng = puremp_rng_new(42), *copy = puremp_rng_clone(rng);
    assert(!puremp_rng_clone(NULL) && !puremp_distribution_sample(model, NULL, 80));
    assert(number(puremp_distribution_sample(model, rng, 80)) ==
           number(puremp_distribution_sample(model, copy, 80)));
    puremp_distribution_free(model);
    assert(number(mu) == 2);

    const uint64_t counts[] = {1, 3};
    PurempDiscrete *bin = puremp_discrete_fit_binomial(counts, 2, 4, 80);
    assert(number(puremp_discrete_parameter(bin, 0)) == 0.5);
    assert(number(puremp_discrete_parameter(bin, 1)) == 4);
    assert(!puremp_discrete_parameter(bin, 2));
    PurempInt *count = puremp_discrete_sample(bin, rng, 80);
    assert(count);
    puremp_int_free(count);
    puremp_discrete_free(bin);
    assert(!puremp_discrete_fit_binomial(counts, 2, 2, 80));
    assert(!puremp_discrete_fit_negative_binomial(counts, 2, NULL, 80));
    assert(!puremp_discrete_fit_hypergeometric(NULL, 2, 10, 5));
    assert(!puremp_discrete_fit_poisson(counts, SIZE_MAX, 80));

    assert(!puremp_multinomial_new(4, samples, 2));
    PurempMultinomial *m = puremp_multinomial_from_weights(4, samples, 2);
    uint64_t out[] = {99, 99};
    assert(!puremp_multinomial_sample(m, rng, 80, out, 1) && out[0] == 99);
    assert(!puremp_multinomial_sample(m, rng, 80, NULL, 2));
    assert(puremp_multinomial_sample(m, rng, 80, out, 2) && out[0] + out[1] == 4);

    PurempFloat *level = puremp_float_from_double(0.95, 80);
    assert(!puremp_bootstrap_mean_interval(samples, 2, level, 1, 80, rng, 1));
    PurempConfidence *ci = puremp_bootstrap_mean_interval(samples, 2, level, 64, 80, copy, 0);
    assert(number(puremp_confidence_lower(ci)) == 1);
    assert(number(puremp_confidence_upper(ci)) == 3);
    puremp_confidence_free(ci);
    puremp_float_free(level);
    puremp_rng_free(rng);
    puremp_rng_free(copy);

    const PurempFloat *ys[] = {b, a};
    assert(!puremp_regression_fit(samples, NULL, 2, 80));
    PurempRegression *fit = puremp_regression_fit(samples, ys, 2, 80);
    assert(number(puremp_regression_slope(fit)) == -1);
    assert(number(puremp_regression_intercept(fit)) == 4);
    assert(number(puremp_regression_predict(fit, b, 80)) == 1);
    puremp_regression_free(fit);

    PurempPairStream *empty = puremp_pair_stream_new(80);
    PurempPairStream *left = puremp_pair_stream_push(empty, a, b);
    PurempPairStream *right = puremp_pair_stream_push(empty, b, a);
    PurempPairStream *both = puremp_pair_stream_merge(left, right);
    assert(!puremp_pair_stream_count(empty) && puremp_pair_stream_count(left) == 1);
    assert(!puremp_pair_stream_correlation(left));
    assert(number(puremp_pair_stream_correlation(both)) == -1);
    PurempStream *x = puremp_pair_stream_x(both);
    puremp_pair_stream_free(both);
    puremp_pair_stream_free(right);
    puremp_pair_stream_free(left);
    puremp_pair_stream_free(empty);
    assert(puremp_stream_count(x) == 2 && number(puremp_stream_mean(x)) == 2);
    assert(number(puremp_stream_sample_variance(x)) == 2);
    puremp_stream_free(x);
    puremp_float_free(a);
    puremp_float_free(b);
    assert(number(puremp_multinomial_probability(m, 1, 80)) == 0.75);
    assert(!puremp_multinomial_probability(m, 2, 80));
    assert(!puremp_multinomial_pmf(m, counts, 1, 80, 0));
    assert(!puremp_multinomial_pmf(m, counts, 2, 80, -1));
    assert(number(puremp_multinomial_pmf(m, counts, 2, 80, 0)) == 27.0 / 64.0);
    puremp_multinomial_free(m);
    m = puremp_multinomial_fit(counts, 2);
    assert(number(puremp_multinomial_logpmf(m, counts, 2, 80, 0)) == log(27.0 / 64.0));
    puremp_multinomial_free(m);
    puremp_multinomial_free(NULL);
}
