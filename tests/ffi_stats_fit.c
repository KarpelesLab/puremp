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
    puremp_distribution_free(model);
    assert(number(mu) == 2);

    const uint64_t counts[] = {1, 3};
    PurempDiscrete *bin = puremp_discrete_fit_binomial(counts, 2, 4, 80);
    assert(number(puremp_discrete_parameter(bin, 0)) == 0.5);
    assert(number(puremp_discrete_parameter(bin, 1)) == 4);
    assert(!puremp_discrete_parameter(bin, 2));
    puremp_discrete_free(bin);
    assert(!puremp_discrete_fit_binomial(counts, 2, 2, 80));
    assert(!puremp_discrete_fit_negative_binomial(counts, 2, NULL, 80));
    assert(!puremp_discrete_fit_hypergeometric(NULL, 2, 10, 5));
    assert(!puremp_discrete_fit_poisson(counts, SIZE_MAX, 80));

    assert(!puremp_multinomial_new(4, samples, 2));
    PurempMultinomial *m = puremp_multinomial_from_weights(4, samples, 2);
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
