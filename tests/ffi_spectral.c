/* Check ownership, finite estimates and smoothed comparisons. */
#include "puremp.h"
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

static double value(PurempFloat *x) {
    assert(x);
    double y = puremp_float_to_double(x);
    puremp_float_free(x);
    return y;
}

static double lower(PurempInterval *x) {
    assert(x);
    double y = value(puremp_interval_lower(x));
    puremp_interval_free(x);
    return y;
}

static double component(PurempComplexInterval *z, int imag) {
    assert(z);
    PurempInterval *a = imag ? puremp_complex_interval_imag(z) : puremp_complex_interval_real(z);
    puremp_complex_interval_free(z);
    return lower(a);
}

static void verify(PurempZeroTable *t, int character, const PurempFloat *height,
                   const PurempFloat *zero) {
    size_t n = character ? 4 : 1;
    assert(puremp_zero_table_len(t) == n);
    assert(puremp_zero_table_precision(t) == 80);
    assert(!puremp_zero_table_get(t, n));
    assert(!puremp_zero_table_complete_through(t));
    assert(!puremp_zero_table_certified_through(t, height, 0));
    PurempZeroTable *copy = puremp_zero_table_certified_through(t, height, 1024);
    assert(copy && !puremp_zero_table_complete_through(t));
    puremp_zero_table_free(t);
    assert(value(puremp_zero_table_complete_through(copy)) == puremp_float_to_double(height));
    assert(lower(puremp_zero_table_remaining_reciprocal_mass(copy)) > 0);
    assert(component(puremp_zero_table_exponential_sum(copy, zero), 0) == n);
    assert(!puremp_zero_table_landau_sum(copy, height, 1));
    double a = component(puremp_zero_table_landau_sum(copy, height, 2), character);
    assert(a > 0);
    assert(!puremp_zero_table_landau_coefficients(copy, height, 4, 1));
    PurempComplexIntervalList *v = puremp_zero_table_landau_coefficients(copy, height, 2, 4);
    assert(puremp_complex_interval_list_len(v) == 4);
    assert(!puremp_complex_interval_list_get(v, 4));
    PurempComplexInterval *z = puremp_complex_interval_list_get(v, 0);
    puremp_complex_interval_list_free(v);
    double coefficient = component(z, character);
    assert(coefficient * 0.69 < a && coefficient * 0.70 > a);

    assert(!puremp_zero_table_compare(copy, 1, 4, 64));
    assert(!puremp_zero_table_compare_powers(copy, 3, 4, 3, 64));
    PurempWeilComparisonList *series = puremp_zero_table_compare_powers(copy, 3, 3, 5, 64);
    assert(puremp_weil_comparison_list_len(series) == 3);
    assert(!puremp_weil_comparison_list_get(series, 3));
    PurempWeilComparison *middle = puremp_weil_comparison_list_get(series, 1);
    puremp_weil_comparison_list_free(series);
    PurempWeilComparison *c = puremp_zero_table_compare(copy, 3, 4, 64);
    puremp_zero_table_free(copy);
    assert(c);
    assert((lower(puremp_weil_comparison_poles(c)) == 0) == character);
    assert(lower(puremp_weil_comparison_archimedean(c)) > 0);
    assert(value(puremp_weil_comparison_prime_tail(c)) > 0);
    assert(value(puremp_weil_comparison_zero_tail(c)) > 0);
    double finite = component(puremp_weil_comparison_primes(c), 0);
    assert(component(puremp_weil_comparison_primes(middle), 0) == finite);
    puremp_weil_comparison_free(middle);
    assert(component(puremp_weil_comparison_zeros(c), 0) != 0);
    double a1 = component(puremp_weil_comparison_arithmetic(c), 0);
    double a2 = component(puremp_weil_comparison_spectral(c), 0);
    PurempComplexInterval *both = puremp_weil_comparison_intersection(c);
    puremp_weil_comparison_free(c);
    assert(component(both, 0) == (a1 > a2 ? a1 : a2));
    if (!character) {
        PurempDirichletSeries *s = puremp_dirichlet_series_zeta(64);
        assert(lower(puremp_dirichlet_series_weil_sum(s, 3, 4, 80)) == finite);
        PurempIntervalList *row = puremp_dirichlet_series_weil_sums(s, 3, 3, 5, 80);
        assert(puremp_interval_list_len(row) == 3);
        assert(lower(puremp_interval_list_get(row, 1)) == finite);
        puremp_interval_list_free(row);
        puremp_dirichlet_series_free(s);
    }
}

static void recover(const PurempFloat *zero, const PurempFloat *tol) {
    PurempFloat *h = puremp_float_from_double(64, 80);
    PurempInterval *window = puremp_interval_new(zero, h, 80);
    PurempZeroTable *table = puremp_zeta_zero_table_isolate(window, tol, 2048);
    PurempZeroTable *complete = puremp_zero_table_certified_through(table, h, 512);
    PurempMangoldtPlan *plan = puremp_zero_table_mangoldt_plan(complete);
    puremp_zero_table_free(complete);
    puremp_zero_table_free(table);
    puremp_interval_free(window);
    puremp_float_free(h);
    assert(plan && !puremp_mangoldt_plan_suggested_order(plan, 1));
    assert(!puremp_mangoldt_plan_recover(plan, 2, 3));
    uint32_t n = puremp_mangoldt_plan_suggested_order(plan, 2);
    double bound = value(puremp_mangoldt_plan_zero_tail_bound(plan, 2, n));
    PurempMangoldtRecovery *r = puremp_mangoldt_plan_recover(plan, 2, n);
    PurempMangoldtRecovery *far = puremp_mangoldt_plan_recover(plan, 125, 2);
    assert(!puremp_mangoldt_plan_resolve(plan, 0));
    PurempMangoldtCoefficient *x = puremp_mangoldt_plan_resolve(plan, 125);
    puremp_mangoldt_plan_free(plan);
    assert(puremp_mangoldt_coefficient_index(x) == 125);
    assert(puremp_mangoldt_coefficient_prime(x) == 5);
    assert(puremp_mangoldt_coefficient_power(x) == 3);
    assert(puremp_mangoldt_coefficient_is_spectral(x) == 0);
    PurempMangoldtCoefficient *out = x;
    assert(puremp_mangoldt_recovery_identify(NULL, &out) == -1);
    assert(puremp_mangoldt_recovery_identify(r, NULL) == -1);
    assert(puremp_mangoldt_recovery_identify(far, &out) == 0 && out == x);
    assert(puremp_mangoldt_recovery_identify(r, &out) == 1 && out != x);
    puremp_mangoldt_coefficient_free(x);
    assert(puremp_mangoldt_coefficient_is_spectral(out) == 1);
    assert(!puremp_mangoldt_coefficient_enclosure(out, 0));
    PurempComplexInterval *v = puremp_mangoldt_coefficient_enclosure(out, 128);
    puremp_mangoldt_coefficient_free(out);
    assert(component(v, 0) > 0.6931);
    assert(!puremp_mangoldt_coefficient_new(0));
    x = puremp_mangoldt_coefficient_new(36);
    assert(x && !puremp_mangoldt_coefficient_prime(x));
    assert(!puremp_mangoldt_coefficient_order(x));
    puremp_mangoldt_coefficient_free(x);
    assert(puremp_mangoldt_recovery_index(r) == 2);
    assert(puremp_mangoldt_recovery_certifies_zero(r) == 0);
    assert(puremp_mangoldt_recovery_certifies_zero(NULL) == -1);
    assert(bound > 0 && value(puremp_mangoldt_recovery_zero_tail(r)) == bound);
    assert(lower(puremp_mangoldt_recovery_pole(r)) > 0);
    assert(lower(puremp_mangoldt_recovery_trivial_zeros(r)) > 0);
    assert(component(puremp_mangoldt_recovery_zeros(r), 1) == 0);
    assert(component(puremp_mangoldt_recovery_value(r), 0) > 0.68);
    assert(component(puremp_mangoldt_recovery_prime_power_coefficient(r, 2), 0) > 0.98);
    size_t e = 777, d = 888;
    assert(puremp_mangoldt_recovery_identify_prime_power(far, 5, &e, &d) == 0);
    assert(puremp_mangoldt_recovery_identify_prime_power(r, 3, &e, &d) == -1);
    assert(puremp_mangoldt_recovery_identify_prime_power(r, 2, &e, NULL) == -1);
    assert(e == 777 && d == 888);
    assert(puremp_mangoldt_recovery_identify_prime_power(r, 2, &e, &d) == 2);
    assert(e == 0 && d == 1);
    puremp_mangoldt_recovery_free(r);
    puremp_mangoldt_recovery_free(far);
}

int main(void) {
    PurempFloat *zero = puremp_float_from_double(0, 80);
    PurempFloat *h = puremp_float_from_double(16, 80);
    PurempFloat *tol = puremp_float_from_double(1e-16, 80);
    PurempInterval *t = puremp_interval_new(zero, h, 80);
    assert(puremp_zero_table_len(NULL) == SIZE_MAX);
    assert(!puremp_zeta_zero_table_from_brackets(NULL, 1));
    PurempZeroTable *z = puremp_zeta_zero_table_isolate(t, tol, 512);
    PurempInterval *r = puremp_zero_table_get(z, 0);
    puremp_zero_table_free(z);
    puremp_interval_free(t);
    const PurempInterval *brackets[2] = {r, NULL};
    assert(!puremp_zeta_zero_table_from_brackets(brackets, 2));
    z = puremp_zeta_zero_table_from_brackets(brackets, 1);
    puremp_interval_free(r);
    assert(!puremp_zero_table_merged(z, NULL));
    assert(!puremp_zero_table_merged(z, z));
    verify(z, 0, h, zero);
    puremp_float_free(h);

    size_t period[] = {SIZE_MAX, 0, 1, 3, 2};
    PurempCharacter *c = puremp_character_from_exponents(5, 4, period);
    h = puremp_float_from_double(10, 80);
    PurempFloat *lo = puremp_float_from_double(-10, 80);
    t = puremp_interval_new(lo, h, 80);
    z = puremp_character_zero_table_isolate(c, t, tol, 1024);
    r = puremp_zero_table_get(z, 0);
    brackets[0] = r;
    PurempZeroTable *partial = puremp_character_zero_table_from_brackets(c, brackets, 1);
    puremp_interval_free(r);
    brackets[0] = r = puremp_zero_table_get(z, 1);
    PurempZeroTable *second = puremp_character_zero_table_from_brackets(c, brackets, 1);
    puremp_interval_free(r);
    PurempZeroTable *joined = puremp_zero_table_merged(second, partial);
    puremp_zero_table_free(second);
    PurempMangoldtCoefficient *x = puremp_character_von_mangoldt(c, 8);
    puremp_character_free(c);
    assert(puremp_mangoldt_coefficient_exponent(x) == 3);
    assert(puremp_mangoldt_coefficient_order(x) == 4);
    assert(component(puremp_mangoldt_coefficient_enclosure(x, 80), 1) < -0.6931);
    puremp_mangoldt_coefficient_free(x);
    assert(puremp_zero_table_len(partial) == 1);
    assert(!puremp_zero_table_certified_through(partial, h, 512));
    puremp_zero_table_free(partial);
    assert(puremp_zero_table_len(joined) == 2);
    assert(!puremp_zero_table_merged(joined, z));
    puremp_zero_table_free(joined);
    verify(z, 1, h, zero);
    puremp_interval_free(t);
    puremp_float_free(lo);
    puremp_float_free(h);
    recover(zero, tol);
    puremp_float_free(tol);
    puremp_float_free(zero);
    return 0;
}
