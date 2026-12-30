/* Periodic analytic continuation and completed derivatives.
 * Reference values rounded to binary64 with mpmath at 100 decimal digits. */
#include "puremp.h"
#include <assert.h>
#include <stddef.h>

static void exact(PurempMatrix *m, const char *x, const char *y) {
    assert(m && puremp_matrix_rows(m) == 2 && puremp_matrix_cols(m) == 1);
    for (size_t i = 0; i < 2; ++i) {
        PurempRat *a = puremp_matrix_get(m, i, 0);
        PurempRat *b = puremp_rat_from_str(i ? y : x);
        assert(a && b && puremp_rat_cmp(a, b) == 0);
        puremp_rat_free(a);
        puremp_rat_free(b);
    }
    puremp_matrix_free(m);
}

static void expect(PurempFloat *x, double reference) {
    assert(x && puremp_float_to_double(x) == reference);
    puremp_float_free(x);
}

static void check(PurempComplex *z, double x, double y) {
    assert(z);
    expect(puremp_complex_real(z), x);
    expect(puremp_complex_imag(z), y);
    puremp_complex_free(z);
}

static void pair(PurempFMatrix *m, double x, double y, double dx, double dy) {
    assert(m && puremp_fmatrix_rows(m) == 2 && puremp_fmatrix_cols(m) == 2);
    expect(puremp_fmatrix_get(m, 0, 0), x);
    expect(puremp_fmatrix_get(m, 1, 0), y);
    expect(puremp_fmatrix_get(m, 0, 1), dx);
    expect(puremp_fmatrix_get(m, 1, 1), dy);
    puremp_fmatrix_free(m);
}

static void periods(const PurempFloat *one, const PurempComplex *s, const PurempComplex *t) {
    /* eta(s) + i zeta(s), with a redundant repetition. */
    int64_t data[] = {1, -1, 1, -1, 1, 1, 1, 1};
    PurempMatrix *m = puremp_matrix_from_i64(2, 4, data, 8);
    PurempPeriodicDirichletSeries *f = puremp_periodic_dirichlet_series_new(m);
    puremp_matrix_free(m);
    assert(puremp_periodic_dirichlet_series_period(f) == 2);
    assert(puremp_periodic_dirichlet_series_is_real(f) == 0);
    assert(!puremp_periodic_dirichlet_series_coefficient(f, 0));
    assert(!puremp_periodic_dirichlet_series_value_at_nonpositive(f, 513));
    exact(puremp_periodic_dirichlet_series_coefficient(f, 6), "-1", "1");
    exact(puremp_periodic_dirichlet_series_residue(f), "0", "1");
    exact(puremp_periodic_dirichlet_series_value_at_nonpositive(f, 1), "1/4", "-1/12");
    assert(!puremp_periodic_dirichlet_series_regularized(f, one, 53, 0));
    assert(!puremp_periodic_dirichlet_series_complex_value(f, s, 53, 0));
    assert(!puremp_periodic_dirichlet_series_complex_derivative(f, t, 53, 5));
    assert(!puremp_periodic_dirichlet_series_complex_regularized(f, NULL, 53, 0));
    assert(!puremp_periodic_dirichlet_series_complex_value_and_derivative(f, s, 53, 0));
    assert(!puremp_periodic_dirichlet_series_complex_regularized_and_derivative(f, t, 0, 0));
    const double a = 0.8224670334241132, b = 1.6449340668482264;
    const double da = 0.1013165781635045, db = -0.9375482543158438;
    check(puremp_periodic_dirichlet_series_complex_value(f, t, 53, 0), a, b);
    check(puremp_periodic_dirichlet_series_complex_derivative(f, t, 53, 0), da, db);
    pair(puremp_periodic_dirichlet_series_complex_value_and_derivative(f, t, 53, 0), a, b, da, db);
    const double x = 0.6931471805599453, y = 0.5772156649015329;
    const double dx = 0.15986890374243098, dy = 0.07281584548367673;
    check(puremp_periodic_dirichlet_series_complex_regularized(f, s, 53, 0), x, y);
    check(puremp_periodic_dirichlet_series_complex_regularized_derivative(f, s, 53, 0), dx, dy);
    pair(puremp_periodic_dirichlet_series_complex_regularized_and_derivative(f, s, 53, 0), x, y, dx, dy);
    m = puremp_periodic_dirichlet_series_coefficients(f);
    puremp_periodic_dirichlet_series_free(f);
    assert(m && puremp_matrix_rows(m) == 2 && puremp_matrix_cols(m) == 2);
    f = puremp_periodic_dirichlet_series_new(m);
    puremp_matrix_free(m);
    exact(puremp_periodic_dirichlet_series_coefficient(f, 3), "1", "1");
    puremp_periodic_dirichlet_series_free(f);

    m = puremp_matrix_from_i64(1, 2, data, 2);
    f = puremp_periodic_dirichlet_series_new(m);
    puremp_matrix_free(m);
    assert(puremp_periodic_dirichlet_series_is_real(f) == 1);
    expect(puremp_periodic_dirichlet_series_value(f, one, 53, 0), x);
    expect(puremp_periodic_dirichlet_series_derivative(f, one, 53, 0), dx);
    expect(puremp_periodic_dirichlet_series_regularized(f, one, 53, 0), x);
    expect(puremp_periodic_dirichlet_series_regularized_derivative(f, one, 53, 0), dx);
    puremp_periodic_dirichlet_series_free(f);

    m = puremp_matrix_from_i64(3, 1, data, 3);
    assert(m && !puremp_periodic_dirichlet_series_new(m));
    puremp_matrix_free(m);
    assert(!puremp_periodic_dirichlet_series_new(NULL));
    assert(!puremp_periodic_dirichlet_series_period(NULL));
    assert(puremp_periodic_dirichlet_series_is_real(NULL) == -1);
    puremp_periodic_dirichlet_series_free(NULL);
}

int main(void) {
    PurempFloat *one = puremp_float_from_double(1, 53);
    PurempFloat *zero = puremp_float_from_double(0, 53);
    PurempFloat *two = puremp_float_from_double(2, 53);
    PurempFloat *negative = puremp_float_from_double(-2, 53);
    PurempComplex *s = puremp_complex_new(one, zero);
    PurempComplex *t = puremp_complex_new(two, zero);
    PurempComplex *z = puremp_complex_new(negative, zero);
    puremp_float_free(negative);
    puremp_float_free(two);
    puremp_float_free(zero);
    periods(one, s, t);

    PurempCharacter *quartic = puremp_character_from_exponents(5, 4, (size_t[]){SIZE_MAX, 0, 1, 3, 2});
    PurempPeriodicDirichletSeries *q = puremp_periodic_dirichlet_series_from_character(quartic);
    puremp_character_free(quartic);
    exact(puremp_periodic_dirichlet_series_value_at_nonpositive(q, 0), "3/5", "1/5");
    puremp_periodic_dirichlet_series_free(q);

    PurempCharacter *principal = puremp_character_principal(1);
    check(puremp_complex_gamma_r_derivative(s, 53, 0), -1.5541199559354117, 0);
    check(puremp_complex_gamma_c_derivative(s, 53, 0), -0.7687478924268658, 0);
    check(puremp_complex_completed_zeta_derivative(z, 53, 0), 0.13754328717772893, 0);
    check(puremp_character_completed_l_derivative(principal, z, 53, 0), 0.13754328717772893, 0);
    expect(puremp_float_riemann_xi_derivative(one, 53, 0), 0.011547854483060517);
    check(puremp_complex_riemann_xi_derivative(z, 53, 0), -0.06565338350577613, 0);
    assert(!puremp_float_riemann_xi_derivative(one, 53, 5));
    assert(!puremp_complex_riemann_xi_derivative(NULL, 53, 0));
    assert(!puremp_complex_gamma_r_derivative(z, 53, 0));
    assert(!puremp_complex_gamma_c_derivative(NULL, 53, 0));
    assert(!puremp_complex_completed_zeta_derivative(s, 53, 0));
    assert(!puremp_character_completed_l_derivative(principal, s, 53, 0));
    puremp_character_free(principal);
    puremp_complex_free(z);
    puremp_complex_free(t);
    puremp_complex_free(s);
    puremp_float_free(one);
    return 0;
}
