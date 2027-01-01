/* Regular terms at one and certified critical-line searches. */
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

static void real(PurempComplex *z, double x) {
    assert(z && value(puremp_complex_real(z)) == x);
    assert(value(puremp_complex_imag(z)) == 0);
    puremp_complex_free(z);
}

static void coefficients(PurempFMatrix *m, size_t rows) {
    assert(m && puremp_fmatrix_rows(m) == rows && puremp_fmatrix_cols(m) == 3);
    assert(value(puremp_fmatrix_get(m, 0, 0)) == 0.5772156649015329);
    assert(value(puremp_fmatrix_get(m, 0, 1)) == 0.07281584548367673);
    assert(value(puremp_fmatrix_get(m, 0, 2)) == -0.00484518159643616);
    if (rows == 2)
        assert(value(puremp_fmatrix_get(m, 1, 1)) == 0);
    puremp_fmatrix_free(m);
}

static void poles(const PurempFloat *one, const PurempFloat *zero) {
    PurempCharacter *c = puremp_character_principal(1);
    PurempRat *r = puremp_character_l_residue(c);
    assert(r && puremp_rat_to_double(r) == 1.);
    puremp_rat_free(r);
    PurempComplex *s = puremp_complex_new(one, zero);
    double g = 0.5772156649015329, d = 0.07281584548367673;
    assert(value(puremp_character_l_finite_part(c, 53, 0)) == g);
    assert(value(puremp_character_euler_kronecker(c, 53, 0)) == g);
    assert(value(puremp_character_l_regularized(c, one, 53, 0)) == g);
    assert(value(puremp_character_l_regularized_derivative(c, one, 53, 0)) == d);
    real(puremp_character_complex_l_finite_part(c, 53, 0), g);
    real(puremp_character_complex_l_regularized(c, s, 53, 0), g);
    real(puremp_character_complex_l_regularized_derivative(c, s, 53, 0), d);
    puremp_complex_free(s);
    assert(!puremp_character_complex_l_laurent(c, 257, 53, 0));
    assert(!puremp_character_l_laurent(c, 1, 53, 5));
    coefficients(puremp_character_l_laurent(c, 2, 53, 0), 1);
    coefficients(puremp_character_complex_l_laurent(c, 2, 53, 0), 2);
    PurempPeriodicDirichletSeries *f = puremp_periodic_dirichlet_series_from_character(c);
    puremp_character_free(c);
    coefficients(puremp_periodic_dirichlet_series_laurent(f, 2, 53, 0), 1);
    coefficients(puremp_periodic_dirichlet_series_complex_laurent(f, 2, 53, 0), 2);
    puremp_periodic_dirichlet_series_free(f);
    PurempQuadraticZeta *k = puremp_quadratic_zeta_new(-4);
    PurempFMatrix *m = puremp_quadratic_zeta_laurent(k, 1, 53, 0);
    assert(m && puremp_fmatrix_cols(m) == 2);
    assert(value(puremp_fmatrix_get(m, 0, 0)) == value(puremp_quadratic_zeta_finite_part(k, 53, 0)));
    puremp_quadratic_zeta_free(k);
    puremp_fmatrix_free(m);
}

static void heights(const PurempFloat *zero) {
    PurempCharacter *c = puremp_character_quadratic(-4);
    PurempCharacter *local = puremp_character_local_component(c, 2);
    assert(puremp_character_conductor(local) == 4);
    puremp_character_free(local);
    assert(!puremp_character_local_component(c, 6));
    assert(!puremp_character_euler_kronecker(c, 53, 0));
    PurempFloat *a = puremp_float_from_double(6, 80);
    PurempFloat *b = puremp_float_from_double(7, 80);
    PurempFloat *h = puremp_float_from_double(16, 80);
    PurempFloat *tol = puremp_float_from_double(1e-16, 80);
    assert(value(puremp_character_theta(c, zero, 53, 0)) == 0);
    assert(value(puremp_character_theta_derivative(c, zero, 53, 0)) < 0);
    PurempFMatrix *m = puremp_character_hardy_z_and_derivative(c, a, 53, 2);
    assert(m && puremp_fmatrix_rows(m) == 1 && puremp_fmatrix_cols(m) == 2);
    assert(value(puremp_fmatrix_get(m, 0, 0)) == value(puremp_character_hardy_z(c, a, 53, 2)));
    assert(value(puremp_fmatrix_get(m, 0, 1)) == value(puremp_character_hardy_z_derivative(c, a, 53, 2)));
    puremp_fmatrix_free(m);
    m = puremp_float_hardy_z_and_derivative(a, 53, 3);
    assert(value(puremp_fmatrix_get(m, 0, 1)) == value(puremp_float_hardy_z_derivative(a, 53, 3)));
    puremp_fmatrix_free(m);
    PurempInterval *t = puremp_interval_new(a, b, 80);
    int unique = -1;
    size_t cost = 123;
    assert(!puremp_character_hardy_z_zero(c, t, tol, 0, &unique, &cost));
    assert(unique == -1 && cost == 123);
    PurempInterval *z = puremp_character_hardy_z_zero(c, t, tol, 96, &unique, &cost);
    assert(z && unique == 1 && cost > 0 && cost <= 96);
    PurempInterval *u = puremp_character_hardy_z_interval(c, z);
    PurempInterval *v = puremp_character_hardy_z_derivative_interval(c, z);
    assert(puremp_interval_contains(u, zero) == 1 && puremp_interval_contains(v, zero) == 0);
    puremp_interval_free(u);
    puremp_interval_free(v);
    puremp_interval_free(t);
    puremp_interval_free(z);
    t = puremp_interval_new(zero, h, 80);
    assert(puremp_float_zeta_zero_count(zero, 1024) == SIZE_MAX);
    assert(puremp_float_zeta_zero_count(h, 1024) == 1);
    assert(puremp_character_critical_strip_zero_count(NULL, t, 1024) == SIZE_MAX);
    assert(puremp_character_critical_strip_zero_count(c, t, 0) == SIZE_MAX);
    assert(puremp_character_critical_strip_zero_count(c, t, 1024) == 3);
    assert(!puremp_character_hardy_z_zeros(c, t, tol, 1));
    PurempIntervalList *list = puremp_character_hardy_z_zeros(c, t, tol, 1024);
    puremp_interval_free(t);
    puremp_character_free(c);
    assert(puremp_interval_list_len(list) == 3);
    z = puremp_interval_list_get(list, 0);
    puremp_interval_list_free(list);
    assert(value(puremp_interval_lower(z)) == 6.020948904697597);
    puremp_interval_free(z);
    puremp_float_free(tol);
    puremp_float_free(h);
    puremp_float_free(a);
    puremp_float_free(b);
}

int main(void) {
    PurempFloat *one = puremp_float_from_double(1, 80);
    PurempFloat *zero = puremp_float_from_double(0, 80);
    poles(one, zero);
    heights(zero);
    puremp_float_free(one);
    puremp_float_free(zero);
    return 0;
}
