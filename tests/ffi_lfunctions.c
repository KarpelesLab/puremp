/* Character ownership, exact data and rounded special functions.
 * Numerical references use mpmath at 95 decimal places, rounded to binary64. */
#include "puremp.h"
#include <assert.h>
#include <stddef.h>

static void expect(PurempFloat *x, double reference) {
    assert(x && puremp_float_to_double(x) == reference);
    puremp_float_free(x);
}

static void pair(PurempComplex *z, double x, double y) {
    assert(z);
    PurempFloat *real = puremp_complex_real(z);
    PurempFloat *imag = puremp_complex_imag(z);
    puremp_complex_free(z);
    expect(real, x);
    expect(imag, y);
}

static void exact(PurempRat *x, const char *fraction) {
    PurempRat *expected = puremp_rat_from_str(fraction);
    assert(x && expected && puremp_rat_cmp(x, expected) == 0);
    puremp_rat_free(expected);
    puremp_rat_free(x);
}

static void row(PurempMatrix *m, const char *const entries[4]) {
    assert(puremp_matrix_rows(m) == 1 && puremp_matrix_cols(m) == 4);
    for (size_t i = 0; i < 4; ++i)
        exact(puremp_matrix_get(m, 0, i), entries[i]);
    puremp_matrix_free(m);
}

static void integer(PurempInt *x, int64_t n) {
    PurempInt *expected = puremp_int_from_i64(n);
    assert(x && expected && puremp_int_cmp(x, expected) == 0);
    puremp_int_free(expected);
    puremp_int_free(x);
}

static void special_values(void) {
    PurempRat *third = puremp_rat_from_str("1/3");
    PurempRat *negative = puremp_rat_from_str("-1/2");
    PurempInt *ten = puremp_int_from_i64(10);
    PurempInt *minus_one = puremp_int_from_i64(-1);
    exact(puremp_rat_bernoulli(12), "-691/2730");
    row(puremp_rat_bernoulli_numbers(3), (const char *[]) { "1", "-1/2", "1/6", "0" });
    exact(puremp_rat_bernoulli_polynomial(third, 2), "-1/18");
    exact(puremp_rat_euler_polynomial(negative, 2), "3/4");
    integer(puremp_int_euler_number(10), -50521);
    exact(puremp_rat_riemann_zeta_at_nonpositive(3), "1/120");
    exact(puremp_rat_hurwitz_zeta_at_nonpositive(third, 1), "1/36");
    integer(puremp_int_power_sum(ten, 3), 3025);
    assert(!puremp_rat_bernoulli(2049));
    assert(!puremp_rat_bernoulli_numbers(UINT64_MAX));
    assert(!puremp_rat_bernoulli_polynomial(NULL, 0));
    assert(!puremp_rat_euler_polynomial(third, UINT64_MAX));
    assert(!puremp_int_euler_number(2048));
    assert(!puremp_rat_riemann_zeta_at_nonpositive(2048));
    assert(!puremp_rat_hurwitz_zeta_at_nonpositive(negative, 0));
    assert(!puremp_int_power_sum(minus_one, 0));
    assert(!puremp_int_power_sum(NULL, 1));
    puremp_rat_free(third);
    puremp_rat_free(negative);
    puremp_int_free(ten);
    puremp_int_free(minus_one);
}

static void characters(const PurempFloat *one, const PurempComplex *s) {
    size_t exponents[] = { SIZE_MAX, 0, 2, 6, 4 };
    PurempCharacter *quartic = puremp_character_from_exponents(5, 8, exponents);
    exponents[2] = 0;
    assert(!puremp_character_from_exponents(5, 8, exponents));
    assert(!puremp_character_from_exponents(5, 0, exponents));
    assert(!puremp_character_from_exponents(5, 8, NULL));
    assert(!puremp_character_from_exponents(0, 8, exponents));
    /* Invalid lengths must be rejected before reading from the array. */
    assert(!puremp_character_from_exponents(65537, 8, exponents));
    assert(!puremp_character_from_exponents(SIZE_MAX, 8, exponents));
    assert(!puremp_character_principal(0));
    assert(!puremp_character_quadratic(INT64_MIN));
    assert(puremp_character_modulus(quartic) == 5);
    assert(puremp_character_conductor(quartic) == 5);
    assert(puremp_character_order(quartic) == 4);
    assert(puremp_character_parity(quartic) == 1);
    assert(puremp_character_is_real(quartic) == 0);
    assert(puremp_character_is_primitive(quartic) == 1);
    assert(puremp_character_is_principal(quartic) == 0);
    assert(puremp_character_exponent(quartic, 7) == 1);
    assert(puremp_character_exponent(quartic, 15) == -1);
    assert(puremp_character_real_value(quartic, 7) == -2);
    assert(!puremp_character_l(quartic, one, 53, 0));
    assert(!puremp_character_l_log_derivative(quartic, one, 53, 0));
    assert(!puremp_character_l_at_nonpositive(quartic, 0));
    assert(!puremp_character_l_at_nonpositive_coefficients(quartic, UINT64_MAX));
    pair(puremp_character_value(quartic, 7, 53, 0), 0, 1);
    pair(puremp_character_jacobi_sum(quartic, quartic, 53, 0), -1, -2);

    PurempCharacter *square = puremp_character_pow(quartic, 2);
    PurempCharacter *conjugate = puremp_character_conjugate(quartic);
    PurempCharacter *product = puremp_character_mul(quartic, conjugate);
    PurempMatrix *coeffs = puremp_character_l_at_nonpositive_coefficients(quartic, 0);
    PurempMatrix *counts = puremp_character_jacobi_sum_coefficients(quartic, quartic);
    PurempInt *end = puremp_int_from_str("5000000000000000000000000000002");
    PurempInt *negative = puremp_int_from_i64(-1);
    PurempMatrix *prefix = puremp_character_summatory_coefficients(quartic, end);
    PurempInt *twelve = puremp_int_from_i64(12);
    PurempMatrix *powers = puremp_character_power_sum_coefficients(quartic, twelve, 2);
    integer(puremp_character_power_sum(square, twelve, 2), -15);
    integer(puremp_character_power_sum(square, end, 0), 0);
    integer(puremp_character_power_sum(square, end, 1), -1);
    assert(!puremp_character_power_sum(quartic, end, 2));
    assert(!puremp_character_power_sum(square, negative, 3));
    assert(!puremp_character_power_sum(square, end, UINT64_MAX));
    assert(!puremp_character_power_sum(square, NULL, 1));
    assert(!puremp_character_power_sum(NULL, end, 1));
    assert(!puremp_character_power_sum_coefficients(quartic, negative, 1));
    assert(!puremp_character_power_sum_coefficients(quartic, end, 513));
    assert(!puremp_character_power_sum_coefficients(NULL, end, 0));
    assert(!puremp_character_power_sum_coefficients(quartic, NULL, 2));
    puremp_int_free(twelve);
    pair(puremp_character_complex_summatory(quartic, end, 53, 0), 1, 1);
    integer(puremp_character_summatory(square, end), 0);
    assert(!puremp_character_summatory(quartic, end));
    assert(!puremp_character_summatory(square, negative));
    assert(!puremp_character_summatory_coefficients(quartic, negative));
    assert(!puremp_character_summatory_coefficients(NULL, end));
    assert(!puremp_character_complex_summatory(quartic, end, 53, 5));
    assert(!puremp_character_complex_summatory(quartic, NULL, 53, 0));
    puremp_int_free(end);
    puremp_int_free(negative);
    puremp_character_free(quartic);
    row(powers, (const char *[]) { "158", "197", "97", "73" });
    row(prefix, (const char *[]) {
        "1000000000000000000000000000001", "1000000000000000000000000000001",
        "1000000000000000000000000000000", "1000000000000000000000000000000"
    });
    row(coeffs, (const char *[]) { "3/10", "1/10", "-3/10", "-1/10" });
    row(counts, (const char *[]) { "0", "0", "1", "2" });
    assert(puremp_character_real_value(square, 2) == -1);
    assert(puremp_character_real_value(square, 5) == 0);
    assert(puremp_character_exponent(conjugate, 2) == 3);
    assert(puremp_character_is_principal(product) == 1);
    assert(puremp_character_conductor(product) == 1);
    puremp_character_free(square);
    puremp_character_free(conjugate);
    puremp_character_free(product);

    PurempCharacter *principal = puremp_character_principal(1);
    PurempCharacter *beta = puremp_character_quadratic(-4);
    PurempCharacter *induced = puremp_character_induce(beta, 8);
    PurempCharacter *primitive = puremp_character_primitive(induced);
    assert(primitive && puremp_character_modulus(primitive) == 4);
    assert(puremp_character_is_primitive(induced) == 0);
    assert(!puremp_character_induce(beta, 6));
    assert(!puremp_character_jacobi_sum(beta, induced, 53, 0));
    assert(!puremp_character_jacobi_sum_coefficients(beta, induced));
    assert(!puremp_character_root_number(induced, 53, 0));
    assert(!puremp_character_l(principal, one, 53, 0));
    assert(!puremp_character_l_derivative(principal, one, 53, 0));
    assert(!puremp_character_l_log_derivative(principal, one, 53, 0));
    expect(puremp_character_l_log_derivative(beta, one, 53, 0), 0.24560958477731418);
    pair(puremp_character_complex_l_log_derivative(beta, s, 53, 0),
         0.12428655664552543, -0.19990546896242087);
    assert(!puremp_character_complex_l_log_derivative(NULL, s, 53, 0));
    assert(!puremp_character_complex_l_log_derivative(beta, NULL, 53, 0));
    assert(!puremp_character_l_log_derivative(beta, one, 53, 5));
    exact(puremp_character_l_at_nonpositive(beta, 2), "-1/2");
    pair(puremp_character_gauss_sum(beta, 53, 0), 0, 2);
    pair(puremp_character_gauss_sum_at(induced, -2, 53, 0), 0, -4);
    pair(puremp_character_root_number(primitive, 53, 0), 1, 0);
    expect(puremp_character_l(beta, one, 53, 0), 0.7853981633974483);
    expect(puremp_character_l_derivative(beta, one, 53, 0), 0.19290131679691244);
    pair(puremp_character_complex_l(beta, s, 53, 0), 0.8616306241992917, 0.17644915198349997);
    pair(puremp_character_complex_l_derivative(beta, s, 53, 0), 0.14236225385734774, -0.15031441647989063);
    assert(!puremp_character_complex_l(beta, NULL, 53, 0));
    assert(!puremp_character_value(beta, 1, 0, 0));
    assert(!puremp_character_gauss_sum(beta, 53, 5));
    assert(!puremp_character_root_number(beta, UINT64_MAX, 0));
    puremp_character_free(primitive);
    puremp_character_free(induced);
    puremp_character_free(beta);
    puremp_character_free(principal);

    assert(puremp_character_modulus(NULL) == 0);
    assert(puremp_character_order(NULL) == 0);
    assert(puremp_character_conductor(NULL) == 0);
    assert(puremp_character_parity(NULL) == -1);
    assert(puremp_character_is_real(NULL) == -1);
    assert(puremp_character_is_principal(NULL) == -1);
    assert(puremp_character_is_primitive(NULL) == -1);
    assert(puremp_character_exponent(NULL, 1) == -2);
    assert(puremp_character_real_value(NULL, 1) == -2);
    assert(!puremp_character_conjugate(NULL));
    puremp_character_free(NULL);
}

static void hurwitz(const PurempFloat *zero, const PurempFloat *one, const PurempComplex *s) {
    PurempFloat *a = puremp_float_from_double(0.5, 53);
    PurempRat *q = puremp_rat_from_str("1/3");
    expect(puremp_float_hurwitz_zeta_rational(zero, q, 53, 0), 1.0/6);
    expect(puremp_float_hurwitz_zeta_regularized(one, a, 53, 0), 1.9635100260214235);
    expect(puremp_float_hurwitz_zeta_regularized_rational(one, q, 53, 0), 3.1320337800208065);
    expect(puremp_float_hurwitz_zeta_derivative(zero, a, 53, 0), -0.34657359027997264);
    expect(puremp_float_hurwitz_zeta_derivative_rational(zero, q, 53, 0), 0.06648211372309433);
    expect(puremp_float_hurwitz_zeta_regularized_derivative(one, a, 53, 0), 1.3534596808049415);
    expect(puremp_float_hurwitz_zeta_regularized_derivative_rational(one, q, 53, 0), 3.25955751591791);
    pair(puremp_complex_hurwitz_zeta(s, a, 53, 0), 1.4979198760841672, 0.24486553536841638);
    pair(puremp_complex_hurwitz_zeta_rational(s, q, 53, 0), 1.4973099898094044, 1.6347005514238342);
    pair(puremp_complex_hurwitz_zeta_regularized(s, a, 53, 0), 1.4979198760841672, 1.2448655353684164);
    pair(puremp_complex_hurwitz_zeta_regularized_rational(s, q, 53, 0), 1.4973099898094044, 2.634700551423834);
    pair(puremp_complex_hurwitz_zeta_derivative(s, a, 53, 0), 2.032903714792467, 0.8941023217268512);
    pair(puremp_complex_hurwitz_zeta_derivative_rational(s, q, 53, 0), 2.460514145573284, 2.9337660026839134);
    pair(puremp_complex_hurwitz_zeta_regularized_derivative(s, a, 53, 0), 1.0329037147924671, 0.8941023217268512);
    pair(puremp_complex_hurwitz_zeta_regularized_derivative_rational(s, q, 53, 0), 1.4605141455732842, 2.9337660026839134);
    assert(!puremp_complex_hurwitz_zeta(s, zero, 53, 0));
    assert(!puremp_complex_hurwitz_zeta_rational(s, NULL, 53, 0));
    assert(!puremp_float_hurwitz_zeta_regularized_derivative_rational(one, q, 53, -1));
    puremp_float_free(a);
    puremp_rat_free(q);
}

static void stieltjes(void) {
    PurempFloat *half = puremp_float_from_double(0.5, 53);
    PurempRat *third = puremp_rat_from_str("1/3");
    expect(puremp_float_stieltjes(0, 3, 2), 0.625);
    expect(puremp_float_stieltjes(0, 3, 3), 0.5);
    expect(puremp_float_stieltjes(1, 53, 0), -0.07281584548367673);
    expect(puremp_float_generalized_stieltjes(half, 0, 53, 0), 1.9635100260214235);
    expect(puremp_float_generalized_stieltjes_rational(third, 2, 53, 0), 3.61916390961896362988718);
    PurempFMatrix *regular = puremp_float_stieltjes_constants(2, 53, 0);
    PurempFMatrix *shifted = puremp_float_generalized_stieltjes_constants(half, 1, 53, 0);
    PurempFMatrix *rational = puremp_float_generalized_stieltjes_constants_rational(third, 3, 53, 0);
    puremp_float_free(half);
    puremp_rat_free(third);
    assert(puremp_fmatrix_rows(regular) == 1 && puremp_fmatrix_cols(regular) == 3);
    assert(puremp_fmatrix_rows(shifted) == 1 && puremp_fmatrix_cols(shifted) == 2);
    assert(puremp_fmatrix_rows(rational) == 1 && puremp_fmatrix_cols(rational) == 4);
    expect(puremp_fmatrix_get(regular, 0, 0), 0.5772156649015329);
    expect(puremp_fmatrix_get(regular, 0, 2), -0.00969036319287231848453);
    expect(puremp_fmatrix_get(shifted, 0, 1), -1.3534596808049415);
    expect(puremp_fmatrix_get(rational, 0, 3), -3.98239479947116187618874);
    puremp_fmatrix_free(regular);
    puremp_fmatrix_free(shifted);
    puremp_fmatrix_free(rational);
    PurempRat *neg = puremp_rat_from_str("-1");
    assert(!puremp_float_generalized_stieltjes_rational(neg, 0, 53, 0));
    assert(!puremp_float_generalized_stieltjes_constants_rational(neg, 0, 53, 0));
    puremp_rat_free(neg);
    assert(!puremp_float_generalized_stieltjes(NULL, 0, 53, 0));
    assert(!puremp_float_stieltjes_constants(257, 53, 0));
    assert(!puremp_float_stieltjes(1, 53, 5));
    assert(!puremp_float_stieltjes_constants(0, 0, 0));
}

static void gram_points(void) {
    PurempFloat *negative = puremp_float_from_double(-1, 53);
    PurempFloat *large = puremp_float_from_double(1073741825, 53);
    expect(puremp_float_riemann_siegel_theta_derivative(negative, 53, 0), -1.0125730965517337);
    assert(!puremp_float_riemann_siegel_theta_derivative(large, 53, 0));
    assert(!puremp_float_riemann_siegel_theta_derivative(NULL, 53, 0));
    assert(!puremp_float_riemann_siegel_theta_derivative(negative, 53, 5));
    puremp_float_free(negative);
    puremp_float_free(large);
    expect(puremp_float_gram_point(-1, 53, 0), 9.666908056130191);
    expect(puremp_float_gram_point(0, 53, 0), 17.84559954041086);
    expect(puremp_float_gram_point(3068616521, 53, 0), 1073741823.8854477);
    expect(puremp_float_gram_point(0, 3, 2), 20);
    expect(puremp_float_gram_point(0, 3, 3), 16);
    assert(!puremp_float_gram_point(-2, 53, 0));
    assert(!puremp_float_gram_point(3068616522, 53, 0));
    assert(!puremp_float_gram_point(0, 0, 0));
    assert(!puremp_float_gram_point(0, 8161, 0));
    assert(!puremp_float_gram_point(0, 53, -1));
}

static void hardy_zeros(void) {
    PurempFloat *a = puremp_float_from_double(282, 96);
    PurempFloat *b = puremp_float_from_double(284, 96);
    PurempFloat *tol = puremp_float_from_double(1e-20, 96);
    PurempFloat *zero = puremp_float_from_double(0, 96);
    PurempInterval *range = puremp_interval_new(a, b, 96);
    assert(!puremp_interval_hardy_z_zeros(NULL, tol, 96));
    assert(!puremp_interval_hardy_z_zeros(range, NULL, 96));
    assert(!puremp_interval_hardy_z_zeros(range, zero, 96));
    assert(!puremp_interval_hardy_z_zeros(range, tol, 2));
    assert(puremp_interval_list_len(NULL) == SIZE_MAX);
    assert(!puremp_interval_list_get(NULL, 0));
    puremp_interval_list_free(NULL);

    PurempIntervalList *roots = puremp_interval_hardy_z_zeros(range, tol, 96);
    puremp_interval_free(range);
    assert(roots && puremp_interval_list_len(roots) == 2);
    assert(!puremp_interval_list_get(roots, 2));
    assert(!puremp_interval_list_get(roots, SIZE_MAX));
    PurempInterval *first = puremp_interval_list_get(roots, 0);
    PurempInterval *copy = puremp_interval_list_get(roots, 0);
    assert(first && copy && first != copy);
    puremp_interval_free(copy);
    PurempInterval *second = puremp_interval_list_get(roots, 1);
    puremp_interval_list_free(roots);
    expect(puremp_interval_upper(first), 282.465114765052096233);
    puremp_interval_free(first);
    expect(puremp_interval_lower(second), 283.211185733233867420);
    puremp_interval_free(second);
    puremp_float_free(a);
    puremp_float_free(b);

    a = puremp_float_from_double(8, 96);
    b = puremp_float_from_double(10, 96);
    range = puremp_interval_new(a, b, 96);
    roots = puremp_interval_hardy_z_zeros(range, tol, 96);
    assert(roots && puremp_interval_list_len(roots) == 0);
    assert(!puremp_interval_list_get(roots, 0));
    puremp_interval_list_free(roots);
    puremp_interval_free(range);
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(tol);
    puremp_float_free(zero);
}

static void hardy(void) {
    PurempFloat *a = puremp_float_from_double(14.125, 96);
    PurempFloat *b = puremp_float_from_double(15, 96);
    PurempFloat *tol = puremp_float_from_double(1e-18, 96);
    PurempFloat *zero = puremp_float_from_double(0, 96);
    expect(puremp_float_hardy_z_derivative(a, 53, 0), 0.79188710000417815944384907);
    assert(!puremp_float_hardy_z_derivative(a, 53, 5));
    PurempInterval *bracket = puremp_interval_new(a, b, 96);
    int unique = -1;
    size_t calls = SIZE_MAX;
    assert(!puremp_interval_hardy_z_zero(bracket, tol, 2, &unique, &calls));
    assert(!puremp_interval_hardy_z_zero(bracket, zero, 96, &unique, &calls));
    assert(!puremp_interval_hardy_z_zero(NULL, tol, 96, &unique, &calls));
    assert(!puremp_interval_hardy_z_zero(bracket, NULL, 96, &unique, &calls));
    assert(unique == -1 && calls == SIZE_MAX);
    PurempInterval *root = puremp_interval_hardy_z_zero(bracket, tol, 96, &unique, &calls);
    assert(root && unique == 1 && calls > 2 && calls <= 96);
    puremp_interval_free(bracket);
    PurempFloat *lo = puremp_interval_lower(root);
    PurempFloat *hi = puremp_interval_upper(root);
    PurempFloat *width = puremp_float_sub(hi, lo, 96, 2);
    assert(width && puremp_float_cmp(width, tol) <= 0);
    expect(lo, 14.13472514173469379045725);
    expect(hi, 14.13472514173469379045725);
    puremp_float_free(width);
    PurempInterval *range = puremp_interval_hardy_z(root);
    PurempInterval *slope = puremp_interval_hardy_z_derivative(root);
    assert(puremp_interval_contains(range, zero) == 1);
    assert(puremp_interval_contains(slope, zero) == 0);
    puremp_interval_free(range);
    puremp_interval_free(slope);
    puremp_interval_free(root);

    PurempFloat *end = puremp_float_from_double(26, 96);
    PurempFloat *wide = puremp_float_from_double(12, 96);
    bracket = puremp_interval_new(a, end, 96);
    root = puremp_interval_hardy_z_zero(bracket, wide, 2, &unique, &calls);
    assert(root && !unique && calls == 2);
    puremp_interval_free(root);
    root = puremp_interval_hardy_z_zero(bracket, wide, 2, NULL, NULL);
    assert(root);
    puremp_interval_free(root);
    puremp_interval_free(bracket);
    puremp_float_free(end);
    puremp_float_free(wide);
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(tol);
    puremp_float_free(zero);
}

static void factored_ideal_norms(void) {
    PurempQuadraticZeta *k = puremp_quadratic_zeta_new(-4);
    uint64_t primes[] = { 2, 3, 5 };
    uint64_t powers[] = { 7, 2, 9 };
    integer(puremp_quadratic_zeta_coefficient_from_prime_powers(k, NULL, NULL, 0), 1);
    integer(puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 3), 10);
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(NULL, primes, powers, 3));
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, NULL, powers, 3));
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, NULL, 3));
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, SIZE_MAX));
    powers[1] = 1;
    integer(puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 3), 0);
    primes[2] = 9;
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 3));
    primes[2] = 3;
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 3));
    powers[1] = 0;
    assert(!puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 2));
    primes[0] = UINT64_C(18446744073709551557);
    powers[0] = UINT64_MAX;
    PurempInt *count = puremp_quadratic_zeta_coefficient_from_prime_powers(k, primes, powers, 1);
    puremp_quadratic_zeta_free(k);
    PurempInt *expected = puremp_int_from_str("18446744073709551616");
    assert(count && expected && puremp_int_cmp(count, expected) == 0);
    puremp_int_free(count);
    puremp_int_free(expected);
}

static void quadratic_ideals(void) {
    assert(!puremp_quadratic_zeta_new(1));
    assert(!puremp_quadratic_zeta_new(-12));
    assert(!puremp_quadratic_zeta_new(INT64_MIN));
    assert(puremp_quadratic_zeta_discriminant(NULL) == 0);
    puremp_quadratic_zeta_free(NULL);
    PurempQuadraticZeta *k = puremp_quadratic_zeta_new(-4);
    assert(puremp_quadratic_zeta_discriminant(k) == -4);
    PurempCharacter *chi = puremp_quadratic_zeta_character(k);
    PurempEulerFactor *split = puremp_quadratic_zeta_euler_factor(k, 5);
    PurempDirichletSeries *series = puremp_quadratic_zeta_coefficients(k, 10);
    integer(puremp_quadratic_zeta_summatory(k, 10), 9);
    exact(puremp_quadratic_zeta_at_nonpositive(k, 0), "-1/4");
    assert(!puremp_quadratic_zeta_character(NULL));
    assert(!puremp_quadratic_zeta_euler_factor(k, 9));
    assert(!puremp_quadratic_zeta_coefficients(k, SIZE_MAX));
    assert(!puremp_quadratic_zeta_summatory(k, UINT64_MAX));
    assert(!puremp_quadratic_zeta_at_nonpositive(k, 513));
    const uint64_t max_bound = UINT64_C(1) << 56;
    assert(!puremp_quadratic_ideal_plan_new(NULL, 0));
    assert(!puremp_quadratic_ideal_plan_new(k, max_bound + 1));
    assert(!puremp_quadratic_ideal_plan_summatory(NULL, 0));
    assert(!puremp_quadratic_ideal_plan_discriminant(NULL));
    assert(puremp_quadratic_ideal_plan_through(NULL) == UINT64_MAX);
    puremp_quadratic_ideal_plan_free(NULL);
    PurempQuadraticIdealPlan *plan = puremp_quadratic_ideal_plan_new(k, max_bound);
    puremp_quadratic_zeta_free(k);
    assert(puremp_quadratic_ideal_plan_discriminant(plan) == -4);
    assert(puremp_quadratic_ideal_plan_through(plan) == max_bound);
    assert(!puremp_quadratic_ideal_plan_summatory(plan, max_bound + 1));
    integer(puremp_quadratic_ideal_plan_summatory(plan, 0), 0);
    integer(puremp_quadratic_ideal_plan_summatory(plan, 10), 9);
    PurempInt *ideal_count = puremp_quadratic_ideal_plan_summatory(plan, (UINT64_C(1) << 48) + 1);
    puremp_quadratic_ideal_plan_free(plan);
    integer(ideal_count, INT64_C(221069929749819));
    assert(puremp_character_real_value(chi, 3) == -1);
    puremp_character_free(chi);
    PurempMatrix *poly = puremp_euler_factor_polynomial(split);
    puremp_euler_factor_free(split);
    assert(puremp_matrix_cols(poly) == 3);
    exact(puremp_matrix_get(poly, 0, 1), "-2");
    puremp_matrix_free(poly);
    integer(puremp_dirichlet_series_coefficient(series, 5), 2);
    integer(puremp_dirichlet_series_summatory(series, 10), 9);
    puremp_dirichlet_series_free(series);
    k = puremp_quadratic_zeta_new(5);
    exact(puremp_quadratic_zeta_at_nonpositive(k, 1), "1/30");
    puremp_quadratic_zeta_free(k);
}

/* For D=-4, zeta_K(s) = zeta(s) beta(s). Numerical references
 * from 105 decimal digits, with digamma and Stieltjes sums at the
 * pole and the complex argument s=1+i. */
static void quadratic_values(const PurempFloat *one, const PurempFloat *two,
                             const PurempComplex *z1, const PurempComplex *s) {
    PurempQuadraticZeta *k = puremp_quadratic_zeta_new(-4);
    expect(puremp_quadratic_zeta_residue(k, 53, 0), 0.7853981633974483);
    expect(puremp_quadratic_zeta_finite_part(k, 53, 0), 0.6462454398948133);
    expect(puremp_quadratic_zeta_euler_kronecker(k, 53, 0), 0.8228252496788471);
    expect(puremp_quadratic_zeta_value(k, two, 53, 0), 1.506703009922985);
    expect(puremp_quadratic_zeta_derivative(k, two, 53, 0), -0.7245670117974873);
    pair(puremp_quadratic_zeta_complex_value(k, s, 53, 0), 0.6651468556000628, -0.6958798110589699);
    pair(puremp_quadratic_zeta_complex_derivative(k, s, 53, 0), 0.8705639106953195, -0.03866741886460269);
    pair(puremp_quadratic_zeta_completed(k, s, 53, 0), -0.20186307164751566, -0.24782220132437438);
    pair(puremp_quadratic_zeta_xi(k, s, 53, 0), 0.22484263648594502, 0.022979564838429372);
    pair(puremp_quadratic_zeta_xi(k, z1, 53, 0), 0.25, 0);
    pair(puremp_quadratic_zeta_completed_derivative(k, s, 53, 0), 0.5019301420152659, -0.24552667201393827);
    pair(puremp_quadratic_zeta_xi_derivative(k, s, 53, 0), 0.018688930499952763, 0.047954234704899235);
    pair(puremp_quadratic_zeta_xi_derivative(k, z1, 53, 0), 0.0252199247319785, 0);
    assert(!puremp_quadratic_zeta_completed_derivative(k, z1, 53, 0));
    assert(!puremp_quadratic_zeta_xi_derivative(k, s, 0, 0));
    assert(!puremp_quadratic_zeta_residue(NULL, 53, 0));
    assert(!puremp_quadratic_zeta_finite_part(k, 0, 0));
    assert(!puremp_quadratic_zeta_euler_kronecker(k, 53, 5));
    assert(!puremp_quadratic_zeta_value(k, one, 53, 0));
    assert(!puremp_quadratic_zeta_derivative(k, one, 53, 0));
    assert(!puremp_quadratic_zeta_complex_value(k, z1, 53, 0));
    assert(!puremp_quadratic_zeta_complex_derivative(k, z1, 53, 0));
    assert(!puremp_quadratic_zeta_completed(k, z1, 53, 0));
    assert(!puremp_quadratic_zeta_xi(k, NULL, 53, 0));
    puremp_quadratic_zeta_free(k);
    k = puremp_quadratic_zeta_new(5);
    expect(puremp_quadratic_zeta_residue(k, 53, 0), 0.43040894096400406);
    expect(puremp_quadratic_zeta_euler_kronecker(k, 53, 0), 1.4048951416170377);
    puremp_quadratic_zeta_free(k);
}

static void tail_bounds(void) {
    PurempDirichletSeries *a = puremp_dirichlet_series_zeta(32);
    PurempRat *bound = puremp_rat_from_str("1");
    PurempFloat *x = puremp_float_from_double(2., 96);
    PurempComplex *z = puremp_complex_new(x, x);
    PurempInterval *r = puremp_dirichlet_series_enclose_sum(a, x, bound, 0, 100);
    PurempComplexInterval *v = puremp_dirichlet_series_enclose_complex_sum(a, z, bound, 0, 100);
    expect(puremp_dirichlet_series_partial_sum_derivative(a, x, 53, 0), -0.79967117906459843);
    pair(puremp_dirichlet_series_complex_partial_sum_derivative(a, z, 53, 0),
        0.16594855327903369588465, 0.08831194513115888359981);
    assert(!puremp_dirichlet_series_partial_sum_derivative(NULL, x, 53, 0));
    assert(!puremp_dirichlet_series_complex_partial_sum_derivative(a, z, 53, 5));
    assert(!puremp_dirichlet_series_enclose_sum_derivative(a, x, bound, 1, 100));
    assert(!puremp_dirichlet_series_enclose_complex_sum_derivative(a, z, NULL, 0, 100));
    PurempInterval *dr = puremp_dirichlet_series_enclose_sum_derivative(a, x, bound, 0, 100);
    PurempComplexInterval *dv = puremp_dirichlet_series_enclose_complex_sum_derivative(a, z, bound, 0, 100);
    assert(r && v && puremp_interval_precision(r) == 100);
    assert(!puremp_dirichlet_series_enclose_sum(a, x, bound, 1, 100));
    assert(!puremp_dirichlet_series_enclose_sum(NULL, x, bound, 0, 100));
    assert(!puremp_dirichlet_series_enclose_complex_sum(a, z, bound, 0, 0));
    assert(!puremp_dirichlet_series_enclose_complex_sum(a, z, NULL, 0, 100));
    puremp_dirichlet_series_free(a);
    puremp_rat_free(bound);
    PurempInterval *re = puremp_complex_interval_real(v);
    PurempInterval *im = puremp_complex_interval_imag(v);
    puremp_complex_interval_free(v);
    puremp_complex_interval_free(NULL);
    assert(!puremp_complex_interval_real(NULL));
    PurempFloat *t = puremp_float_riemann_zeta(x, 140, 0);
    PurempComplex *value = puremp_complex_riemann_zeta(z, 140, 0);
    PurempFloat *u = puremp_complex_real(value);
    PurempFloat *w = puremp_complex_imag(value);
    assert(puremp_interval_contains(r, t) == 1);
    assert(puremp_interval_contains(re, u) == 1);
    assert(puremp_interval_contains(im, w) == 1);
    PurempFloat *dt = puremp_float_zeta_derivative(x, 140, 0);
    PurempComplex *dvalue = puremp_complex_zeta_derivative(z, 140, 0);
    PurempFloat *du = puremp_complex_real(dvalue);
    PurempFloat *dw = puremp_complex_imag(dvalue);
    PurempInterval *dre = puremp_complex_interval_real(dv);
    PurempInterval *dim = puremp_complex_interval_imag(dv);
    puremp_complex_interval_free(dv);
    puremp_complex_free(dvalue);
    assert(puremp_interval_contains(dr, dt) == 1);
    assert(puremp_interval_contains(dre, du) == 1);
    assert(puremp_interval_contains(dim, dw) == 1);
    puremp_float_free(dt);
    puremp_float_free(du);
    puremp_float_free(dw);
    puremp_interval_free(dr);
    puremp_interval_free(dre);
    puremp_interval_free(dim);
    puremp_float_free(t);
    puremp_float_free(u);
    puremp_float_free(w);
    puremp_float_free(x);
    puremp_interval_free(re);
    puremp_interval_free(im);
    puremp_interval_free(r);
    puremp_complex_free(value);
    puremp_complex_free(z);
}

int main(void) {
    tail_bounds();
    PurempFloat *zero = puremp_float_from_double(0, 53);
    PurempFloat *one = puremp_float_from_double(1, 53);
    PurempFloat *two = puremp_float_from_double(2, 53);
    PurempComplex *s = puremp_complex_new(one, one);
    PurempComplex *z1 = puremp_complex_new(one, zero);
    PurempComplex *z2 = puremp_complex_new(two, zero);
    special_values();
    stieltjes();
    gram_points();
    hardy();
    hardy_zeros();
    characters(one, s);
    factored_ideal_norms();
    quadratic_ideals();
    quadratic_values(one, two, z1, s);
    hurwitz(zero, one, s);
    expect(puremp_float_dirichlet_eta(one, 3, 2), 0.75);
    expect(puremp_float_dirichlet_eta(one, 3, 3), 0.625);
    expect(puremp_float_dirichlet_beta(two, 53, 0), 0.915965594177219);
    expect(puremp_float_dirichlet_eta_derivative(one, 53, 0), 0.15986890374243098);
    expect(puremp_float_dirichlet_beta_derivative(one, 53, 0), 0.19290131679691244);
    pair(puremp_complex_dirichlet_eta_derivative(s, 53, 0), 0.1541423273253962, -0.06822985351613062);
    pair(puremp_complex_dirichlet_beta_derivative(s, 53, 0), 0.14236225385734774, -0.15031441647989063);
    assert(!puremp_float_dirichlet_eta_derivative(NULL, 53, 0));
    assert(!puremp_complex_dirichlet_beta_derivative(s, 53, 5));
    expect(puremp_float_zeta_regularized(one, 53, 0), 0.5772156649015329);
    expect(puremp_float_zeta_derivative(zero, 53, 0), -0.9189385332046728);
    expect(puremp_float_zeta_regularized_derivative(one, 53, 0), 0.07281584548367673);
    expect(puremp_float_zeta_log_derivative(two, 53, 0), -0.5699609930945329);
    pair(puremp_complex_zeta_log_derivative(s, 53, 0), 0.5296262111410033, 0.8258984672396207);
    assert(!puremp_float_zeta_log_derivative(one, 53, 0));
    assert(!puremp_complex_zeta_log_derivative(z1, 53, 0));
    assert(!puremp_complex_zeta_log_derivative(NULL, 53, 0));
    assert(!puremp_float_zeta_log_derivative(two, 0, 0));
    pair(puremp_complex_dirichlet_eta(s, 53, 0), 0.7265597750624633, 0.15809586390120733);
    pair(puremp_complex_dirichlet_beta(s, 53, 0), 0.8616306241992917, 0.17644915198349997);
    pair(puremp_complex_riemann_zeta(s, 53, 0), 0.5821580597520036, -0.9268485643308071);
    pair(puremp_complex_zeta_derivative(s, 53, 0), 1.073808976115708, -0.010079844187632442);
    pair(puremp_complex_zeta_regularized(s, 53, 0), 0.5821580597520036, 0.07315143566919292);
    pair(puremp_complex_zeta_regularized_derivative(s, 53, 0), 0.07380897611570794, -0.010079844187632442);
    expect(puremp_float_riemann_xi(one, 53, 0), 0.5);
    pair(puremp_complex_riemann_xi(s, 53, 0), 0.48845380224722557, 0.011301371570289482);
    expect(puremp_float_riemann_siegel_theta(one, 53, 0), -1.7675479528122904);
    expect(puremp_float_hardy_z(one, 53, 0), -0.7363054628673177);
    pair(puremp_complex_digamma(s, 53, 0), 0.09465032062247698, 1.0766740474685812);
    pair(puremp_complex_polygamma(s, 1, 53, 0), 0.4630000966227638, -0.7942335427593189);
    pair(puremp_complex_gamma_r(z2, 53, 0), 0.3183098861837907, 0);
    pair(puremp_complex_gamma_c(z1, 53, 0), 0.3183098861837907, 0);
    pair(puremp_complex_completed_zeta(z2, 53, 0), 0.5235987755982989, 0);
    PurempCharacter *beta = puremp_character_quadratic(-4);
    pair(puremp_character_completed_l(beta, z1, 53, 0), 1, 0);
    puremp_character_free(beta);
    assert(!puremp_complex_riemann_zeta(z1, 53, 0));
    assert(!puremp_complex_completed_zeta(z1, 53, 0));
    assert(!puremp_complex_gamma_r(NULL, 53, 0));
    assert(!puremp_complex_dirichlet_beta(s, 0, 0));
    assert(!puremp_complex_dirichlet_eta(s, 53, 5));
    assert(!puremp_float_dirichlet_eta(NULL, 53, 0));
    assert(!puremp_float_dirichlet_beta(one, 0, 0));
    assert(!puremp_complex_polygamma(s, UINT64_MAX, 53, 0));
    puremp_complex_free(s);
    puremp_complex_free(z1);
    puremp_complex_free(z2);
    puremp_float_free(zero);
    puremp_float_free(one);
    puremp_float_free(two);
    return 0;
}
