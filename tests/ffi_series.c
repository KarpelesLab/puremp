/* Exercise exact coefficient vectors, ownership and arithmetic from C. */
#include "puremp.h"
#include <assert.h>
#include <stddef.h>

static PurempMatrix *matrix(size_t rows, size_t cols, const char *const *strings) {
    PurempRat *values[64];
    const PurempRat *refs[64];
    size_t count = rows * cols;
    assert(count <= 64);
    for (size_t i = 0; i < count; ++i) {
        values[i] = puremp_rat_from_str(strings[i]);
        assert(values[i]);
        refs[i] = values[i];
    }
    PurempMatrix *result = puremp_matrix_new(rows, cols, count ? refs : NULL, count);
    for (size_t i = 0; i < count; ++i)
        puremp_rat_free(values[i]);
    assert(result);
    return result;
}

static void exact(PurempRat *x, const char *s) {
    PurempRat *expected = puremp_rat_from_str(s);
    assert(x && expected && puremp_rat_cmp(x, expected) == 0);
    puremp_rat_free(expected);
    puremp_rat_free(x);
}

static void integer(PurempInt *x, int64_t i) {
    PurempInt *expected = puremp_int_from_i64(i);
    assert(x && expected && puremp_int_cmp(x, expected) == 0);
    puremp_int_free(expected);
    puremp_int_free(x);
}

static void row(PurempMatrix *m, size_t cols, const char *const *values) {
    assert(puremp_matrix_rows(m) == 1 && puremp_matrix_cols(m) == cols);
    for (size_t i = 0; i < cols; ++i)
        exact(puremp_matrix_get(m, 0, i), values[i]);
    puremp_matrix_free(m);
}

static void integer_matrices(void) {
    int64_t small[] = { INT64_MIN, -1, 0, INT64_MAX };
    PurempMatrix *m = puremp_matrix_from_i64(2, 2, small, 4);
    small[0] = 0;
    integer(puremp_matrix_get_integer(m, 0, 0), INT64_MIN);
    integer(puremp_matrix_get_integer(m, 0, 1), -1);
    integer(puremp_matrix_get_integer(m, 1, 0), 0);
    integer(puremp_matrix_get_integer(m, 1, 1), INT64_MAX);
    assert(!puremp_matrix_get_integer(m, 0, 2));
    assert(!puremp_matrix_get_integer(m, SIZE_MAX, 0));
    puremp_matrix_free(m);
    assert(!puremp_matrix_get_integer(NULL, 0, 0));
    assert(!puremp_matrix_from_i64(1, 4, NULL, 4));
    assert(!puremp_matrix_from_i64(2, 2, small, 3));
    assert(!puremp_matrix_from_i64(SIZE_MAX, 2, NULL, 0));
    row(puremp_matrix_from_i64(1, 0, NULL, 0), 0, NULL);
    row(puremp_matrix_from_ints(1, 0, NULL, 0), 0, NULL);

    PurempInt *two = puremp_int_from_i64(2);
    PurempInt *large = puremp_int_pow(two, 4096);
    const PurempInt *values[] = { two, NULL, large };
    assert(!puremp_matrix_from_ints(1, 3, values, 3));
    assert(!puremp_matrix_from_ints(1, 2, NULL, 2));
    assert(!puremp_matrix_from_ints(2, SIZE_MAX, NULL, 0));
    values[1] = large;
    m = puremp_matrix_from_ints(1, 3, values, 3);
    puremp_int_free(two);
    puremp_int_free(large);
    integer(puremp_matrix_get_integer(m, 0, 0), 2);
    PurempInt *copy = puremp_matrix_get_integer(m, 0, 2);
    puremp_matrix_free(m);
    two = puremp_int_from_i64(2);
    large = puremp_int_pow(two, 4096);
    assert(puremp_int_cmp(large, copy) == 0);
    puremp_int_free(copy);
    puremp_int_free(two);
    puremp_int_free(large);

    m = matrix(1, 2, (const char *[]) { "-3/2", "6/3" });
    assert(!puremp_matrix_get_integer(m, 0, 0));
    integer(puremp_matrix_get_integer(m, 0, 1), 2);
    puremp_matrix_free(m);
}

static void series(void) {
    PurempMatrix *input = matrix(1, 4, (const char *[]) { "1", "2", "3", "4" });
    PurempDirichletSeries *n = puremp_dirichlet_series_new(input);
    puremp_matrix_free(input);
    assert(puremp_dirichlet_series_through(n) == 4);
    assert(puremp_dirichlet_series_is_multiplicative(n) == 1);
    integer(puremp_dirichlet_series_coefficient(n, 1), 1);
    assert(!puremp_dirichlet_series_coefficient(n, 0));
    assert(!puremp_dirichlet_series_coefficient(n, 5));
    assert(!puremp_dirichlet_series_truncate(n, 5));
    integer(puremp_dirichlet_series_summatory(n, 0), 0);
    integer(puremp_dirichlet_series_summatory(n, 4), 10);
    assert(!puremp_dirichlet_series_summatory(n, 5));
    row(puremp_dirichlet_series_partial_sums(n), 4, (const char *[]) { "1", "3", "6", "10" });
    PurempDirichletSeries *z = puremp_dirichlet_series_zeta(4);
    PurempDirichletSeries *sigma = puremp_dirichlet_series_divisor_sigma(1, 4);
    PurempDirichletSeries *nz = puremp_dirichlet_series_convolve(n, z);
    PurempDirichletSeries *mu = puremp_dirichlet_series_inverse(z);
    PurempDirichletSeries *power = puremp_dirichlet_series_pow(z, -1);
    PurempDirichletSeries *unit = puremp_dirichlet_series_unit(4);
    PurempDirichletSeries *shorter = puremp_dirichlet_series_truncate(nz, 3);
    puremp_dirichlet_series_free(z);
    puremp_dirichlet_series_free(n);
    row(puremp_dirichlet_series_coefficients(sigma), 4, (const char *[]) { "1", "3", "4", "7" });
    row(puremp_dirichlet_series_coefficients(nz), 4, (const char *[]) { "1", "3", "4", "7" });
    row(puremp_dirichlet_series_coefficients(mu), 4, (const char *[]) { "1", "-1", "-1", "0" });
    row(puremp_dirichlet_series_coefficients(power), 4, (const char *[]) { "1", "-1", "-1", "0" });
    row(puremp_dirichlet_series_coefficients(unit), 4, (const char *[]) { "1", "0", "0", "0" });
    assert(puremp_dirichlet_series_through(shorter) == 3);
    assert(!puremp_dirichlet_series_convolve(unit, shorter));

    PurempCharacter *chi = puremp_character_quadratic(-4);
    PurempDirichletSeries *beta = puremp_dirichlet_series_from_character(chi, 4);
    PurempDirichletSeries *twisted = puremp_dirichlet_series_twist(nz, chi);
    puremp_character_free(chi);
    row(puremp_dirichlet_series_coefficients(beta), 4, (const char *[]) { "1", "0", "-1", "0" });
    row(puremp_dirichlet_series_coefficients(twisted), 4, (const char *[]) { "1", "0", "-4", "0" });
    chi = puremp_character_from_exponents(5, 4, (const size_t[]) { SIZE_MAX, 0, 1, 3, 2 });
    assert(!puremp_dirichlet_series_twist(nz, chi));
    row(puremp_dirichlet_series_twisted_summatory(nz, chi, 4), 4, (const char *[]) { "1", "3", "7", "4" });
    puremp_character_free(chi);

    PurempDirichletSeries *tau = puremp_dirichlet_series_ramanujan_tau(6);
    integer(puremp_dirichlet_series_coefficient(tau, 6), -6048);
    integer(puremp_int_ramanujan_tau(6), -6048);
    assert(!puremp_int_ramanujan_tau(65537));
    assert(!puremp_dirichlet_series_zeta(SIZE_MAX));
    assert(puremp_dirichlet_series_through(NULL) == SIZE_MAX);
    assert(puremp_dirichlet_series_is_multiplicative(NULL) == -1);
    PurempMatrix *empty = matrix(1, 0, NULL);
    PurempDirichletSeries *none = puremp_dirichlet_series_new(empty);
    assert(puremp_dirichlet_series_through(none) == 0);
    row(puremp_dirichlet_series_coefficients(none), 0, NULL);
    assert(!puremp_dirichlet_series_inverse(none));
    assert(!puremp_qexpansion_new(empty, 0));
    puremp_matrix_free(empty);
    PurempDirichletSeries *handles[] = { nz, sigma, mu, power, unit, shorter, beta, twisted, tau, none, NULL };
    for (size_t i = 0; i < sizeof(handles) / sizeof(*handles); ++i)
        puremp_dirichlet_series_free(handles[i]);
}

static void convolution_roots(void) {
    PurempDirichletSeries *a = puremp_dirichlet_series_divisor_sigma(0, 6);
    PurempDirichletSeries *z = puremp_dirichlet_series_root(a, 2);
    PurempDirichletSeries *mu = puremp_dirichlet_series_pow_ratio(a, -1, 2);
    puremp_dirichlet_series_free(a);
    row(puremp_dirichlet_series_coefficients(z), 6, (const char *[]) { "1", "1", "1", "1", "1", "1" });
    row(puremp_dirichlet_series_coefficients(mu), 6, (const char *[]) { "1", "-1", "-1", "0", "-1", "1" });
    assert(!puremp_dirichlet_series_root(z, 2));
    assert(!puremp_dirichlet_series_root(z, 0));
    assert(!puremp_dirichlet_series_pow_ratio(z, 1, 0));
    assert(!puremp_dirichlet_series_pow_ratio(z, -3, 2));
    assert(!puremp_dirichlet_series_root(NULL, 1));
    assert(!puremp_dirichlet_series_pow_ratio(NULL, 1, 1));
    PurempDirichletSeries *reduced = puremp_dirichlet_series_pow_ratio(z, INT64_MIN, UINT64_C(1) << 63);
    puremp_dirichlet_series_free(z);
    puremp_dirichlet_series_free(mu);
    integer(puremp_dirichlet_series_coefficient(reduced, 2), -1);
    puremp_dirichlet_series_free(reduced);

    PurempMatrix *m = matrix(1, 2, (const char *[]) { "1", "18446744073709551615" });
    a = puremp_dirichlet_series_new(m);
    puremp_matrix_free(m);
    z = puremp_dirichlet_series_root(a, UINT64_MAX);
    puremp_dirichlet_series_free(a);
    integer(puremp_dirichlet_series_coefficient(z, 2), 1);
    puremp_dirichlet_series_free(z);

    m = matrix(1, 4, (const char *[]) { "1", "2", "0", "0" });
    a = puremp_dirichlet_series_new(m);
    puremp_matrix_free(m);
    assert(!puremp_dirichlet_series_root(a, 2));
    PurempDirichletSeries *first = puremp_dirichlet_series_truncate(a, 3);
    puremp_dirichlet_series_free(a);
    z = puremp_dirichlet_series_root(first, 2);
    puremp_dirichlet_series_free(first);
    row(puremp_dirichlet_series_coefficients(z), 3, (const char *[]) { "1", "1", "0" });
    puremp_dirichlet_series_free(z);
}

static void power_free(void) {
    integer(puremp_dirichlet_series_squarefree_count(1000000000000), 607927102274);
    integer(puremp_dirichlet_series_power_free_count(3, 100), 85);
    assert(!puremp_dirichlet_series_power_free_count(1, 100));
    assert(!puremp_power_free_plan_new(0, UINT64_MAX));
    assert(!puremp_power_free_plan_exponent(NULL));
    assert(!puremp_power_free_plan_count(NULL, 0));
    puremp_power_free_plan_free(NULL);
    uint64_t n = 42;
    assert(!puremp_power_free_plan_through(NULL, &n) && n == 42);
    PurempPowerFreePlan *p = puremp_power_free_plan_new(2, 100);
    assert(p && puremp_power_free_plan_exponent(p) == 2);
    assert(!puremp_power_free_plan_through(p, NULL));
    assert(puremp_power_free_plan_through(p, &n) && n == 100);
    integer(puremp_power_free_plan_count(p, 0), 0);
    integer(puremp_power_free_plan_count(p, n), 61);
    assert(!puremp_power_free_plan_count(p, n + 1));
    puremp_power_free_plan_free(p);
    p = puremp_power_free_plan_new(UINT32_MAX, UINT64_MAX);
    assert(puremp_power_free_plan_exponent(p) == UINT32_MAX);
    assert(puremp_power_free_plan_through(p, &n) && n == UINT64_MAX);
    PurempInt *large = puremp_power_free_plan_count(p, n);
    puremp_power_free_plan_free(p);
    PurempInt *expected = puremp_int_from_str("18446744073709551615");
    assert(large && expected && puremp_int_cmp(large, expected) == 0);
    puremp_int_free(large);
    puremp_int_free(expected);
}

static void character_families(void) {
    assert(!puremp_character_family_all(0));
    assert(!puremp_character_family_primitive(65537));
    assert(!puremp_character_family_of_conductor(5, 3));
    assert(!puremp_character_family_modulus(NULL));
    assert(puremp_character_family_conductor(NULL) == SIZE_MAX);
    assert(puremp_character_family_count(NULL) == SIZE_MAX);
    assert(!puremp_character_family_counts_by_parity(NULL));
    assert(puremp_character_family_orthogonality(NULL, 0, 0) == INT32_MIN);
    assert(!puremp_character_family_orthogonality_by_parity(NULL, 0, 0));
    puremp_character_family_free(NULL);

    PurempCharacterFamily *f = puremp_character_family_all(5);
    assert(f && puremp_character_family_modulus(f) == 5);
    assert(puremp_character_family_conductor(f) == 0);
    assert(puremp_character_family_count(f) == 4);
    assert(puremp_character_family_orthogonality(f, 1, 6) == 4);
    puremp_character_family_free(f);
    f = puremp_character_family_primitive(2);
    assert(puremp_character_family_count(f) == 0);
    puremp_character_family_free(f);
    f = puremp_character_family_of_conductor(15, 5);
    assert(puremp_character_family_modulus(f) == 15);
    assert(puremp_character_family_conductor(f) == 5);
    assert(puremp_character_family_count(f) == 3);
    row(puremp_character_family_counts_by_parity(f), 2, (const char *[]) { "1", "2" });
    assert(puremp_character_family_orthogonality(f, 1, 6) == 0);
    assert(puremp_character_family_orthogonality(f, 1, 2) == -1);
    row(puremp_character_family_orthogonality_by_parity(f, 1, 4), 2, (const char *[]) { "1", "-2" });

    PurempDirichletSeries *s = puremp_dirichlet_series_zeta(3);
    assert(!puremp_character_family_twisted_second_moment(NULL, s, 0));
    assert(!puremp_character_family_twisted_second_moment(f, NULL, 0));
    assert(!puremp_character_family_twisted_second_moment(f, s, 4));
    assert(!puremp_character_family_twisted_second_moment_by_parity(NULL, s, 0));
    assert(!puremp_character_family_twisted_second_moment_by_parity(f, NULL, 0));
    assert(!puremp_character_family_twisted_second_moment_by_parity(f, s, SIZE_MAX));
    PurempInt *total = puremp_character_family_twisted_second_moment(f, s, 3);
    PurempMatrix *moments = puremp_character_family_twisted_second_moment_by_parity(f, s, 3);
    puremp_dirichlet_series_free(s);
    puremp_character_family_free(f);
    integer(total, 4);
    row(moments, 2, (const char *[]) { "0", "4" });
}

static void summatory(void) {
    integer(puremp_dirichlet_series_divisor_count_summatory(0), 0);
    integer(puremp_dirichlet_series_divisor_count_summatory(1000000000000), 27785452449086);
    integer(puremp_dirichlet_series_divisor_sigma_summatory(0, 10), 27);
    integer(puremp_dirichlet_series_divisor_sigma_summatory(1, 10), 87);
    integer(puremp_dirichlet_series_divisor_sigma_summatory(2, 10), 469);
    PurempInt *large = puremp_dirichlet_series_divisor_sigma_summatory(10, 100);
    PurempInt *expected = puremp_int_from_str("960424183254006189419");
    assert(large && expected && puremp_int_cmp(large, expected) == 0);
    puremp_int_free(large);
    puremp_int_free(expected);
    integer(puremp_dirichlet_series_mertens(10), -1);
    integer(puremp_dirichlet_series_euler_phi_summatory(10), 32);
    assert(!puremp_dirichlet_series_divisor_count_summatory((UINT64_C(1) << 48) + 1));
    assert(!puremp_dirichlet_series_divisor_sigma_summatory(513, 1));
    assert(!puremp_dirichlet_series_divisor_sigma_summatory(512, 1 << 20));
    assert(!puremp_dirichlet_series_mertens((UINT64_C(1) << 40) + 1));
    assert(!puremp_dirichlet_series_euler_phi_summatory(UINT64_MAX));

    assert(!puremp_mertens_plan_new(UINT64_MAX));
    assert(puremp_mertens_plan_through(NULL) == UINT64_MAX);
    puremp_mertens_plan_free(NULL);
    PurempMertensPlan *plan = puremp_mertens_plan_new(0);
    assert(puremp_mertens_plan_through(plan) == 0);
    integer(puremp_mertens_plan_mertens(plan, 0), 0);
    integer(puremp_mertens_plan_euler_phi_summatory(plan, 0), 0);
    puremp_mertens_plan_free(plan);
    plan = puremp_mertens_plan_new(1000000);
    assert(puremp_mertens_plan_through(plan) == 1000000);
    integer(puremp_mertens_plan_mertens(plan, 10), -1);
    integer(puremp_mertens_plan_euler_phi_summatory(plan, 10), 32);
    assert(!puremp_mertens_plan_mertens(NULL, 0));
    assert(!puremp_mertens_plan_euler_phi_summatory(plan, 1000001));
    PurempInt *sentinel = puremp_int_from_i64(42);
    PurempInt *phi = sentinel;
    assert(!puremp_mertens_plan_mertens_and_totient(plan, 0, NULL));
    assert(!puremp_mertens_plan_mertens_and_totient(NULL, 0, &phi));
    assert(!puremp_mertens_plan_mertens_and_totient(plan, 1000001, &phi));
    assert(phi == sentinel);
    PurempInt *m = puremp_mertens_plan_mertens_and_totient(plan, 1000000, &phi);
    puremp_mertens_plan_free(plan);
    integer(sentinel, 42);
    integer(m, 212);
    integer(phi, 303963552392);
}

static void expansions(void) {
    PurempMatrix *input = matrix(1, 3, (const char *[]) { "1", "0", "1/2" });
    PurempQExpansion *f = puremp_qexpansion_new(input, -1);
    assert(!puremp_dirichlet_series_new(input));
    assert(!puremp_qexpansion_new(input, INT32_MIN));
    puremp_matrix_free(input);
    assert(puremp_qexpansion_first_exponent(f) == -1 && puremp_qexpansion_through(f) == 1);
    assert(!puremp_qexpansion_coefficient(f, -2));
    assert(!puremp_qexpansion_to_dirichlet_series(f));
    row(puremp_qexpansion_coefficients(f), 3, (const char *[]) { "1", "0", "1/2" });
    PurempQExpansion *j = puremp_qexpansion_j_invariant(3);
    PurempQExpansion *head = puremp_qexpansion_truncate(j, -1);
    PurempQExpansion *theta = puremp_qexpansion_theta(j);
    assert(puremp_qexpansion_through(head) == -1);
    exact(puremp_qexpansion_coefficient(j, 0), "744");
    exact(puremp_qexpansion_coefficient(theta, -1), "-1");
    PurempCharacter *chi = puremp_character_quadratic(-4);
    PurempQExpansion *twist = puremp_qexpansion_twist(j, chi);
    puremp_character_free(chi);
    exact(puremp_qexpansion_coefficient(twist, -1), "-1");
    exact(puremp_qexpansion_coefficient(twist, 0), "0");

    PurempQExpansion *e4 = puremp_qexpansion_eisenstein(4, 6);
    PurempQExpansion *e8 = puremp_qexpansion_mul(e4, e4);
    PurempQExpansion *sum = puremp_qexpansion_add(e8, e4);
    PurempQExpansion *difference = puremp_qexpansion_sub(e8, e4);
    PurempRat *half = puremp_rat_from_str("1/2");
    PurempQExpansion *scaled = puremp_qexpansion_scale(e4, half);
    puremp_rat_free(half);
    exact(puremp_qexpansion_coefficient(e8, 1), "480");
    exact(puremp_qexpansion_coefficient(sum, 1), "720");
    exact(puremp_qexpansion_coefficient(difference, 1), "240");
    exact(puremp_qexpansion_coefficient(scaled, 1), "120");
    PurempQExpansion *derivative = puremp_qexpansion_serre_derivative(e4, 4);
    exact(puremp_qexpansion_coefficient(derivative, 0), "-1/3");

    PurempQExpansion *delta = puremp_qexpansion_discriminant(8);
    PurempQExpansion *u = puremp_qexpansion_u_operator(delta, 2);
    PurempQExpansion *v = puremp_qexpansion_v_operator(delta, 2);
    PurempQExpansion *hecke = puremp_qexpansion_hecke(delta, 12, 2);
    PurempDirichletSeries *tau = puremp_qexpansion_to_dirichlet_series(delta);
    puremp_qexpansion_free(delta);
    integer(puremp_dirichlet_series_coefficient(tau, 4), -1472);
    puremp_dirichlet_series_free(tau);
    exact(puremp_qexpansion_coefficient(u, 2), "-1472");
    exact(puremp_qexpansion_coefficient(v, 2), "1");
    exact(puremp_qexpansion_coefficient(hecke, 2), "576");
    assert(!puremp_qexpansion_hecke(hecke, 12, 0));

    PurempQExpansion *partitions = puremp_qexpansion_partitions(10);
    PurempQExpansion *squares = puremp_qexpansion_theta_series(2, 10);
    exact(puremp_qexpansion_coefficient(partitions, 10), "42");
    exact(puremp_qexpansion_coefficient(squares, 5), "8");
    PurempMatrix *pair = matrix(1, 2, (const char *[]) { "1", "-1" });
    PurempQExpansion *product = puremp_qexpansion_q_product(pair, 10);
    assert(!puremp_qexpansion_eta_quotient(pair, 10));
    puremp_matrix_free(pair);
    exact(puremp_qexpansion_coefficient(product, 10), "42");
    pair = matrix(1, 2, (const char *[]) { "1", "24" });
    PurempQExpansion *eta = puremp_qexpansion_eta_quotient(pair, 4);
    puremp_matrix_free(pair);
    exact(puremp_qexpansion_coefficient(eta, 2), "-24");
    pair = matrix(0, 0, NULL);
    PurempQExpansion *unit = puremp_qexpansion_q_product(pair, 3);
    puremp_matrix_free(pair);
    exact(puremp_qexpansion_coefficient(unit, 0), "1");
    pair = matrix(2, 1, (const char *[]) { "1", "1" });
    assert(!puremp_qexpansion_eta_quotient(pair, 2));
    assert(!puremp_dirichlet_series_new(pair));
    puremp_matrix_free(pair);
    assert(!puremp_qexpansion_eisenstein(3, 6));
    assert(!puremp_qexpansion_partitions(SIZE_MAX));
    assert(puremp_qexpansion_first_exponent(NULL) == INT32_MIN);
    assert(puremp_qexpansion_through(NULL) == INT32_MIN);
    PurempQExpansion *handles[] = { f, j, head, theta, twist, e4, e8, sum,
        difference, scaled, derivative, u, v, hecke, partitions, squares, product, eta, unit, NULL };
    for (size_t i = 0; i < sizeof(handles) / sizeof(*handles); ++i)
        puremp_qexpansion_free(handles[i]);
}

static void euler_factors(void) {
    PurempMatrix *denominator = matrix(1, 3, (const char *[]) { "1", "-5", "6" });
    PurempMatrix *parameters = matrix(1, 2, (const char *[]) { "2", "3" });
    PurempMatrix *diagonal = matrix(2, 2, (const char *[]) { "2", "0", "0", "3" });
    PurempEulerFactor *f = puremp_euler_factor_new(denominator);
    PurempEulerFactor *roots = puremp_euler_factor_from_parameters(parameters);
    PurempEulerFactor *det = puremp_euler_factor_from_matrix(diagonal);
    assert(!puremp_euler_factor_from_matrix(denominator));
    assert(!puremp_euler_factor_new(parameters));
    assert(!puremp_euler_factor_from_parameters(diagonal));
    puremp_matrix_free(denominator);
    puremp_matrix_free(parameters);
    puremp_matrix_free(diagonal);
    assert(puremp_euler_factor_degree(f) == 2);
    row(puremp_euler_factor_polynomial(roots), 3, (const char *[]) { "1", "-5", "6" });
    row(puremp_euler_factor_polynomial(det), 3, (const char *[]) { "1", "-5", "6" });
    row(puremp_euler_factor_coefficients(f, 3), 4, (const char *[]) { "1", "5", "19", "65" });
    row(puremp_euler_factor_power_sums(f, 3), 4, (const char *[]) { "2", "5", "13", "35" });
    assert(!puremp_euler_factor_coefficients(f, SIZE_MAX));
    integer(puremp_euler_factor_coefficient(f, 3), 65);
    integer(puremp_euler_factor_power_sum(f, 3), 35);
    assert(!puremp_euler_factor_coefficient(f, UINT64_MAX));
    assert(!puremp_euler_factor_power_sum(f, UINT64_MAX));
    assert(!puremp_euler_factor_coefficient(NULL, 0));
    assert(!puremp_euler_factor_power_sum(NULL, 0));
    PurempMatrix *repeated = matrix(1, 2, (const char *[]) { "1", "1" });
    PurempEulerFactor *split = puremp_euler_factor_from_parameters(repeated);
    puremp_matrix_free(repeated);
    PurempInt *term = puremp_euler_factor_coefficient(split, UINT64_C(1000000000000));
    PurempInt *power = puremp_euler_factor_power_sum(split, UINT64_MAX);
    puremp_euler_factor_free(split);
    integer(term, INT64_C(1000000000001));
    integer(power, 2);

    PurempCharacter *chi = puremp_character_quadratic(-4);
    PurempEulerFactor *local = puremp_character_euler_factor(chi, 3);
    PurempEulerFactor *twist = puremp_euler_factor_twist(f, chi, 3);
    assert(!puremp_character_euler_factor(chi, 4));
    puremp_character_free(chi);
    PurempEulerFactor *sum = puremp_euler_factor_direct_sum(f, local);
    PurempEulerFactor *tensor = puremp_euler_factor_tensor(f, local);
    PurempEulerFactor *twice = puremp_euler_factor_direct_sum_power(f, 2);
    row(puremp_euler_factor_polynomial(twice), 5, (const char *[]) { "1", "-10", "37", "-60", "36" });
    puremp_euler_factor_free(twice);
    assert(!puremp_euler_factor_direct_sum_power(f, SIZE_MAX));
    PurempEulerFactor *sym = puremp_euler_factor_symmetric_power(f, 2);
    PurempEulerFactor *ext = puremp_euler_factor_exterior_power(f, 2);
    size_t shape[] = { 2, 1, 0 };
    PurempEulerFactor *hook = puremp_euler_factor_schur_functor(f, shape, 3);
    PurempInt *trace = puremp_euler_factor_schur_trace(f, shape, 2);
    shape[2] = 1;
    integer(puremp_euler_factor_schur_trace(f, shape, 3), 0);
    PurempEulerFactor *tall = puremp_euler_factor_schur_functor(f, shape, 3);
    integer(puremp_euler_factor_schur_trace(f, NULL, 0), 1);
    PurempEulerFactor *empty = puremp_euler_factor_schur_functor(f, NULL, 0);
    shape[1] = 3;
    assert(!puremp_euler_factor_schur_trace(f, shape, 3));
    assert(!puremp_euler_factor_schur_functor(f, shape, 3));
    assert(!puremp_euler_factor_schur_trace(NULL, NULL, 0));
    assert(!puremp_euler_factor_schur_functor(NULL, NULL, 0));
    assert(!puremp_euler_factor_schur_trace(f, NULL, 1));
    assert(!puremp_euler_factor_schur_functor(f, NULL, 1));
    puremp_euler_factor_free(f);
    integer(trace, 30);
    row(puremp_euler_factor_polynomial(hook), 3, (const char *[]) { "1", "-30", "216" });
    row(puremp_euler_factor_polynomial(tall), 1, (const char *[]) { "1" });
    row(puremp_euler_factor_polynomial(empty), 2, (const char *[]) { "1", "-1" });
    row(puremp_euler_factor_polynomial(local), 2, (const char *[]) { "1", "1" });
    row(puremp_euler_factor_polynomial(twist), 3, (const char *[]) { "1", "5", "6" });
    row(puremp_euler_factor_polynomial(sum), 4, (const char *[]) { "1", "-4", "1", "6" });
    row(puremp_euler_factor_polynomial(tensor), 3, (const char *[]) { "1", "5", "6" });
    row(puremp_euler_factor_polynomial(sym), 4, (const char *[]) { "1", "-19", "114", "-216" });
    row(puremp_euler_factor_polynomial(ext), 2, (const char *[]) { "1", "-6" });

    PurempInt *eigenvalue = puremp_int_from_i64(-24);
    PurempEulerFactor *hecke = puremp_euler_factor_hecke(eigenvalue, 12, 2);
    puremp_int_free(eigenvalue);
    PurempEulerFactor *tau = puremp_euler_factor_ramanujan(2);
    row(puremp_euler_factor_polynomial(hecke), 3, (const char *[]) { "1", "24", "2048" });
    row(puremp_euler_factor_polynomial(tau), 3, (const char *[]) { "1", "24", "2048" });
    assert(puremp_euler_factor_degree(NULL) == SIZE_MAX);
    assert(!puremp_euler_factor_ramanujan(4));
    PurempEulerFactor *handles[] = {
        roots, det, local, twist, sum, tensor, sym, ext, hook, tall, empty, hecke, tau, NULL
    };
    for (size_t i = 0; i < sizeof(handles) / sizeof(*handles); ++i)
        puremp_euler_factor_free(handles[i]);
}

static void local_duals(void) {
    PurempEulerFactor *tau = puremp_euler_factor_ramanujan(2);
    PurempInt *q = puremp_euler_factor_determinant(tau);
    PurempInt *one = puremp_int_from_i64(1);
    PurempInt *zero = puremp_int_from_i64(0);
    integer(puremp_euler_factor_determinant(tau), 2048);
    assert(puremp_euler_factor_is_pure(tau, q) == 1);
    assert(puremp_euler_factor_is_pure(tau, one) == 0);
    assert(puremp_euler_factor_is_pure(tau, zero) == -1);
    assert(puremp_euler_factor_is_pure(NULL, q) == -1);
    assert(puremp_euler_factor_is_pure(tau, NULL) == -1);
    PurempMatrix *trace = puremp_euler_factor_real_weil_polynomial(tau, q);
    PurempEulerFactor *copy = puremp_euler_factor_from_real_weil_polynomial(trace, q);
    row(trace, 2, (const char *[]) { "24", "1" });
    puremp_euler_factor_free(tau);
    assert(!puremp_euler_factor_scaled_dual(copy, one));
    assert(!puremp_euler_factor_real_weil_polynomial(copy, one));
    PurempEulerFactor *dual = puremp_euler_factor_scaled_dual(copy, q);
    PurempEulerFactor *adj = puremp_euler_factor_scaled_adjoint(copy, q);
    PurempEulerFactor *end = puremp_euler_factor_tensor(copy, dual);
    PurempEulerFactor *line = puremp_euler_factor_exact_quotient(end, adj);
    assert(!puremp_euler_factor_exact_quotient(adj, end));
    row(puremp_euler_factor_polynomial(line), 2, (const char *[]) { "1", "-2048" });
    PurempRat *scale = puremp_rat_from_str("1/2048");
    PurempEulerFactor *unit = puremp_euler_factor_scale_parameters_rational(line, scale);
    puremp_rat_free(scale);
    assert(puremp_euler_factor_is_pure(unit, one) == 1);
    PurempEulerFactor *handles[] = { copy, dual, adj, end, line, unit };
    for (size_t i = 0; i < sizeof(handles)/sizeof(*handles); ++i)
        puremp_euler_factor_free(handles[i]);
    puremp_int_free(one);
    puremp_int_free(zero);
    puremp_int_free(q);
}

static void euler_parameters(void) {
    /* Parameters 2 and 3. */
    PurempMatrix *sums = matrix(1, 3, (const char *[]) { "2", "5", "13" });
    PurempEulerFactor *f = puremp_euler_factor_from_power_sums(sums);
    puremp_matrix_free(sums);
    row(puremp_euler_factor_polynomial(f), 3, (const char *[]) { "1", "-5", "6" });
    PurempEulerFactor *cubed = puremp_euler_factor_base_change(f, 3);
    PurempEulerFactor *subst = puremp_euler_factor_substitute_power(f, 2);
    PurempInt *minus_two = puremp_int_from_i64(-2);
    PurempEulerFactor *scaled = puremp_euler_factor_scale_parameters(f, minus_two);
    puremp_int_free(minus_two);
    assert(!puremp_euler_factor_base_change(f, 0));
    assert(!puremp_euler_factor_substitute_power(f, 0));
    assert(!puremp_euler_factor_substitute_power(f, SIZE_MAX));
    assert(!puremp_euler_factor_scale_parameters(f, NULL));
    assert(!puremp_euler_factor_base_change(NULL, 2));
    puremp_euler_factor_free(f);
    row(puremp_euler_factor_polynomial(cubed), 3, (const char *[]) { "1", "-35", "216" });
    row(puremp_euler_factor_polynomial(subst), 5, (const char *[]) { "1", "0", "-5", "0", "6" });
    row(puremp_euler_factor_polynomial(scaled), 3, (const char *[]) { "1", "10", "24" });
    puremp_euler_factor_free(cubed);
    puremp_euler_factor_free(subst);
    puremp_euler_factor_free(scaled);

    sums = matrix(1, 3, (const char *[]) { "2", "5", "12" });
    assert(!puremp_euler_factor_from_power_sums(sums));
    puremp_matrix_free(sums);
    sums = matrix(1, 2, (const char *[]) { "1", "1/2" });
    assert(!puremp_euler_factor_from_power_sums(sums));
    puremp_matrix_free(sums);
    sums = matrix(2, 1, (const char *[]) { "1", "2" });
    assert(!puremp_euler_factor_from_power_sums(sums));
    puremp_matrix_free(sums);
    sums = matrix(1, 2, (const char *[]) { "2", "5" });
    assert(!puremp_euler_factor_from_power_sums(sums));
    puremp_matrix_free(sums);
}

static void euler_products(void) {
    PurempDirichletSeries *sigma = puremp_dirichlet_series_divisor_sigma(1, 6);
    PurempMatrix *table = puremp_dirichlet_series_to_euler_product(sigma);
    PurempEulerFactor *p2 = puremp_dirichlet_series_euler_factor(sigma, 2);
    puremp_dirichlet_series_free(sigma);
    row(puremp_euler_factor_polynomial(p2), 3, (const char *[]) { "1", "-3", "2" });
    puremp_euler_factor_free(p2);
    assert(puremp_matrix_rows(table) == 3 && puremp_matrix_cols(table) == 4);
    exact(puremp_matrix_get(table, 0, 0), "2");
    exact(puremp_matrix_get(table, 0, 3), "2");
    exact(puremp_matrix_get(table, 1, 0), "3");
    exact(puremp_matrix_get(table, 1, 3), "0");
    exact(puremp_matrix_get(table, 2, 0), "5");
    PurempEulerProductPlan *plan = puremp_euler_product_plan_new(6);
    assert(puremp_euler_product_plan_through(plan) == 6);
    PurempDirichletSeries *planned = puremp_euler_product_plan_expand(plan, table);
    integer(puremp_dirichlet_series_coefficient(planned, 6), 12);
    puremp_dirichlet_series_free(planned);
    PurempMatrix *zeta = matrix(3, 3, (const char *[]) {
        "2", "1", "-1", "3", "1", "-1", "5", "1", "-1" });
    planned = puremp_euler_product_plan_expand(plan, zeta);
    puremp_matrix_free(zeta);
    assert(!puremp_euler_product_plan_expand(plan, NULL));
    puremp_euler_product_plan_free(plan);
    row(puremp_dirichlet_series_coefficients(planned), 6, (const char *[]) { "1", "1", "1", "1", "1", "1" });
    puremp_dirichlet_series_free(planned);
    assert(!puremp_euler_product_plan_new(SIZE_MAX));
    assert(puremp_euler_product_plan_through(NULL) == SIZE_MAX);
    puremp_euler_product_plan_free(NULL);
    PurempDirichletSeries *copy = puremp_dirichlet_series_from_euler_product(table, 6);
    assert(!puremp_dirichlet_series_from_euler_product(table, 4));
    assert(!puremp_dirichlet_series_from_euler_product(table, 7));
    puremp_matrix_free(table);
    row(puremp_dirichlet_series_coefficients(copy), 6, (const char *[]) { "1", "3", "4", "7", "6", "12" });
    puremp_dirichlet_series_free(copy);
    table = matrix(1, 3, (const char *[]) { "3", "1", "-1" });
    assert(!puremp_dirichlet_series_from_euler_product(table, 2));
    puremp_matrix_free(table);
    table = matrix(1, 3, (const char *[]) { "2", "1", "1/2" });
    assert(!puremp_dirichlet_series_from_euler_product(table, 2));
    puremp_matrix_free(table);
    table = matrix(0, 0, NULL);
    copy = puremp_dirichlet_series_from_euler_product(table, 1);
    puremp_matrix_free(table);
    integer(puremp_dirichlet_series_coefficient(copy, 1), 1);
    table = puremp_dirichlet_series_to_euler_product(copy);
    assert(puremp_matrix_rows(table) == 0 && puremp_matrix_cols(table) == 0);
    puremp_matrix_free(table);
    puremp_dirichlet_series_free(copy);
}

static void factor_arrays(void) {
    PurempMatrix *denom = matrix(1, 3, (const char *[]) { "1", "-3", "2" });
    PurempEulerFactor *sigma2 = puremp_euler_factor_new(denom);
    puremp_matrix_free(denom);
    denom = matrix(1, 2, (const char *[]) { "1", "-1" });
    PurempEulerFactor *zeta = puremp_euler_factor_new(denom);
    puremp_matrix_free(denom);
    const PurempEulerFactor *factors[] = { sigma2, zeta, zeta, zeta };
    size_t primes[] = { 2, 3, 5, 7 };
    PurempEulerProductPlan *plan = puremp_euler_product_plan_new(8);
    PurempDirichletSeries *a = puremp_dirichlet_series_from_factors(primes, factors, 4, 8);
    PurempDirichletSeries *b = puremp_euler_product_plan_expand_factors(plan, primes, factors, 4);
    assert(!puremp_dirichlet_series_from_factors(primes, factors, 4, 6));
    assert(!puremp_euler_product_plan_expand_factors(plan, primes, factors, 3));
    assert(!puremp_dirichlet_series_from_factors(NULL, factors, 4, 8));
    assert(!puremp_dirichlet_series_from_factors(primes, NULL, 4, 8));
    assert(!puremp_dirichlet_series_from_factors(primes, factors, 4, SIZE_MAX));
    assert(!puremp_euler_product_plan_expand_factors(NULL, primes, factors, 4));
    assert(!puremp_euler_product_plan_expand_factors(plan, NULL, NULL, 0));
    assert(!puremp_euler_product_plan_expand_factors(plan, NULL, NULL, SIZE_MAX));
    primes[2] = 3;
    assert(!puremp_euler_product_plan_expand_factors(plan, primes, factors, 4));
    primes[2] = 5;
    factors[3] = NULL;
    assert(!puremp_dirichlet_series_from_factors(primes, factors, 4, 8));
    puremp_euler_factor_free(sigma2);
    puremp_euler_factor_free(zeta);
    puremp_euler_product_plan_free(plan);
    const char *expected[] = { "1", "3", "1", "7", "1", "3", "1", "15" };
    row(puremp_dirichlet_series_coefficients(a), 8, expected);
    row(puremp_dirichlet_series_coefficients(b), 8, expected);
    puremp_dirichlet_series_free(a);
    puremp_dirichlet_series_free(b);
    a = puremp_dirichlet_series_from_factors(NULL, NULL, 0, 0);
    assert(puremp_dirichlet_series_through(a) == 0);
    puremp_dirichlet_series_free(a);
    plan = puremp_euler_product_plan_new(1);
    b = puremp_euler_product_plan_expand_factors(plan, NULL, NULL, 0);
    puremp_euler_product_plan_free(plan);
    integer(puremp_dirichlet_series_coefficient(b, 1), 1);
    puremp_dirichlet_series_free(b);
}

static void rankin_cohen(void) {
    PurempQExpansion *a = puremp_qexpansion_eisenstein(4, 2);
    PurempQExpansion *b = puremp_qexpansion_eisenstein(6, 2);
    PurempQExpansion *product = puremp_qexpansion_rankin_cohen(a, b, 4, 6, 0);
    PurempQExpansion *bracket = puremp_qexpansion_rankin_cohen(a, b, 4, 6, 1);
    assert(!puremp_qexpansion_rankin_cohen(NULL, b, 4, 6, 1));
    assert(!puremp_qexpansion_rankin_cohen(a, NULL, 4, 6, 1));
    assert(!puremp_qexpansion_rankin_cohen(a, b, 4, 6, 513));
    assert(!puremp_qexpansion_rankin_cohen(a, b, 513, 6, 0));
    puremp_qexpansion_free(a);
    puremp_qexpansion_free(b);
    exact(puremp_qexpansion_coefficient(product, 1), "-264");
    puremp_qexpansion_free(product);
    /* [E4,E6]_1 = -3456 Delta. */
    row(puremp_qexpansion_coefficients(bracket), 3, (const char *[]) { "0", "-3456", "82944" });
    puremp_qexpansion_free(bracket);
}

static void basis(void) {
    PurempModularFormBasis *b = puremp_modular_form_basis_new(12, 8);
    assert(puremp_modular_form_basis_weight(b) == 12);
    assert(puremp_modular_form_basis_through(b) == 8);
    assert(puremp_modular_form_basis_dimension(b) == 2);
    assert(!puremp_modular_form_basis_form(b, 2));
    PurempQExpansion *delta = puremp_modular_form_basis_form(b, 1);
    PurempMatrix *coordinates = matrix(1, 2, (const char *[]) { "1/2", "-3/2" });
    PurempQExpansion *f = puremp_modular_form_basis_compose(b, coordinates);
    puremp_matrix_free(coordinates);
    coordinates = puremp_modular_form_basis_decompose(b, f);
    PurempMatrix *hecke = puremp_modular_form_basis_hecke_matrix(b, 2);
    assert(!puremp_modular_form_basis_hecke_matrix(b, 9));
    puremp_modular_form_basis_free(b);
    exact(puremp_qexpansion_coefficient(delta, 2), "-24");
    exact(puremp_qexpansion_coefficient(f, 1), "717/2");
    row(coordinates, 2, (const char *[]) { "1/2", "-3/2" });
    exact(puremp_matrix_get(hecke, 0, 0), "2049");
    exact(puremp_matrix_get(hecke, 1, 0), "-1296000");
    exact(puremp_matrix_get(hecke, 1, 1), "-24");
    puremp_matrix_free(hecke);
    puremp_qexpansion_free(delta);
    puremp_qexpansion_free(f);
    b = puremp_modular_form_basis_new(2, 0);
    assert(puremp_modular_form_basis_dimension(b) == 0);
    hecke = puremp_modular_form_basis_hecke_matrix(b, 2);
    assert(puremp_matrix_rows(hecke) == 0 && puremp_matrix_cols(hecke) == 0);
    puremp_matrix_free(hecke);
    puremp_modular_form_basis_free(b);
    assert(!puremp_modular_form_basis_new(12, 0));
    assert(puremp_modular_form_basis_dimension(NULL) == SIZE_MAX);
    assert(puremp_modular_form_basis_weight(NULL) == UINT32_MAX);
    assert(puremp_modular_form_basis_through(NULL) == SIZE_MAX);
    puremp_modular_form_basis_free(NULL);
}

static void eisenstein_series(void) {
    PurempCharacter *one = puremp_character_principal(1);
    PurempCharacter *beta = puremp_character_quadratic(-4);
    assert(!puremp_eisenstein_series_new(one, NULL, 1));
    assert(!puremp_eisenstein_series_new(NULL, beta, 1));
    assert(!puremp_eisenstein_series_new(one, beta, 2));
    assert(!puremp_eisenstein_series_new(one, one, 514));
    PurempEisensteinSeries *f = puremp_eisenstein_series_new(one, beta, 1);
    PurempEisensteinSeries *g = puremp_eisenstein_series_new(beta, one, 1);
    PurempEisensteinSeries *e2 = puremp_eisenstein_series_new(one, one, 2);
    puremp_character_free(one);
    puremp_character_free(beta);
    assert(f && g && e2);
    assert(puremp_eisenstein_series_level(f) == 4);
    assert(puremp_eisenstein_series_weight(f) == 1);
    assert(puremp_eisenstein_series_is_quasimodular(f) == 0);
    assert(puremp_eisenstein_series_is_quasimodular(e2) == 1);
    exact(puremp_eisenstein_series_constant_term(f), "1/4");
    exact(puremp_eisenstein_series_coefficient(g, 0), "1/4");
    exact(puremp_eisenstein_series_coefficient(e2, 0), "-1/24");
    exact(puremp_eisenstein_series_coefficient(f, 65537), "2");
    puremp_eisenstein_series_free(g);
    puremp_eisenstein_series_free(e2);
    assert(!puremp_eisenstein_series_coefficients(f, SIZE_MAX));
    assert(!puremp_eisenstein_series_q_expansion(f, 65537));
    assert(!puremp_eisenstein_series_euler_factor(f, 4));
    one = puremp_eisenstein_series_first_character(f);
    beta = puremp_eisenstein_series_second_character(f);
    PurempDirichletSeries *a = puremp_eisenstein_series_coefficients(f, 5);
    PurempQExpansion *q = puremp_eisenstein_series_q_expansion(f, 5);
    PurempEulerFactor *factor = puremp_eisenstein_series_euler_factor(f, 3);
    puremp_eisenstein_series_free(f);
    assert(puremp_character_modulus(one) == 1 && puremp_character_modulus(beta) == 4);
    puremp_character_free(one);
    puremp_character_free(beta);
    row(puremp_dirichlet_series_coefficients(a), 5, (const char *[]) { "1", "1", "0", "1", "2" });
    exact(puremp_qexpansion_coefficient(q, 5), "2");
    row(puremp_euler_factor_polynomial(factor), 3, (const char *[]) { "1", "0", "-1" });
    puremp_dirichlet_series_free(a);
    puremp_qexpansion_free(q);
    puremp_euler_factor_free(factor);
    assert(puremp_eisenstein_series_weight(NULL) == 0);
    assert(puremp_eisenstein_series_level(NULL) == 0);
    assert(puremp_eisenstein_series_is_quasimodular(NULL) == -1);
    assert(!puremp_eisenstein_series_first_character(NULL));
    assert(!puremp_eisenstein_series_second_character(NULL));
    assert(!puremp_eisenstein_series_constant_term(NULL));
    assert(!puremp_eisenstein_series_coefficient(NULL, 0));
    assert(!puremp_eisenstein_series_coefficients(NULL, 1));
    assert(!puremp_eisenstein_series_q_expansion(NULL, 1));
    assert(!puremp_eisenstein_series_euler_factor(NULL, 2));
    puremp_eisenstein_series_free(NULL);
}

static void cusp_hecke(void) {
    assert(puremp_modular_form_basis_cusp_dimension(NULL) == SIZE_MAX);
    assert(!puremp_modular_form_basis_cusp_hecke_trace(NULL, 2));
    assert(!puremp_modular_form_basis_cusp_hecke_traces(NULL, 2));
    assert(!puremp_modular_form_basis_cusp_hecke_matrix(NULL, 2));
    assert(!puremp_modular_form_basis_cusp_hecke_polynomial(NULL, 2));
    assert(!puremp_modular_form_basis_cusp_euler_factor(NULL, 2));
    PurempModularFormBasis *b = puremp_modular_form_basis_new(24, 2);
    assert(puremp_modular_form_basis_cusp_dimension(b) == 2);
    assert(!puremp_modular_form_basis_cusp_hecke_trace(b, 0));
    assert(!puremp_modular_form_basis_cusp_hecke_traces(b, SIZE_MAX));
    PurempDirichletSeries *traces = puremp_modular_form_basis_cusp_hecke_traces(b, 3);
    assert(!puremp_modular_form_basis_cusp_hecke_matrix(b, SIZE_MAX));
    assert(!puremp_modular_form_basis_cusp_hecke_polynomial(b, 65537));
    assert(!puremp_modular_form_basis_cusp_euler_factor(b, 4));
    PurempInt *trace = puremp_modular_form_basis_cusp_hecke_trace(b, 2);
    PurempMatrix *m = puremp_modular_form_basis_cusp_hecke_matrix(b, 2);
    PurempMatrix *chi = puremp_modular_form_basis_cusp_hecke_polynomial(b, 2);
    PurempEulerFactor *factor = puremp_modular_form_basis_cusp_euler_factor(b, 2);
    puremp_modular_form_basis_free(b);
    integer(trace, 1080);
    assert(puremp_dirichlet_series_through(traces) == 3);
    row(puremp_dirichlet_series_coefficients(traces), 3,
        (const char *[]) { "2", "1080", "339480" });
    puremp_dirichlet_series_free(traces);
    assert(puremp_matrix_rows(m) == 2 && puremp_matrix_cols(m) == 2);
    integer(puremp_matrix_get_integer(m, 0, 0), 696);
    integer(puremp_matrix_get_integer(m, 0, 1), 1);
    integer(puremp_matrix_get_integer(m, 1, 0), 20736000);
    integer(puremp_matrix_get_integer(m, 1, 1), 384);
    puremp_matrix_free(m);
    row(chi, 3, (const char *[]) { "-20468736", "-1080", "1" });
    row(puremp_euler_factor_polynomial(factor), 5,
        (const char *[]) { "1", "-1080", "-3691520", "-9059696640", "70368744177664" });
    puremp_euler_factor_free(factor);

    b = puremp_modular_form_basis_new(14, 0);
    assert(puremp_modular_form_basis_cusp_dimension(b) == 0);
    integer(puremp_modular_form_basis_cusp_hecke_trace(b, 65536), 0);
    traces = puremp_modular_form_basis_cusp_hecke_traces(b, 0);
    assert(puremp_dirichlet_series_through(traces) == 0);
    puremp_dirichlet_series_free(traces);
    m = puremp_modular_form_basis_cusp_hecke_matrix(b, 2);
    assert(m && puremp_matrix_rows(m) == 0 && puremp_matrix_cols(m) == 0);
    puremp_matrix_free(m);
    row(puremp_modular_form_basis_cusp_hecke_polynomial(b, 2), 1, (const char *[]) { "1" });
    factor = puremp_modular_form_basis_cusp_euler_factor(b, 2);
    assert(puremp_euler_factor_degree(factor) == 0);
    puremp_euler_factor_free(factor);
    puremp_modular_form_basis_free(b);

    PurempLevelOneCuspForm *delta = puremp_level_one_cusp_form_discriminant();
    assert(!puremp_level_one_cusp_form_hecke(NULL, 2));
    assert(!puremp_level_one_cusp_form_hecke(delta, 0));
    PurempLevelOneCuspForm *image = puremp_level_one_cusp_form_hecke(delta, 2);
    puremp_level_one_cusp_form_free(delta);
    assert(puremp_level_one_cusp_form_weight(image) == 12);
    PurempQExpansion *q = puremp_level_one_cusp_form_q_expansion(image, 2);
    puremp_level_one_cusp_form_free(image);
    exact(puremp_qexpansion_coefficient(q, 1), "-24");
    exact(puremp_qexpansion_coefficient(q, 2), "576");
    puremp_qexpansion_free(q);
}

static void hecke_eigenforms(void) {
    PurempModularFormBasis *b = puremp_modular_form_basis_new(24, 2);
    assert(b);
    integer(puremp_modular_form_basis_cusp_hecke_product_trace(b, 2, 2), 42103872);
    row(puremp_modular_form_basis_cusp_hecke_power_traces(b, 2, 2), 3,
        (const char *[]) { "2", "1080", "42103872" });
    assert(!puremp_modular_form_basis_cusp_hecke_product_trace(b, 2, 0));
    assert(!puremp_modular_form_basis_cusp_hecke_power_traces(b, 2, SIZE_MAX));
    PurempLevelOneCuspForm *trace = puremp_modular_form_basis_cusp_trace_form(b);
    PurempHeckeEigenforms *family = puremp_modular_form_basis_cusp_eigenforms(b);
    puremp_modular_form_basis_free(b);
    assert(trace && family);
    exact(puremp_level_one_cusp_form_coefficient(trace, 0), "0");
    exact(puremp_level_one_cusp_form_coefficient(trace, 1), "2");
    exact(puremp_level_one_cusp_form_coefficient(trace, 3), "339480");
    assert(!puremp_level_one_cusp_form_coefficient(trace, 65537));
    puremp_level_one_cusp_form_free(trace);
    assert(puremp_hecke_eigenforms_weight(family) == 24);
    assert(puremp_hecke_eigenforms_dimension(family) == 2);
    assert(puremp_hecke_eigenforms_through(family) == 2);
    PurempMatrix *chi = puremp_hecke_eigenforms_polynomial(family);
    PurempMatrix *den = puremp_hecke_eigenforms_denominator(family);
    PurempMatrix *coordinates = puremp_hecke_eigenforms_coordinate_numerators(family);
    PurempMatrix *table = puremp_hecke_eigenforms_coefficient_numerators(family);
    PurempMatrix *n3 = puremp_hecke_eigenforms_coefficient_numerator(family, 3);
    row(puremp_hecke_eigenforms_coefficient_numerator(family, 0), 2,
        (const char *[]) { "0", "0" });
    assert(!puremp_hecke_eigenforms_coefficient_numerator(family, 65537));
    puremp_hecke_eigenforms_free(family);
    row(chi, 3, (const char *[]) { "-20468736", "-1080", "1" });
    row(den, 2, (const char *[]) { "-1080", "2" });
    row(n3, 2, (const char *[]) { "-2176311456", "339480" });
    assert(puremp_matrix_rows(coordinates) == 2 && puremp_matrix_cols(coordinates) == 2);
    integer(puremp_matrix_get_integer(coordinates, 1, 0), 41689152);
    integer(puremp_matrix_get_integer(coordinates, 1, 1), -312);
    puremp_matrix_free(coordinates);
    assert(puremp_matrix_rows(table) == 3 && puremp_matrix_cols(table) == 2);
    integer(puremp_matrix_get_integer(table, 0, 0), 0);
    integer(puremp_matrix_get_integer(table, 1, 1), 2);
    integer(puremp_matrix_get_integer(table, 2, 0), 40937472);
    puremp_matrix_free(table);

    b = puremp_modular_form_basis_new(12, 1);
    trace = puremp_modular_form_basis_cusp_trace_form(b);
    family = puremp_modular_form_basis_cusp_eigenforms(b);
    puremp_modular_form_basis_free(b);
    exact(puremp_level_one_cusp_form_coefficient(trace, 131072), "14424036051134190424902598656");
    row(puremp_hecke_eigenforms_coefficient_numerator(family, 131072), 1,
        (const char *[]) { "14424036051134190424902598656" });
    puremp_level_one_cusp_form_free(trace);
    puremp_hecke_eigenforms_free(family);

    b = puremp_modular_form_basis_new(14, 0);
    assert(!puremp_modular_form_basis_cusp_eigenforms(b));
    puremp_modular_form_basis_free(b);
    assert(!puremp_modular_form_basis_cusp_eigenforms(NULL));
    assert(!puremp_modular_form_basis_cusp_trace_form(NULL));
    assert(!puremp_modular_form_basis_cusp_hecke_product_trace(NULL, 2, 3));
    assert(!puremp_modular_form_basis_cusp_hecke_power_traces(NULL, 2, 3));
    assert(!puremp_level_one_cusp_form_coefficient(NULL, 1));
    assert(puremp_hecke_eigenforms_weight(NULL) == UINT32_MAX);
    assert(puremp_hecke_eigenforms_dimension(NULL) == SIZE_MAX);
    assert(puremp_hecke_eigenforms_through(NULL) == SIZE_MAX);
    assert(!puremp_hecke_eigenforms_polynomial(NULL));
    assert(!puremp_hecke_eigenforms_denominator(NULL));
    assert(!puremp_hecke_eigenforms_coordinate_numerators(NULL));
    assert(!puremp_hecke_eigenforms_coefficient_numerators(NULL));
    assert(!puremp_hecke_eigenforms_coefficient_numerator(NULL, 1));
    puremp_hecke_eigenforms_free(NULL);
}

static void value(PurempFloat *x, double expected) {
    assert(x && puremp_float_to_double(x) == expected);
    puremp_float_free(x);
}

static void hecke_embeddings(void) {
    PurempModularFormBasis *b = puremp_modular_form_basis_new(24, 2);
    PurempHeckeEigenforms *f = puremp_modular_form_basis_cusp_eigenforms(b);
    puremp_modular_form_basis_free(b);
    assert(!puremp_hecke_eigenforms_real_embeddings(f, 0));
    assert(!puremp_hecke_eigenforms_real_embeddings(f, 4097));
    PurempHeckeEmbeddings *p = puremp_hecke_eigenforms_real_embeddings(f, 53);
    puremp_hecke_eigenforms_free(f);
    assert(p && puremp_hecke_embeddings_weight(p) == 24);
    assert(puremp_hecke_embeddings_dimension(p) == 2);
    assert(puremp_hecke_embeddings_through(p) == 2);
    assert(puremp_hecke_embeddings_precision(p) == 53);
    assert(!puremp_hecke_embeddings_eigenvalue(p, 2, 0));
    assert(!puremp_hecke_embeddings_eigenvalue(p, 0, -1));
    assert(!puremp_hecke_embeddings_coefficient(p, 0, 1, 5));
    assert(!puremp_hecke_embeddings_coefficient(p, SIZE_MAX, 0, 0));
    assert(!puremp_hecke_embeddings_coefficient_interval(p, 2, 1));
    assert(!puremp_hecke_embeddings_conjugates(p, 3, 5));
    assert(!puremp_hecke_embeddings_conjugates(p, 65537, 0));
    PurempFloat *root = puremp_hecke_embeddings_eigenvalue(p, 0, 0);
    PurempFMatrix *values = puremp_hecke_embeddings_conjugates(p, 3, 0);
    PurempInterval *range = puremp_hecke_embeddings_coefficient_interval(p, 1, 3);
    PurempFloat *down = puremp_hecke_embeddings_coefficient(p, 1, 3, 3);
    PurempFloat *up = puremp_hecke_embeddings_coefficient(p, 1, 3, 2);
    puremp_hecke_embeddings_free(p);
    value(root, -4016.351171716245);
    assert(puremp_fmatrix_rows(values) == 1 && puremp_fmatrix_cols(values) == 2);
    value(puremp_fmatrix_get(values, 0, 0), 388444.85624237976);
    value(puremp_fmatrix_get(values, 0, 1), -48964.85624237977);
    puremp_fmatrix_free(values);
    PurempFloat *lo = puremp_interval_lower(range), *hi = puremp_interval_upper(range);
    puremp_interval_free(range);
    assert(down && up && lo && hi && puremp_float_cmp(lo, hi) < 0);
    assert(puremp_float_cmp(lo, down) == 0 && puremp_float_cmp(hi, up) == 0);
    puremp_float_free(lo);
    puremp_float_free(hi);
    puremp_float_free(down);
    puremp_float_free(up);

    b = puremp_modular_form_basis_new(12, 1);
    f = puremp_modular_form_basis_cusp_eigenforms(b);
    p = puremp_hecke_eigenforms_real_embeddings(f, 5);
    puremp_modular_form_basis_free(b);
    puremp_hecke_eigenforms_free(f);
    value(puremp_hecke_embeddings_coefficient(p, 0, 3, 0), 256);
    value(puremp_hecke_embeddings_coefficient(p, 0, 3, 3), 248);
    puremp_hecke_embeddings_free(p);
    assert(!puremp_hecke_eigenforms_real_embeddings(NULL, 53));
    assert(puremp_hecke_embeddings_weight(NULL) == UINT32_MAX);
    assert(puremp_hecke_embeddings_dimension(NULL) == SIZE_MAX);
    assert(puremp_hecke_embeddings_through(NULL) == SIZE_MAX);
    assert(puremp_hecke_embeddings_precision(NULL) == 0);
    assert(!puremp_hecke_embeddings_eigenvalue(NULL, 0, 0));
    assert(!puremp_hecke_embeddings_coefficient(NULL, 0, 0, 0));
    assert(!puremp_hecke_embeddings_coefficient_interval(NULL, 0, 0));
    assert(!puremp_hecke_embeddings_conjugates(NULL, 1, 0));
    puremp_hecke_embeddings_free(NULL);
}

static void log_derivative(void) {
    PurempDirichletSeries *sigma = puremp_dirichlet_series_divisor_sigma(1, 8);
    PurempMatrix *b = puremp_dirichlet_series_log_derivative_coefficients(sigma);
    puremp_dirichlet_series_free(sigma);
    PurempDirichletSeries *copy = puremp_dirichlet_series_from_log_derivative_coefficients(b);
    row(b, 8, (const char *[]) { "0", "3", "4", "5", "6", "0", "8", "9" });
    row(puremp_dirichlet_series_coefficients(copy), 8,
        (const char *[]) { "1", "3", "4", "7", "6", "12", "8", "15" });
    puremp_dirichlet_series_free(copy);
    PurempMatrix *bad[] = {
        matrix(1, 0, NULL),
        matrix(2, 1, (const char *[]) { "0", "1" }),
        matrix(1, 2, (const char *[]) { "0", "1/2" }),
        matrix(1, 4, (const char *[]) { "0", "1", "0", "0" }),
        matrix(1, 6, (const char *[]) { "0", "1", "1", "1", "1", "1" }),
        NULL,
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        assert(!puremp_dirichlet_series_from_log_derivative_coefficients(bad[i]));
        puremp_matrix_free(bad[i]);
    }
    assert(!puremp_dirichlet_series_log_derivative_coefficients(NULL));
}

static void finite_sums(void) {
    PurempDirichletSeries *z = puremp_dirichlet_series_zeta(3);
    exact(puremp_dirichlet_series_partial_sum_at_integer(z, -2), "14");
    exact(puremp_dirichlet_series_partial_sum_at_integer(z, 0), "3");
    exact(puremp_dirichlet_series_partial_sum_at_integer(z, 1), "11/6");
    assert(!puremp_dirichlet_series_partial_sum_at_integer(z, INT32_MIN));
    assert(!puremp_dirichlet_series_partial_sum_at_integer(NULL, 1));

    PurempFloat *x = puremp_float_from_double(1.25, 96);
    PurempFloat *y = puremp_float_from_double(0.75, 96);
    PurempComplex *w = puremp_complex_new(x, y);
    assert(!puremp_dirichlet_series_partial_sum(z, NULL, 53, 0));
    assert(!puremp_dirichlet_series_partial_sum(z, x, 53, 5));
    assert(!puremp_dirichlet_series_complex_partial_sum(z, w, 0, 0));
    assert(!puremp_dirichlet_series_complex_partial_sum(NULL, w, 53, 0));
    PurempFloat *real = puremp_dirichlet_series_partial_sum(z, x, 53, 0);
    PurempComplex *c = puremp_dirichlet_series_complex_partial_sum(z, w, 53, 0);
    puremp_dirichlet_series_free(z);
    puremp_complex_free(w);
    puremp_float_free(y);
    puremp_float_free(x);
    /* 1 + 2^(-s) + 3^(-s), evaluated independently at 60 decimal digits. */
    value(real, 1.67372676951072145395929);
    value(puremp_complex_real(c), 1.53695965436616736451287);
    value(puremp_complex_imag(c), -0.39472765177748623951780);
    puremp_complex_free(c);
}

static void cusp_forms(void) {
    PurempLevelOneCuspForm *delta = puremp_level_one_cusp_form_discriminant();
    assert(puremp_level_one_cusp_form_weight(delta) == 12);
    assert(puremp_level_one_cusp_form_root_number(delta) == 1);
    PurempQExpansion *q = puremp_level_one_cusp_form_q_expansion(delta, 5);
    exact(puremp_qexpansion_coefficient(q, 5), "4830");
    puremp_qexpansion_free(q);
    assert(!puremp_level_one_cusp_form_q_expansion(delta, 8193));
    assert(!puremp_level_one_cusp_form_l(delta, 0, 53, 0));
    assert(!puremp_level_one_cusp_form_l(delta, 12, 53, 0));
    assert(!puremp_level_one_cusp_form_completed_l(delta, 6, 0, 0));
    assert(!puremp_level_one_cusp_form_critical_values(delta, 4097, 0));
    assert(!puremp_level_one_cusp_form_completed_critical_values(delta, 53, 5));
    /* Independent Mellin integration references from tests/cusp_l.rs. */
    value(puremp_level_one_cusp_form_l(delta, 6, 53, 0), 0.79212283864603056935594);
    value(puremp_level_one_cusp_form_completed_l(delta, 1, 53, 0), 0.00595896498957823785384);
    PurempFMatrix *ordinary = puremp_level_one_cusp_form_critical_values(delta, 53, 0);
    PurempFMatrix *completed = puremp_level_one_cusp_form_completed_critical_values(delta, 53, 0);
    puremp_level_one_cusp_form_free(delta);
    assert(puremp_fmatrix_rows(ordinary) == 1 && puremp_fmatrix_cols(ordinary) == 11);
    assert(puremp_fmatrix_rows(completed) == 1 && puremp_fmatrix_cols(completed) == 11);
    assert(puremp_fmatrix_precision(ordinary) == 53);
    value(puremp_fmatrix_get(ordinary, 0, 5), 0.79212283864603056935594);
    value(puremp_fmatrix_get(completed, 0, 10), 0.00595896498957823785384);
    puremp_fmatrix_free(ordinary);
    puremp_fmatrix_free(completed);

    PurempModularFormBasis *b = puremp_modular_form_basis_new(18, 3);
    q = puremp_modular_form_basis_form(b, 0);
    assert(!puremp_modular_form_basis_cusp_form(b, q));
    puremp_qexpansion_free(q);
    q = puremp_modular_form_basis_form(b, 1);
    PurempLevelOneCuspForm *form = puremp_modular_form_basis_cusp_form(b, q);
    puremp_qexpansion_free(q);
    puremp_modular_form_basis_free(b);
    assert(puremp_level_one_cusp_form_root_number(form) == -1);
    value(puremp_level_one_cusp_form_l(form, 9, 53, 2), 0);
    puremp_level_one_cusp_form_free(form);
    assert(puremp_level_one_cusp_form_root_number(NULL) == 0);
    assert(puremp_level_one_cusp_form_weight(NULL) == UINT32_MAX);
    puremp_level_one_cusp_form_free(NULL);
}

static void check_kernel(PurempMatrix *a, PurempMatrix *kernel, size_t rows, size_t cols) {
    assert(puremp_matrix_cols(a) == cols);
    assert(puremp_matrix_rows(kernel) == rows && puremp_matrix_cols(kernel) == cols);
    PurempMatrix *v = puremp_matrix_transpose(kernel);
    PurempMatrix *product = puremp_matrix_mul(a, v);
    assert(puremp_matrix_rank(product) == 0);
    assert(puremp_matrix_rank(kernel) == rows);
    puremp_matrix_free(product);
    puremp_matrix_free(v);
    puremp_matrix_free(kernel);
    puremp_matrix_free(a);
}

static void periods(void) {
    PurempManinRelations *relations = puremp_manin_relations_new(12);
    assert(puremp_manin_relations_weight(relations) == 12);
    check_kernel(puremp_manin_relations_odd(relations),
                 puremp_manin_relations_odd_kernel(relations), 2, 6);
    check_kernel(puremp_manin_relations_even(relations),
                 puremp_manin_relations_even_kernel(relations), 1, 5);
    puremp_manin_relations_free(relations);
    relations = puremp_manin_relations_new(4);
    check_kernel(puremp_manin_relations_even(relations),
                 puremp_manin_relations_even_kernel(relations), 0, 1);
    puremp_manin_relations_free(relations);
    assert(!puremp_manin_relations_new(11));
    assert(!puremp_manin_relations_new(130));
    assert(puremp_manin_relations_weight(NULL) == UINT32_MAX);

    PurempLevelOneCuspForm *delta = puremp_level_one_cusp_form_discriminant();
    PurempCriticalPeriods *p = puremp_level_one_cusp_form_critical_periods(delta);
    puremp_level_one_cusp_form_free(delta);
    assert(puremp_critical_periods_weight(p) == 12);
    integer(puremp_critical_periods_t2_eigenvalue(p), -24);
    exact(puremp_critical_periods_ratio(p, 5), "691/2520");
    exact(puremp_critical_periods_quotient(p, 3, 5), "14/9");
    exact(puremp_critical_periods_scaled_l_quotient(p, 6, 4), "1/25");
    assert(!puremp_critical_periods_ratio(p, 0));
    assert(!puremp_critical_periods_ratio(p, 12));
    assert(!puremp_critical_periods_quotient(p, 3, 4));
    assert(!puremp_critical_periods_scaled_l_quotient(p, 4, 3));
    PurempMatrix *ratios = puremp_critical_periods_ratios(p);
    PurempMatrix *even = puremp_critical_periods_even_polynomial(p);
    PurempMatrix *odd = puremp_critical_periods_odd_polynomial(p);
    puremp_critical_periods_free(p);
    row(ratios, 11, (const char *[]) { "1", "1", "691/1620", "25/48", "691/2520",
        "5/12", "691/2520", "25/48", "691/1620", "1", "1" });
    row(even, 11, (const char *[]) { "-1", "0", "691/36", "0", "-691/12", "0",
        "691/12", "0", "-691/36", "0", "1" });
    row(odd, 10, (const char *[]) { "0", "10", "0", "-125/2", "0", "105", "0", "-125/2", "0", "10" });
    assert(puremp_critical_periods_weight(NULL) == UINT32_MAX);
    assert(!puremp_level_one_cusp_form_critical_periods(NULL));
    puremp_critical_periods_free(NULL);
    puremp_manin_relations_free(NULL);
}

static void hecke_periods(void) {
    assert(!puremp_hecke_period_relations_new(11));
    assert(!puremp_hecke_period_relations_new(130));
    assert(puremp_hecke_period_relations_weight(NULL) == UINT32_MAX);
    assert(puremp_hecke_period_relations_dimension(NULL) == SIZE_MAX);
    puremp_hecke_period_relations_free(NULL);
    PurempHeckePeriodRelations *h = puremp_hecke_period_relations_new(4);
    assert(puremp_hecke_period_relations_dimension(h) == 0);
    PurempMatrix *m = puremp_hecke_period_relations_matrix(h);
    assert(puremp_matrix_rows(m) == 3 && puremp_matrix_cols(m) == 0);
    puremp_matrix_free(m);
    row(puremp_hecke_period_relations_coefficients(h, 1), 0, NULL);
    puremp_hecke_period_relations_free(h);

    h = puremp_hecke_period_relations_new(24);
    assert(puremp_hecke_period_relations_weight(h) == 24);
    assert(puremp_hecke_period_relations_dimension(h) == 2);
    assert(!puremp_hecke_period_relations_coefficients(h, 0));
    assert(!puremp_hecke_period_relations_coefficients(h, 24));
    m = puremp_hecke_period_relations_matrix(h);
    PurempMatrix *t2 = puremp_hecke_period_relations_t2_matrix(h);
    PurempMatrix *c = puremp_hecke_period_relations_coefficients(h, 12);
    PurempLevelOneCuspForm *delta = puremp_level_one_cusp_form_discriminant();
    assert(!puremp_hecke_period_relations_reference_form(h, delta, 1));
    puremp_level_one_cusp_form_free(delta);
    /* Delta squared is the last triangular basis vector. */
    PurempModularFormBasis *b = puremp_modular_form_basis_new(24, 2);
    PurempQExpansion *q = puremp_modular_form_basis_form(b, 2);
    PurempLevelOneCuspForm *f = puremp_modular_form_basis_cusp_form(b, q);
    puremp_modular_form_basis_free(b);
    puremp_qexpansion_free(q);
    assert(!puremp_level_one_cusp_form_critical_periods(f));
    assert(!puremp_hecke_period_relations_reference_form(h, f, UINT32_MAX));
    PurempLevelOneCuspForm *g = puremp_hecke_period_relations_reference_form(h, f, 12);
    puremp_level_one_cusp_form_free(f);
    puremp_hecke_period_relations_free(h);
    assert(puremp_matrix_rows(t2) == 2 && puremp_matrix_cols(t2) == 2);
    exact(puremp_matrix_get(t2, 0, 1), "1");
    puremp_matrix_free(t2);
    assert(puremp_matrix_rows(m) == 23 && puremp_matrix_cols(m) == 2);
    exact(puremp_matrix_get(m, 11, 1), "847/60279552000");
    puremp_matrix_free(m);
    row(c, 2, (const char *[]) { "371437/2511648000", "847/60279552000" });
    /* Direct Mellin integral in tests/critical_periods.rs. */
    value(puremp_level_one_cusp_form_completed_l(g, 2, 53, 0), 0.00000198287685263726463812475);
    puremp_level_one_cusp_form_free(g);
}

static void root_queries(void) {
    /* (2x - 1)^2 (x + 2) / 2 */
    PurempMatrix *p = matrix(1, 4, (const char *[]) {"1", "-7/2", "2", "2"});
    PurempSturmSequence *s = puremp_sturm_sequence_new(p);
    puremp_matrix_free(p);
    PurempRat *lo = puremp_rat_from_str("-2"), *hi = puremp_rat_from_str("1/2");
    assert(puremp_sturm_sequence_real_root_count(s) == 2);
    assert(puremp_sturm_sequence_distinct_degree(s) == 2);
    assert(puremp_sturm_sequence_count_real_roots_in(s, lo, hi) == 1);
    assert(puremp_sturm_sequence_has_all_roots_in(s, lo, hi) == 1);
    assert(puremp_sturm_sequence_has_all_roots_in(s, hi, lo) == 0);
    assert(puremp_sturm_sequence_count_real_roots_in(NULL, lo, hi) == SIZE_MAX);
    assert(puremp_sturm_sequence_has_all_roots_in(s, NULL, hi) == -1);
    assert(puremp_sturm_sequence_count_real_roots_at_most(s, lo) == 1);
    assert(puremp_sturm_sequence_count_real_roots_greater_than(s, lo) == 1);
    assert(puremp_sturm_sequence_count_real_roots_at_most(s, hi) == 2);
    assert(puremp_sturm_sequence_count_real_roots_greater_than(s, hi) == 0);
    assert(puremp_sturm_sequence_count_real_roots_at_most(NULL, lo) == SIZE_MAX);
    assert(puremp_sturm_sequence_count_real_roots_at_most(s, NULL) == SIZE_MAX);
    assert(puremp_sturm_sequence_count_real_roots_greater_than(NULL, hi) == SIZE_MAX);
    assert(puremp_sturm_sequence_count_real_roots_greater_than(s, NULL) == SIZE_MAX);

    PurempRat *left = puremp_rat_from_str("-3");
    PurempMatrix *q = matrix(1, 2, (const char *[]) {"1/2", "-1"});
    assert(puremp_sturm_sequence_tarski_query(s, q, lo, hi) == 0);
    assert(puremp_sturm_sequence_tarski_query(s, q, left, hi) == 1);
    assert(puremp_sturm_sequence_tarski_query(s, q, hi, left) == 0);
    assert(puremp_sturm_sequence_tarski_query(NULL, q, lo, hi) == INT32_MIN);
    assert(puremp_sturm_sequence_tarski_query(s, NULL, lo, hi) == INT32_MIN);
    assert(puremp_sturm_sequence_tarski_query(s, q, NULL, hi) == INT32_MIN);
    assert(puremp_sturm_sequence_tarski_query(s, q, lo, NULL) == INT32_MIN);
    puremp_matrix_free(q);
    q = matrix(1, 2, (const char *[]) {"-2", "-1"});
    assert(puremp_sturm_sequence_tarski_query(s, q, lo, hi) == -1);
    puremp_matrix_free(q);
    q = matrix(1, 1, (const char *[]) {"-1"});
    assert(puremp_sturm_sequence_tarski_query(s, q, left, hi) == -2);
    puremp_matrix_free(q);
    q = matrix(1, 0, NULL);
    assert(puremp_sturm_sequence_tarski_query(s, q, lo, hi) == 0);
    puremp_matrix_free(q);
    q = matrix(2, 1, (const char *[]) {"1", "2"});
    assert(puremp_sturm_sequence_tarski_query(s, q, lo, hi) == INT32_MIN);
    puremp_matrix_free(q);
    PurempRat *huge = puremp_rat_pow(lo, 16384);
    q = puremp_matrix_new(1, 1, (const PurempRat *[]) {huge}, 1);
    puremp_rat_free(huge);
    assert(q && puremp_sturm_sequence_tarski_query(s, q, lo, hi) == INT32_MIN);
    puremp_matrix_free(q);
    puremp_rat_free(left);
    assert(!puremp_sturm_sequence_real_root(s, 2, 64, 0));
    assert(!puremp_sturm_sequence_isolate_real_root(s, SIZE_MAX));
    assert(!puremp_sturm_sequence_real_root(s, 1, 64, -1));
    assert(!puremp_sturm_sequence_real_roots(s, 4097, 0));
    assert(!puremp_sturm_sequence_real_roots(s, 0, 0));
    puremp_rat_free(lo);
    puremp_rat_free(hi);

    PurempMatrix *sf = puremp_sturm_sequence_squarefree_part(s);
    PurempMatrix *bounds = puremp_sturm_sequence_isolate_real_roots(s);
    assert(!puremp_sturm_sequence_new(bounds));
    assert(puremp_matrix_rows(bounds) == 2 && puremp_matrix_cols(bounds) == 2);
    for (size_t i = 0; i < 2; ++i) {
        PurempMatrix *one = puremp_sturm_sequence_isolate_real_root(s, i);
        lo = puremp_matrix_get(one, 0, 0);
        hi = puremp_matrix_get(one, 0, 1);
        assert(puremp_sturm_sequence_count_real_roots_in(s, lo, hi) == 1);
        puremp_rat_free(lo);
        puremp_rat_free(hi);
        puremp_matrix_free(one);
    }
    PurempFMatrix *roots = puremp_sturm_sequence_real_roots(s, 64, 0);
    PurempFloat *x = puremp_sturm_sequence_real_root(s, 1, 64, 4);
    puremp_sturm_sequence_free(s);
    row(sf, 3, (const char *[]) {"-1", "3/2", "1"});
    value(x, 0.5);
    value(puremp_fmatrix_get(roots, 0, 0), -2.0);
    value(puremp_fmatrix_get(roots, 0, 1), 0.5);
    puremp_matrix_free(bounds);
    puremp_fmatrix_free(roots);
    puremp_sturm_sequence_free(NULL);
}

static void local_ratios(void) {
    PurempMatrix *n = matrix(1, 3, (const char *[]){"1", "0", "-1"});
    PurempMatrix *d = matrix(1, 2, (const char *[]){"1", "-1"});
    PurempEulerRatio *r = puremp_euler_ratio_new(n, d);
    PurempEulerFactor *a = puremp_euler_factor_new(d), *b = puremp_euler_factor_new(n);
    PurempEulerRatio *u = puremp_euler_factor_quotient(a, b);
    PurempEulerRatio *s = puremp_euler_ratio_reduced(u);
    puremp_matrix_free(n);
    puremp_matrix_free(d);
    puremp_euler_factor_free(a);
    puremp_euler_factor_free(b);
    puremp_euler_ratio_free(u);
    assert(!puremp_euler_ratio_to_euler_factor(s));
    assert(!puremp_euler_ratio_new(NULL, NULL));
    row(puremp_euler_ratio_numerator(s), 2, (const char *[]){"1", "1"});
    row(puremp_euler_ratio_denominator(s), 1, (const char *[]){"1"});
    row(puremp_euler_ratio_coefficients(r, 3), 4, (const char *[]){"1", "1", "0", "0"});
    row(puremp_euler_ratio_power_sums(s, 3), 4, (const char *[]){"-1", "1", "-1", "1"});
    integer(puremp_euler_ratio_coefficient(r, UINT64_MAX), 0);
    integer(puremp_euler_ratio_power_sum(s, UINT64_MAX), 1);
    PurempEulerRatio *inv = puremp_euler_ratio_reciprocal(s);
    a = puremp_euler_ratio_to_euler_factor(inv);
    integer(puremp_euler_factor_coefficient(a, 3), -1);
    puremp_euler_factor_free(a);
    /* s = 1+X. Its signed parameter list consists of −1 with
       multiplicity −1. Tensoring two copies gives 1/(1−X). */
    PurempEulerRatio *sq = puremp_euler_ratio_div(s, inv);
    PurempEulerRatio *tensor = puremp_euler_ratio_tensor(s, s);
    PurempEulerRatio *change = puremp_euler_ratio_base_change(s, 2);
    PurempEulerRatio *dilated = puremp_euler_ratio_substitute_power(s, 3);
    PurempInt *scale = puremp_int_from_i64(-3);
    PurempEulerRatio *scaled = puremp_euler_ratio_scale_parameters(s, scale);
    puremp_int_free(scale);
    row(puremp_euler_ratio_coefficients(sq, 3), 4, (const char *[]){"1", "2", "1", "0"});
    row(puremp_euler_ratio_coefficients(tensor, 3), 4, (const char *[]){"1", "1", "1", "1"});
    row(puremp_euler_ratio_coefficients(change, 2), 3, (const char *[]){"1", "-1", "0"});
    row(puremp_euler_ratio_coefficients(dilated, 4), 5, (const char *[]){"1", "0", "0", "1", "0"});
    row(puremp_euler_ratio_coefficients(scaled, 2), 3, (const char *[]){"1", "-3", "0"});
    assert(!puremp_euler_ratio_div(s, NULL));
    assert(!puremp_euler_ratio_tensor(NULL, s));
    assert(!puremp_euler_ratio_base_change(s, 0));
    assert(!puremp_euler_ratio_substitute_power(s, 0));
    assert(!puremp_euler_ratio_scale_parameters(s, NULL));
    puremp_euler_ratio_free(sq);
    puremp_euler_ratio_free(tensor);
    puremp_euler_ratio_free(change);
    puremp_euler_ratio_free(dilated);
    puremp_euler_ratio_free(scaled);
    PurempEulerRatio *unit = puremp_euler_ratio_mul(s, inv);
    puremp_euler_ratio_free(inv);
    integer(puremp_euler_ratio_coefficient(unit, 91), 0);
    puremp_euler_ratio_free(unit);

    PurempMatrix *c = puremp_euler_ratio_coefficients(r, 5);
    PurempMatrix *t = puremp_euler_ratio_power_sums(r, 5);
    PurempEulerRatio *fc = puremp_euler_ratio_from_coefficients(c, 1, 0);
    PurempEulerRatio *ft = puremp_euler_ratio_from_power_sums(t, 1, 0);
    assert(!puremp_euler_ratio_from_coefficients(c, SIZE_MAX, 0));
    assert(!puremp_euler_ratio_from_power_sums(t, 0, 1));
    puremp_matrix_free(c);
    puremp_matrix_free(t);
    integer(puremp_euler_ratio_coefficient(fc, 1), 1);
    integer(puremp_euler_ratio_coefficient(ft, 1), 1);
    puremp_euler_ratio_free(fc);
    puremp_euler_ratio_free(ft);

    size_t primes[] = { 2, 3, 5, 7 };
    const PurempEulerRatio *v[] = { s, r, r, s };
    PurempEulerProductPlan *plan = puremp_euler_product_plan_new(10);
    PurempDirichletSeries *x = puremp_euler_product_plan_expand_ratios(plan, primes, v, 4);
    PurempDirichletSeries *y = puremp_dirichlet_series_from_ratios(primes, v, 4, 10);
    assert(!puremp_euler_product_plan_expand_ratios(plan, primes, v, 3));
    assert(!puremp_dirichlet_series_from_ratios(primes, v, 4, 5));
    assert(!puremp_dirichlet_series_from_ratios(NULL, v, 4, 10));
    assert(!puremp_dirichlet_series_from_ratios(primes, v, SIZE_MAX, 10));
    v[2] = NULL;
    assert(!puremp_euler_product_plan_expand_ratios(plan, primes, v, 4));
    v[2] = s;
    primes[1] = 2;
    assert(!puremp_euler_product_plan_expand_ratios(plan, primes, v, 4));
    puremp_euler_product_plan_free(plan);
    puremp_euler_ratio_free(r);
    puremp_euler_ratio_free(s);
    puremp_euler_ratio_free(NULL);
    integer(puremp_dirichlet_series_summatory(x, 10), 7);
    integer(puremp_dirichlet_series_summatory(y, 10), 7);
    puremp_dirichlet_series_free(x);
    puremp_dirichlet_series_free(y);
    x = puremp_dirichlet_series_from_ratios(NULL, NULL, 0, 1);
    integer(puremp_dirichlet_series_coefficient(x, 1), 1);
    puremp_dirichlet_series_free(x);
}

int main(void) {
    local_ratios();
    root_queries();
    integer_matrices();
    series();
    summatory();
    convolution_roots();
    power_free();
    character_families();
    log_derivative();
    finite_sums();
    expansions();
    euler_factors();
    local_duals();
    euler_parameters();
    euler_products();
    factor_arrays();
    rankin_cohen();
    eisenstein_series();
    basis();
    cusp_hecke();
    hecke_eigenforms();
    hecke_embeddings();
    cusp_forms();
    periods();
    hecke_periods();
    return 0;
}
