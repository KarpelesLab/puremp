/*
 * ffi_smoke.c — smoke test for the puremp C ABI.
 *
 * Built and run by the `c_abi` CI job against the static library:
 *
 *     cargo rustc --lib --release --features ffi --crate-type staticlib
 *     cc tests/ffi_smoke.c -I include target/release/libpuremp.a -lpthread -ldl -lm -o ffi_smoke
 *     ./ffi_smoke
 *
 * Exits non-zero on the first failed check.
 */
#include "puremp.h"

#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check_str(const char *what, char *got, const char *want) {
    if (got == NULL) {
        fprintf(stderr, "FAIL %s: got NULL, want \"%s\"\n", what, want);
        failures++;
        return;
    }
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL %s: got \"%s\", want \"%s\"\n", what, got, want);
        failures++;
    } else {
        printf("ok   %s = %s\n", what, got);
    }
    puremp_string_free(got);
}

static void check_component(const char *what, PurempFloat *value, double expected) {
    if (!value || puremp_float_to_double(value) != expected) {
        fprintf(stderr, "FAIL %s (expected %.17g)\n", what, expected);
        failures++;
    }
    puremp_float_free(value);
}

static void check_aggregates(void) {
    PurempFloat *zero = puremp_float_from_double(0, 80);
    PurempFloat *three = puremp_float_from_double(3, 80);
    PurempFloat *four = puremp_float_from_double(4, 80);
    PurempFloat *negative = puremp_float_from_double(-1, 80);
    PurempFloat *inf = puremp_float_from_double(INFINITY, 80);
    check_component("fma", puremp_float_fma(three, four, negative, 80, 0), 11);
    check_component("hypot", puremp_float_hypot(three, four, 80, 0), 5);
    check_component("log2", puremp_float_log2(four, 80, 0), 2);
    check_component("power", puremp_float_pow(three, four, 80, 0), 81);
    check_component("gamma", puremp_float_gamma(four, 80, 0), 6);
    check_component("zeta", puremp_float_zeta(zero, 80, 0), -0.5);
    check_component("ln2", puremp_float_ln2(80, 0), log(2.0));
    check_component("erfc", puremp_float_erfc(zero, 80, 0), 1);
    check_component("inverse erf", puremp_float_erf_inv(zero, 80), 0);
    check_component("gamma Q", puremp_float_gamma_q(three, zero, 80), 1);
    check_component("beta", puremp_float_regularized_beta(three, four, zero, 80), 0);
    if (puremp_float_log1p(negative, 80, 0) || puremp_float_erf(NULL, 80, 0) ||
        puremp_float_cospi(inf, 80, 0) || puremp_float_exp2(three, 80, 5) ||
        puremp_float_asin(four, 80, 0) || puremp_float_erf_inv(three, 80))
        failures++;
    PurempComplex *z = puremp_complex_new(three, four);
    PurempComplex *origin = puremp_complex_new(zero, zero);
    PurempComplex *root = puremp_complex_sqrt(z);
    PurempComplex *quot = puremp_complex_div(z, z);
    if (!z || !root || !quot || puremp_complex_div(z, origin) ||
        puremp_complex_new(three, inf) || puremp_complex_mul(NULL, z))
        failures++;
    check_component("abs(3+4i)", puremp_complex_abs(z), 5);
    PurempFloat *real = puremp_complex_real(root);
    check_component("sqrt(3+4i) imaginary", puremp_complex_imag(root), 1);
    puremp_complex_free(root);
    check_component("sqrt(3+4i) real", real, 2);
    check_component("z/z", puremp_complex_real(quot), 1);
    puremp_complex_free(origin);
    puremp_complex_free(z);
    puremp_complex_free(quot);
    puremp_complex_free(NULL);

    PurempInterval *box = puremp_interval_new(negative, four, 80);
    PurempInterval *pos = puremp_interval_new(three, inf, 80);
    PurempInterval *neg = puremp_interval_new(negative, negative, 80);
    PurempInterval *out = puremp_interval_new(three, three, 1);
    PurempInterval *sqrt_box = puremp_interval_sqrt(box);
    if (!box || !pos || !out || puremp_interval_precision(out) != 1 ||
        puremp_interval_contains(out, three) != 1 ||
        puremp_interval_contains(pos, zero) != 0 ||
        puremp_interval_contains(NULL, zero) != -1 ||
        puremp_interval_new(four, three, 80) || puremp_interval_new(three, four, 0) ||
        puremp_interval_div(pos, box) || puremp_interval_tan(box) ||
        puremp_interval_sqrt(neg) || puremp_interval_ln(box))
        failures++;
    const PurempFloat *values[] = {four, zero, zero, four};
    PurempFMatrix *mat = puremp_fmatrix_new(2, 2, values, 4);
    PurempFMatrix *rhs = puremp_fmatrix_new(2, 1, values, 2);
    const PurempFloat *nilpotent[] = {zero, four, zero, zero};
    PurempFMatrix *generator = puremp_fmatrix_new(2, 2, nilpotent, 4);
    PurempFMatrix *exponential = puremp_fmatrix_exp(generator, 128);
    PurempFMatrix *logarithm = puremp_fmatrix_log(exponential, 96, 16);
    if (!exponential || !logarithm || puremp_fmatrix_precision(exponential) != 128 ||
        puremp_fmatrix_precision(logarithm) != 96 || puremp_fmatrix_exp(rhs, 96) ||
        puremp_fmatrix_log(exponential, 96, 0) || puremp_fmatrix_log(generator, 96, 16) ||
        puremp_fmatrix_exp(NULL, 96) || puremp_fmatrix_log(NULL, 96, 16))
        failures++;
    puremp_fmatrix_free(generator);
    check_component("matrix exponential", puremp_fmatrix_get(exponential, 0, 0), 1);
    puremp_fmatrix_free(exponential);
    check_component("matrix logarithm", puremp_fmatrix_get(logarithm, 0, 1), 4);
    puremp_fmatrix_free(logarithm);
    PurempFMatrix *sol = puremp_fmatrix_solve(mat, rhs, 96);
    PurempFMatrix *fit = puremp_fmatrix_least_squares(mat, rhs, 96, 64);
    PurempFMatrix *l = puremp_fmatrix_cholesky(mat, 96);
    PurempFMatrix *pinv = puremp_fmatrix_pseudoinverse(mat, 96, 64);
    if (!mat || !sol || !fit || !l || !pinv || puremp_fmatrix_precision(sol) != 96 ||
        puremp_fmatrix_new(2, 2, values, 2) || puremp_fmatrix_new(1, 1, NULL, 1) ||
        puremp_fmatrix_rows(NULL) != SIZE_MAX || puremp_fmatrix_solve(mat, mat, 96) ||
        puremp_fmatrix_get(mat, 0, 2) || puremp_fmatrix_cholesky(rhs, 96) ||
        puremp_fmatrix_cols(sol) != 1 || puremp_fmatrix_rows(fit) != 2)
        failures++;
    check_component("condition", puremp_fmatrix_condition_number(mat, 96, 64), 1);
    check_component("mean", puremp_fmatrix_mean(mat, 96), 2);
    check_component("variance", puremp_fmatrix_variance(mat, 96), 4);
    check_component("quantile", puremp_fmatrix_quantile(mat, zero, 96), 0);
    puremp_fmatrix_free(mat);
    puremp_fmatrix_free(rhs);
    check_component("LU solve", puremp_fmatrix_get(sol, 0, 0), 1);
    check_component("least squares", puremp_fmatrix_get(fit, 1, 0), 0);
    check_component("Cholesky", puremp_fmatrix_get(l, 1, 1), 2);
    check_component("pseudoinverse", puremp_fmatrix_get(pinv, 0, 0), 0.25);
    puremp_fmatrix_free(sol);
    puremp_fmatrix_free(fit);
    puremp_fmatrix_free(l);
    puremp_fmatrix_free(pinv);
    puremp_fmatrix_free(NULL);
    puremp_float_free(zero);
    puremp_float_free(negative);
    puremp_float_free(three);
    puremp_float_free(four);
    puremp_float_free(inf);
    check_component("rounded down", puremp_interval_lower(out), 2);
    check_component("rounded up", puremp_interval_upper(out), 4);
    check_component("infinite endpoint", puremp_interval_upper(pos), INFINITY);
    check_component("sqrt range lower", puremp_interval_lower(sqrt_box), 0);
    check_component("sqrt range upper", puremp_interval_upper(sqrt_box), 2);
    puremp_interval_free(box);
    puremp_interval_free(pos);
    puremp_interval_free(neg);
    puremp_interval_free(out);
    puremp_interval_free(sqrt_box);
    puremp_interval_free(NULL);

    PurempRat *one = puremp_rat_from_str("1");
    PurempRat *half = puremp_rat_from_str("1/2");
    const PurempRat *entries[] = {one, half, half, one};
    PurempMatrix *m = puremp_matrix_new(2, 2, entries, 4);
    if (!m || puremp_matrix_new(1, 1, entries, 4) ||
        puremp_matrix_new(SIZE_MAX, 2, NULL, 0) || puremp_matrix_new(1, 1, NULL, 1))
        failures++;
    entries[0] = NULL;
    if (puremp_matrix_new(2, 2, entries, 4)) failures++;
    puremp_rat_free(one);
    puremp_rat_free(half);
    PurempMatrix *inv = puremp_matrix_inverse(m);
    PurempMatrix *id = puremp_matrix_mul(inv, m);
    PurempMatrix *a = puremp_matrix_new(2, 0, NULL, 0);
    PurempMatrix *b = puremp_matrix_new(0, 3, NULL, 0);
    PurempMatrix *product = puremp_matrix_mul(a, b);
    if (!id || !product || puremp_matrix_rows(product) != 2 ||
        puremp_matrix_cols(product) != 3 || puremp_matrix_rank(m) != 2 ||
        puremp_matrix_rank(NULL) != SIZE_MAX || puremp_matrix_rank(product) != 0 ||
        puremp_matrix_get(id, 0, 2) || puremp_matrix_mul(a, m) ||
        puremp_matrix_add(a, b) || puremp_matrix_determinant(product))
        failures++;
    PurempRat *det = puremp_matrix_determinant(m);
    PurempRat *identity = puremp_matrix_get(id, 1, 1);
    PurempRat *empty_sum = puremp_matrix_get(product, 1, 2);
    puremp_matrix_free(m);
    puremp_matrix_free(inv);
    puremp_matrix_free(id);
    puremp_matrix_free(a);
    puremp_matrix_free(b);
    puremp_matrix_free(product);
    puremp_matrix_free(NULL);
    check_str("determinant", puremp_rat_to_string(det), "3/4");
    check_str("inverse times matrix", puremp_rat_to_string(identity), "1");
    check_str("empty inner product", puremp_rat_to_string(empty_sum), "0");
    puremp_rat_free(det);
    puremp_rat_free(identity);
    puremp_rat_free(empty_sum);
}

static void check_lattice(void) {
    PurempInt *zero = puremp_int_from_i64(0);
    PurempInt *three = puremp_int_from_i64(3);
    PurempInt *five = puremp_int_from_i64(5);
    const PurempInt *entries[] = {three, zero, zero, five};
    const PurempInt *queries[] = {five, three, zero, five};
    PurempIMatrix *basis = puremp_imatrix_new(2, 2, entries, 4);
    PurempIMatrix *targets = puremp_imatrix_new(2, 2, queries, 4);
    PurempIMatrix *target = puremp_imatrix_new(1, 2, queries, 2);
    PurempIMatrix *member = puremp_imatrix_new(1, 2, queries + 2, 2);
    PurempIMatrix *wrong = puremp_imatrix_new(1, 1, entries, 1);
    entries[1] = NULL;
    if (!basis || !targets || !target || !wrong ||
        puremp_imatrix_new(2, 2, entries, 4) || puremp_imatrix_new(2, 2, NULL, 4) ||
        puremp_imatrix_new(1, 2, entries, 4) || puremp_imatrix_new(SIZE_MAX, 2, NULL, 0) ||
        puremp_imatrix_rows(NULL) != SIZE_MAX || puremp_imatrix_cols(NULL) != SIZE_MAX ||
        puremp_imatrix_get(basis, 0, 2) || puremp_imatrix_get(basis, 2, 0))
        failures++;
    puremp_int_free(zero);
    puremp_int_free(three);
    puremp_int_free(five);

    PurempIMatrix *lll = puremp_imatrix_lll_reduce_fp(basis, 0);
    PurempIMatrix *bkz = puremp_imatrix_bkz_reduce(basis, 2, 1);
    PurempIMatrix *shortest = puremp_imatrix_shortest_vector(basis, 1);
    PurempIMatrix *closest = puremp_imatrix_closest_vector(basis, target, 0);
    PurempIMatrix *nearby = puremp_imatrix_babai_nearest_plane(basis, target);
    PurempIMatrix *coords = puremp_imatrix_lattice_coordinates(basis, member);
    PurempIMatrix *outside = puremp_imatrix_lattice_coordinates(basis, target);
    if (puremp_imatrix_lattice_contains(basis, member) != 1 ||
        puremp_imatrix_lattice_contains(basis, target) != 0 ||
        puremp_imatrix_lattice_contains(basis, wrong) != -1 ||
        puremp_imatrix_lattice_contains(NULL, member) != -1 ||
        puremp_imatrix_lattice_contains(basis, NULL) != -1 ||
        puremp_imatrix_lattice_contains(basis, targets) != -1 ||
        puremp_imatrix_lattice_coordinates(basis, wrong) ||
        puremp_imatrix_babai_nearest_plane(basis, targets) ||
        puremp_imatrix_rows(coords) != 1 || puremp_imatrix_cols(coords) != 2 ||
        puremp_imatrix_rows(outside) != 0 || puremp_imatrix_cols(outside) != 2)
        failures++;
    puremp_imatrix_free(outside);
    PurempCvpPlan *plan = puremp_cvp_plan_new(basis, 0);
    if (!plan || puremp_cvp_plan_new(NULL, 1) || puremp_imatrix_closest_vector(basis, wrong, 1) ||
        puremp_imatrix_closest_vector(basis, targets, 0))
        failures++;
    puremp_imatrix_free(basis);
    PurempIMatrix *reduced = puremp_cvp_plan_reduced_basis(plan);
    PurempIMatrix *reduced_coords = puremp_cvp_plan_reduced_coordinates(plan, member);
    PurempIMatrix *plan_nearby = puremp_cvp_plan_babai_nearest_plane(plan, target);
    outside = puremp_cvp_plan_reduced_coordinates(plan, target);
    if (puremp_cvp_plan_contains(plan, member) != 1 ||
        puremp_cvp_plan_contains(plan, target) != 0 ||
        puremp_cvp_plan_contains(plan, wrong) != -1 ||
        puremp_cvp_plan_contains(plan, NULL) != -1 ||
        puremp_cvp_plan_contains(NULL, target) != -1 ||
        puremp_cvp_plan_babai_nearest_plane(plan, wrong) ||
        puremp_cvp_plan_reduced_coordinates(plan, targets) ||
        puremp_cvp_plan_reduced_basis(NULL) ||
        puremp_imatrix_rows(outside) != 0 || puremp_imatrix_cols(outside) != 2)
        failures++;
    puremp_imatrix_free(outside);
    puremp_imatrix_free(member);
    PurempIMatrix *single = puremp_cvp_plan_closest_vector(plan, target, 1);
    PurempIMatrix *batch = puremp_cvp_plan_closest_vectors(plan, targets, 0);
    if (puremp_cvp_plan_closest_vectors(plan, wrong, 1) ||
        puremp_cvp_plan_closest_vector(plan, targets, 1) ||
        puremp_cvp_plan_closest_vector(plan, NULL, 1) ||
        puremp_cvp_plan_closest_vectors(NULL, targets, 1))
        failures++;
    puremp_cvp_plan_free(plan);
    if (puremp_imatrix_rows(reduced) != 2 || puremp_imatrix_cols(reduced) != 2 ||
        puremp_imatrix_rows(reduced_coords) != 1 || puremp_imatrix_cols(reduced_coords) != 2)
        failures++;
    PurempInt *c = puremp_imatrix_get(coords, 0, 1);
    PurempInt *u = puremp_imatrix_get(nearby, 0, 0);
    PurempInt *v = puremp_imatrix_get(plan_nearby, 0, 1);
    check_str("original coefficient", puremp_int_to_string(c), "1");
    check_str("Babai, x", puremp_int_to_string(u), "6");
    check_str("planned Babai, y", puremp_int_to_string(v), "5");
    puremp_int_free(c);
    puremp_int_free(u);
    puremp_int_free(v);
    puremp_imatrix_free(coords);
    puremp_imatrix_free(nearby);
    puremp_imatrix_free(reduced);
    puremp_imatrix_free(reduced_coords);
    puremp_imatrix_free(plan_nearby);
    puremp_imatrix_free(target);
    puremp_imatrix_free(targets);
    puremp_imatrix_free(wrong);
    if (puremp_imatrix_rows(lll) != 2 || puremp_imatrix_rows(bkz) != 2 ||
        puremp_imatrix_rows(shortest) != 1 || puremp_imatrix_cols(shortest) != 2 ||
        puremp_imatrix_rows(closest) != 1 || puremp_imatrix_rows(single) != 1 ||
        puremp_imatrix_rows(batch) != 2 || puremp_imatrix_cols(batch) != 2)
        failures++;
    PurempInt *x = puremp_imatrix_get(batch, 0, 0);
    PurempInt *y = puremp_imatrix_get(batch, 1, 1);
    puremp_imatrix_free(batch);
    check_str("first closest vector, x", puremp_int_to_string(x), "6");
    check_str("second closest vector, y", puremp_int_to_string(y), "5");
    puremp_int_free(x);
    puremp_int_free(y);
    puremp_imatrix_free(lll);
    puremp_imatrix_free(bkz);
    puremp_imatrix_free(shortest);
    puremp_imatrix_free(closest);
    puremp_imatrix_free(single);
    PurempIMatrix *empty = puremp_imatrix_new(0, 7, NULL, 0);
    PurempIMatrix *none = puremp_imatrix_shortest_vector(empty, 1);
    plan = puremp_cvp_plan_new(empty, 1);
    reduced = puremp_cvp_plan_reduced_basis(plan);
    PurempIMatrix *origin = puremp_imatrix_new(1, 0, NULL, 0);
    PurempIMatrix *empty_basis = puremp_imatrix_new(0, 0, NULL, 0);
    coords = puremp_imatrix_lattice_coordinates(empty_basis, origin);
    if (puremp_imatrix_rows(none) != 0 || puremp_imatrix_cols(none) != 7 ||
        puremp_imatrix_rows(reduced) != 0 || puremp_imatrix_cols(reduced) != 7 ||
        puremp_cvp_plan_contains(plan, origin) != -1 ||
        puremp_imatrix_rows(coords) != 1 || puremp_imatrix_cols(coords) != 0)
        failures++;
    puremp_imatrix_free(coords);
    puremp_imatrix_free(origin);
    puremp_imatrix_free(empty_basis);
    puremp_imatrix_free(reduced);
    puremp_cvp_plan_free(plan);
    puremp_imatrix_free(none);
    puremp_imatrix_free(empty);
}

int main(void) {
    check_aggregates();
    check_lattice();
    printf("puremp version: %s\n", puremp_version());

    /* 2^100 via repeated FFI multiplication of a parsed base. */
    PurempInt *two = puremp_int_from_i64(2);
    PurempInt *acc = puremp_int_pow(two, 100);
    check_str("2^100", puremp_int_to_string(acc),
              "1267650600228229401496703205376");

    /* (2^64) * (2^64) == 2^128 */
    PurempInt *big = puremp_int_from_str("18446744073709551616");
    PurempInt *sq = puremp_int_mul(big, big);
    check_str("2^64 * 2^64", puremp_int_to_string(sq),
              "340282366920938463463374607431768211456");

#ifdef FE_INVALID
    /* The floating-point estimate of the root of 2^128 - 1 rounds up
     * to 2^64. NumPy checks the hardware exception flags after a call. */
    PurempInt *max128 = puremp_int_from_str("340282366920938463463374607431768211455");
    feclearexcept(FE_INVALID);
    PurempInt *root = puremp_int_isqrt(max128);
    if (fetestexcept(FE_INVALID)) {
        fprintf(stderr, "FAIL isqrt raised FE_INVALID\n");
        failures++;
    }
    check_str("isqrt(2^128 - 1)", puremp_int_to_string(root), "18446744073709551615");
    puremp_int_free(root);
    puremp_int_free(max128);
#endif

    /* Signed subtraction: 3 - 5 == -2 */
    PurempInt *three = puremp_int_from_i64(3);
    PurempInt *five = puremp_int_from_i64(5);
    PurempInt *diff = puremp_int_sub(three, five);
    check_str("3 - 5", puremp_int_to_string(diff), "-2");

    /* Comparison and sign sentinels. */
    if (puremp_int_cmp(three, five) != -1) {
        fprintf(stderr, "FAIL cmp(3,5) != -1\n");
        failures++;
    }
    if (puremp_int_sign(diff) != -1) {
        fprintf(stderr, "FAIL sign(-2) != -1\n");
        failures++;
    }
    /* NULL handling must not crash. */
    if (puremp_int_cmp(NULL, five) != -2) {
        fprintf(stderr, "FAIL cmp(NULL,_) != -2\n");
        failures++;
    }
    if (puremp_int_from_str("not a number") != NULL) {
        fprintf(stderr, "FAIL parse of junk returned non-NULL\n");
        failures++;
    }

    /* Rational: 1/2 + 1/3 == 5/6, and parse "1.5" == 3/2. */
    PurempRat *half = puremp_rat_from_str("1/2");
    PurempRat *third = puremp_rat_from_str("1/3");
    PurempRat *sum = puremp_rat_add(half, third);
    check_str("1/2 + 1/3", puremp_rat_to_string(sum), "5/6");
    PurempRat *onefive = puremp_rat_from_str("1.5");
    check_str("parse 1.5", puremp_rat_to_string(onefive), "3/2");
    /* Division-by-zero rational returns NULL rather than trapping. */
    PurempRat *zero = puremp_rat_from_str("0");
    if (puremp_rat_div(half, zero) != NULL) {
        fprintf(stderr, "FAIL rat_div by zero returned non-NULL\n");
        failures++;
    }

    PurempRat *negative_half = puremp_rat_from_str("-15/6");
    PurempInt *numer = puremp_rat_numerator(negative_half);
    PurempInt *denom = puremp_rat_denominator(negative_half);
    PurempInt *lower = puremp_rat_floor(negative_half);
    PurempInt *upper = puremp_rat_ceil(negative_half);
    PurempInt *whole = puremp_rat_trunc(negative_half);
    PurempInt *rounded = puremp_rat_round(negative_half);
    PurempRat *squared = puremp_rat_square(negative_half);
    PurempRat *reciprocal = puremp_rat_recip(negative_half);
    PurempRat *inverse_cube = puremp_rat_pow(negative_half, -3);
    if (puremp_rat_recip(zero) || puremp_rat_pow(zero, -1) ||
        puremp_rat_pow(negative_half, INT32_MIN) || puremp_rat_square(NULL) ||
        puremp_rat_numerator(NULL) || puremp_rat_denominator(NULL) ||
        puremp_rat_round(NULL)) failures++;
    puremp_rat_free(negative_half);
    check_str("fraction numerator", puremp_int_to_string(numer), "-5");
    check_str("fraction denominator", puremp_int_to_string(denom), "2");
    check_str("fraction floor", puremp_int_to_string(lower), "-3");
    check_str("fraction ceiling", puremp_int_to_string(upper), "-2");
    check_str("fraction truncation", puremp_int_to_string(whole), "-2");
    check_str("fraction nearest even", puremp_int_to_string(rounded), "-2");
    check_str("fraction square", puremp_rat_to_string(squared), "25/4");
    check_str("fraction reciprocal", puremp_rat_to_string(reciprocal), "-2/5");
    check_str("fraction power", puremp_rat_to_string(inverse_cube), "-8/125");
    puremp_int_free(numer);
    puremp_int_free(denom);
    puremp_int_free(lower);
    puremp_int_free(upper);
    puremp_int_free(whole);
    puremp_int_free(rounded);
    puremp_rat_free(squared);
    puremp_rat_free(reciprocal);
    puremp_rat_free(inverse_cube);

    /* Float: sqrt(2) ≈ 1.4142, and π to 5 places. */
    PurempFloat *ftwo = puremp_float_from_double(2.0, 200);
    PurempFloat *root2 = puremp_float_sqrt(ftwo, 200, 0);
    double r2 = puremp_float_to_double(root2);
    if (r2 < 1.41421 || r2 > 1.41422) {
        fprintf(stderr, "FAIL sqrt(2) double = %.10f\n", r2);
        failures++;
    } else {
        printf("ok   sqrt(2) = %.10f\n", r2);
    }
    PurempFloat *pi = puremp_float_pi(200, 0);
    check_str("pi (5 dp)", puremp_float_to_string(pi, 5), "3.14159");

    PurempInt *minus = puremp_int_neg(five);
    PurempInt *q = puremp_int_div(minus, two);
    PurempInt *rem = puremp_int_rem(minus, two);
    PurempInt *power = puremp_int_modpow(two, three, five);
    PurempInt *izero = puremp_int_from_i64(0);
    check_str("truncated division", puremp_int_to_string(q), "-2");
    check_str("signed remainder", puremp_int_to_string(rem), "-1");
    check_str("modular power", puremp_int_to_string(power), "3");
    if (puremp_int_pow(two, UINT64_MAX) || puremp_float_from_double(1.0, UINT64_MAX) ||
        puremp_float_from_exact_string("1p0@18446744073709551615")) failures++;
    if (puremp_int_isqrt(minus) || puremp_int_div(two, izero) ||
        puremp_int_modpow(NULL, two, five) || puremp_int_modpow(two, minus, five))
        failures++;

    PurempRat *exact = puremp_rat_from_double(0.1);
    check_str("exact binary64", puremp_rat_to_string(exact),
              "3602879701896397/36028797018963968");
    if (puremp_rat_to_double(exact) != 0.1 || puremp_rat_from_double(INFINITY) ||
        !isnan(puremp_rat_to_double(NULL))) failures++;
    PurempFloat *fthird = puremp_float_from_rat(third, 173, 0);
    char *encoding = puremp_float_to_exact_string(fthird);
    PurempFloat *roundtrip = puremp_float_from_exact_string(encoding);
    puremp_string_free(encoding);
    if (puremp_float_precision(roundtrip) != 173 ||
        puremp_float_cmp(fthird, roundtrip) != 0 ||
        puremp_float_cmp(NULL, roundtrip) != -2) failures++;
    PurempFloat *ln = puremp_float_ln(ftwo, 100, 0);
    check_str("ln(2)", puremp_float_to_string(ln, 8), "0.69314718");
    PurempFloat *tangent = puremp_float_tan(ftwo, 100, 0);
    check_str("tan(2)", puremp_float_to_string(tangent, 8), "-2.18503986");
    PurempFloat *minus_zero = puremp_float_from_double(-0.0, 53);
    PurempFloat *tan_zero = puremp_float_tan(minus_zero, 79, 0);
    check_str("tan(-0)", puremp_float_to_exact_string(tan_zero), "-0@79");
    PurempFloat *ln_zero = puremp_float_ln(minus_zero, 80, 0);
    check_str("ln(-0)", puremp_float_to_exact_string(ln_zero), "-inf@80");
    PurempFloat *ln_negative = puremp_float_ln(tangent, 80, 0);
    check_str("ln(negative)", puremp_float_to_exact_string(ln_negative), "nan@80");
    PurempFloat *far = puremp_float_from_exact_string("1p70000@1");
    if (!far || puremp_float_tan(NULL, 80, 0) || puremp_float_tan(ftwo, UINT64_MAX, 0) ||
        puremp_float_ln(ftwo, UINT64_C(1) << 30, 0) || puremp_float_exp(far, 80, 0) ||
        puremp_float_sin(far, 80, 0) || puremp_float_cos(far, 80, 0) ||
        puremp_float_tan(far, 80, 0)) {
        fprintf(stderr, "FAIL elementary function error handling\n");
        failures++;
    }
    puremp_float_free(far);
    puremp_float_free(ln_negative);
    puremp_float_free(ln_zero);
    puremp_float_free(tan_zero);
    puremp_float_free(minus_zero);
    puremp_float_free(tangent);

    PurempDecimal *price = puremp_decimal_from_str("12451");
    PurempDecimal *units = puremp_decimal_from_str("1e4");
    PurempDecimal *each = puremp_decimal_div_quantized(price, units, -2, PUREMP_HALF_EVEN);
    check_str("single rounding", puremp_decimal_to_string(each), "1.25");
    PurempDecimal *dzero = puremp_decimal_from_str("0");
    PurempDecimal *huge = puremp_decimal_from_str("1e9223372036854775807");
    check_str("compact scale", puremp_decimal_to_scientific_string(huge),
              "1e9223372036854775807");
    if (puremp_decimal_div(price, dzero, 20, 0) ||
        puremp_decimal_to_string(huge) || puremp_decimal_quantize(each, -1, 7) ||
        puremp_decimal_cmp(each, NULL) != -2 || puremp_decimal_add(NULL, each))
        failures++;
    puremp_decimal_free(NULL);
    puremp_decimal_free(price);
    puremp_decimal_free(units);
    puremp_decimal_free(each);
    puremp_decimal_free(dzero);
    puremp_decimal_free(huge);
    puremp_int_free(minus);
    puremp_int_free(q);
    puremp_int_free(rem);
    puremp_int_free(power);
    puremp_int_free(izero);
    puremp_rat_free(exact);
    puremp_float_free(fthird);
    puremp_float_free(roundtrip);
    puremp_float_free(ln);
    puremp_int_free(two);
    puremp_int_free(acc);
    puremp_int_free(big);
    puremp_int_free(sq);
    puremp_int_free(three);
    puremp_int_free(five);
    puremp_int_free(diff);
    puremp_rat_free(half);
    puremp_rat_free(third);
    puremp_rat_free(sum);
    puremp_rat_free(onefive);
    puremp_rat_free(zero);
    puremp_float_free(ftwo);
    puremp_float_free(root2);
    puremp_float_free(pi);

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all C ABI smoke checks passed\n");
    return 0;
}
