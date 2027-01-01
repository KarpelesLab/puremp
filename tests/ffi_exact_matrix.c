/* Dense rational decompositions, rank loss, weights, output ownership. */
#include "puremp.h"
#include <assert.h>
#include <stdint.h>

static void check(const PurempMatrix *m, size_t i, size_t j, const char *expected) {
    PurempRat *v = puremp_matrix_get(m, i, j);
    PurempRat *e = puremp_rat_from_str(expected);
    assert(v && e && puremp_rat_cmp(v, e) == 0);
    puremp_rat_free(v);
    puremp_rat_free(e);
}

static void jordan(void) {
    const int64_t data[] = {0, 2, 0, 0, 0, 0, 0, 0, 5};
    PurempMatrix *a = puremp_matrix_from_i64(3, 3, data, 9);
    PurempRat *zero = puremp_rat_from_double(0);
    size_t length = 17, count = 91;
    assert(!puremp_matrix_jordan_chains(a, zero, &length, 0, &count));
    assert(!puremp_matrix_jordan_chains(NULL, zero, NULL, 0, NULL));
    assert(puremp_matrix_jordan_block_lengths(a, zero, &length, 0) == SIZE_MAX);
    assert(puremp_matrix_jordan_block_lengths(a, NULL, &length, 1) == SIZE_MAX);
    assert(!puremp_matrix_drazin_inverse(NULL, &count));
    assert(length == 17 && count == 91);
    assert(puremp_matrix_jordan_block_lengths(a, zero, NULL, 0) == 1);
    assert(puremp_matrix_jordan_block_lengths(a, zero, &length, 1) == 1 && length == 2);
    length = 0;
    PurempMatrix *b = puremp_matrix_jordan_chains(a, zero, &length, 1, &count);
    assert(length == 2 && count == 1 && puremp_matrix_cols(b) == 2);
    PurempMatrix *p = puremp_matrix_spectral_projector(a, zero);
    PurempMatrix *d = puremp_matrix_drazin_inverse(a, &count);
    assert(count == 2 && !puremp_matrix_group_inverse(a));
    PurempMatrix *g = puremp_matrix_group_inverse(p);
    PurempMatrix *k = NULL;
    PurempMatrix *c = puremp_matrix_image_and_kernel(a, &k);
    assert(!puremp_matrix_image_and_kernel(a, NULL));
    puremp_matrix_free(a);
    puremp_rat_free(zero);
    check(d, 2, 2, "1/5");
    check(p, 0, 0, "1");
    check(p, 2, 2, "0");
    check(g, 1, 1, "1");
    assert(puremp_matrix_cols(c) == 2 && puremp_matrix_cols(k) == 1);
    puremp_matrix_free(b);
    puremp_matrix_free(c);
    puremp_matrix_free(k);
    puremp_matrix_free(d);
    puremp_matrix_free(p);
    puremp_matrix_free(g);
}

static void equations(void) {
    const int64_t data[] = {2}, one[] = {1}, rhs[] = {6};
    PurempMatrix *a = puremp_matrix_from_i64(1, 1, data, 1);
    PurempMatrix *b = puremp_matrix_from_i64(1, 1, one, 1);
    PurempMatrix *c = puremp_matrix_from_i64(1, 1, rhs, 1);
    PurempMatrix *s = puremp_matrix_solve_sylvester(a, b, c);
    PurempMatrix *t = puremp_matrix_solve_stein(a, b, c);
    PurempMatrix *x = puremp_matrix_solve_continuous_lyapunov(a, c);
    PurempMatrix *y = puremp_matrix_solve_discrete_lyapunov(a, c);
    assert(!puremp_matrix_solve_stein(b, b, a));
    assert(!puremp_matrix_solve_discrete_lyapunov(b, a));
    assert(!puremp_matrix_solve_sylvester(NULL, b, c));
    assert(!puremp_matrix_solve_continuous_lyapunov(a, NULL));
    puremp_matrix_free(a);
    puremp_matrix_free(b);
    puremp_matrix_free(c);
    check(s, 0, 0, "2");
    check(t, 0, 0, "-6");
    check(x, 0, 0, "-3/2");
    check(y, 0, 0, "-2");
    puremp_matrix_free(s);
    puremp_matrix_free(t);
    puremp_matrix_free(x);
    puremp_matrix_free(y);
}

static void polynomials(void) {
    const int64_t data[] = {1, 2, 0, 1}, direction[] = {1, 0, 3, 0};
    const int64_t numer[] = {0, 0, 1}, denom[] = {0, 1}, rhs[] = {1, 0};
    PurempMatrix *a = puremp_matrix_from_i64(2, 2, data, 4);
    PurempMatrix *e = puremp_matrix_from_i64(2, 2, direction, 4);
    PurempMatrix *p = puremp_matrix_from_i64(3, 1, numer, 3);
    PurempMatrix *q = puremp_matrix_from_i64(2, 1, denom, 2);
    PurempMatrix *b = puremp_matrix_from_i64(2, 1, rhs, 2);
    PurempMatrix *zero = puremp_matrix_new(0, 1, NULL, 0);
    PurempMatrix *empty = puremp_matrix_new(0, 0, NULL, 0);
    PurempMatrix *f = puremp_matrix_characteristic_polynomial(a);
    PurempMatrix *g = puremp_matrix_minimal_polynomial(a);
    PurempMatrix *h = puremp_matrix_minimal_polynomial_on(a, b);
    PurempMatrix *square = puremp_matrix_evaluate_polynomial(a, p);
    PurempMatrix *v = puremp_matrix_apply_polynomial(a, h, b);
    PurempMatrix *r = puremp_matrix_evaluate_rational_function(a, p, q);
    PurempMatrix *j = puremp_matrix_polynomial_jvp(a, p, e);
    PurempMatrix *t = puremp_matrix_polynomial_vjp(a, p, e);
    PurempMatrix *u = puremp_matrix_rational_function_jvp(a, p, q, e);
    PurempMatrix *w = puremp_matrix_rational_function_vjp(a, p, q, e);
    PurempMatrix *z = puremp_matrix_evaluate_polynomial(a, zero);
    assert(!puremp_matrix_characteristic_polynomial(empty));
    assert(!puremp_matrix_characteristic_polynomial(b));
    assert(!puremp_matrix_minimal_polynomial(NULL));
    assert(!puremp_matrix_minimal_polynomial_on(a, p));
    assert(!puremp_matrix_evaluate_polynomial(a, a));
    assert(!puremp_matrix_evaluate_rational_function(a, f, f));
    assert(!puremp_matrix_polynomial_vjp(a, p, b));
    assert(!puremp_matrix_rational_function_jvp(a, p, zero, e));
    assert(!puremp_matrix_rational_function_vjp(a, p, q, NULL));
    puremp_matrix_free(a);
    puremp_matrix_free(e);
    assert(puremp_matrix_rows(f) == 3 && puremp_matrix_cols(f) == 1);
    check(f, 1, 0, "-2");
    check(g, 2, 0, "1");
    check(h, 0, 0, "-1");
    check(square, 0, 1, "4");
    check(v, 0, 0, "0");
    check(r, 0, 1, "2");
    check(j, 0, 1, "2");
    check(t, 1, 0, "8");
    check(u, 1, 0, "3");
    check(w, 0, 0, "1");
    check(z, 1, 1, "0");
    PurempMatrix *all[] = {p, q, b, zero, empty, f, g, h, square, v, r, j, t, u, w, z};
    for (size_t k = 0; k < sizeof all / sizeof *all; ++k) {
        puremp_matrix_free(all[k]);
    }
}

int main(void) {
    polynomials();
    equations();
    jordan();
    const int64_t data[] = {0, 0, 0, 1, 2, 1, 2, 4, 2};
    const int64_t rhs[] = {9, 2, 4};
    const int64_t weights[] = {0, 1, 0};
    PurempMatrix *a = puremp_matrix_from_i64(3, 3, data, 9);
    PurempMatrix *b = puremp_matrix_from_i64(3, 1, rhs, 3);
    PurempMatrix *w = puremp_matrix_from_i64(3, 1, weights, 3);
    PurempRat *lambda = puremp_rat_from_str("2");
    size_t i = 80, j = 90, r = 18;
    assert(!puremp_matrix_rref(a, &j, 0, &r));
    assert(j == 90 && r == 18);
    assert(puremp_matrix_skeleton_indices(a, &i, &j, 0) == SIZE_MAX);
    assert(i == 80 && j == 90);
    assert(puremp_matrix_skeleton_indices(NULL, NULL, NULL, 0) == SIZE_MAX);
    assert(puremp_matrix_skeleton_indices(a, NULL, NULL, 0) == 1);
    assert(puremp_matrix_skeleton_indices(a, &i, &j, 1) == 1);
    assert(i == 1 && j == 0);
    PurempMatrix *rr = puremp_matrix_rref(a, &j, 1, &r);
    assert(rr && r == 1 && j == 0);
    PurempMatrix *second = a;
    assert(!puremp_matrix_solve_affine(a, b, &second) && second == a);
    assert(!puremp_matrix_solve_affine(a, a, NULL));
    assert(!puremp_matrix_rank_factorization(NULL, &second) && second == a);
    assert(!puremp_matrix_rank_factorization(a, NULL));
    assert(!puremp_matrix_solve_columns(a, a));
    assert(!puremp_matrix_weighted_least_squares(a, b, a));
    assert(!puremp_matrix_weighted_ridge_least_squares(a, b, w, NULL));
    assert(!puremp_matrix_least_squares(NULL, b));
    PurempMatrix *c = puremp_matrix_rank_factorization(a, &second);
    PurempMatrix *kernel = NULL;
    PurempMatrix *p = puremp_matrix_solve_affine(a, a, &kernel);
    PurempMatrix *basis = puremp_matrix_right_kernel_basis(a);
    PurempMatrix *image = puremp_matrix_image_basis(a);
    PurempMatrix *pinv = puremp_matrix_pseudoinverse(a);
    PurempMatrix *col = puremp_matrix_column_projector(a);
    PurempMatrix *row = puremp_matrix_row_projector(a);
    PurempMatrix *h = puremp_matrix_leverage_scores(a);
    PurempMatrix *x = puremp_matrix_least_squares(a, b);
    PurempMatrix *y = puremp_matrix_ridge_least_squares(a, b, lambda);
    PurempMatrix *u = puremp_matrix_weighted_least_squares(a, b, w);
    PurempMatrix *v = puremp_matrix_weighted_ridge_least_squares(a, b, w, lambda);
    puremp_matrix_free(a);
    puremp_matrix_free(b);
    puremp_matrix_free(w);
    puremp_rat_free(lambda);

    PurempMatrix *original = puremp_matrix_mul(c, second);
    PurempMatrix *coords = puremp_matrix_solve_columns(image, original);
    check(original, 2, 1, "4");
    check(coords, 0, 1, "2");
    check(p, 0, 1, "2");
    check(rr, 0, 2, "1");
    check(kernel, 0, 0, "-2");
    check(basis, 0, 1, "-1");
    check(pinv, 0, 2, "1/15");
    check(col, 2, 2, "4/5");
    check(row, 0, 1, "1/3");
    check(h, 1, 0, "1/5");
    check(x, 0, 0, "1/3");
    check(y, 0, 0, "5/17");
    check(u, 1, 0, "2/3");
    check(v, 0, 0, "1/5");
    PurempMatrix *results[] = {rr, c, second, p, kernel, basis, image, pinv, col,
                               row, h, x, y, u, v, original, coords};
    for (size_t k = 0; k < sizeof results / sizeof *results; ++k) {
        puremp_matrix_free(results[k]);
    }

    PurempMatrix *empty = puremp_matrix_new(0, 3, NULL, 0);
    PurempMatrix *zero = puremp_matrix_rref(empty, NULL, 0, &r);
    assert(zero && r == 0 && puremp_matrix_cols(zero) == 3);
    puremp_matrix_free(zero);
    puremp_matrix_free(empty);
    empty = puremp_matrix_new(0, SIZE_MAX, NULL, 0);
    assert(empty && !puremp_matrix_row_projector(empty));
    assert(!puremp_matrix_right_kernel_basis(empty));
    puremp_matrix_free(empty);
    return 0;
}
