/* Matrix function ABI, independent handles and invalid arguments. */
#include "puremp.h"
#include <assert.h>

static void expect(const PurempFMatrix *a, size_t i, size_t j, double reference) {
    PurempFloat *v = puremp_fmatrix_get(a, i, j);
    assert(v && puremp_float_to_double(v) == reference);
    puremp_float_free(v);
}

int main(void) {
    PurempFloat *zero = puremp_float_from_double(0, 96);
    PurempFloat *one = puremp_float_from_double(1, 96);
    PurempFloat *two = puremp_float_from_double(2, 96);
    PurempFloat *half = puremp_float_from_double(0.5, 96);
    const PurempFloat *shear[] = {one, two, zero, one};
    const PurempFloat *column[] = {two, two};
    PurempFMatrix *a = puremp_fmatrix_new(2, 2, shear, 4);
    PurempFMatrix *b = puremp_fmatrix_new(1, 1, &shear[0], 1);
    PurempFMatrix *c = puremp_fmatrix_new(2, 1, column, 2);
    PurempFMatrix *sum = puremp_fmatrix_add(a, a, 100, 0);
    PurempFMatrix *diff = puremp_fmatrix_sub(a, a, 100, 3);
    PurempFMatrix *prod = puremp_fmatrix_mul(a, c, 100, 0);
    PurempFMatrix *automatic = puremp_fmatrix_mul_parallel(a, c, 100, 0, 0);
    expect(automatic, 0, 0, 6.0);
    puremp_fmatrix_free(automatic);
    assert(!puremp_fmatrix_mul_parallel(c, a, 100, 0, 1));
    assert(!puremp_fmatrix_mul(NULL, c, 80, 0));
    assert(!puremp_fmatrix_mul(a, c, 0, 0));
    assert(!puremp_fmatrix_add(a, a, 80, 5));
    assert(!puremp_fmatrix_sub(a, b, 80, 0));
    assert(!puremp_fmatrix_mul(c, a, 80, 0));
    PurempFMatrix *root = puremp_fmatrix_sqrt(a, 128, 0);
    PurempFMatrix *power = puremp_fmatrix_pow(a, half, 96, 32);
    PurempFMatrix *inverse = puremp_fmatrix_powi(a, -3, 96);
    PurempFMatrix *x = puremp_fmatrix_solve_sylvester(a, b, c, 96, 0);
    assert(!puremp_fmatrix_sqrt(NULL, 96, 32));
    assert(!puremp_fmatrix_pow(a, NULL, 96, 32));
    assert(!puremp_fmatrix_powi(c, 2, 96));
    assert(!puremp_fmatrix_solve_sylvester(a, b, a, 96, 32));
    assert(!puremp_fmatrix_solve_sylvester(a, b, NULL, 96, 32));
    PurempQr *qr = puremp_fmatrix_qr(a, 80);
    PurempFMatrix *q = puremp_qr_q(qr);
    PurempFMatrix *r = puremp_qr_r(qr);
    PurempFMatrix *qr_product = puremp_fmatrix_mul(q, r, 80, 0);
    puremp_qr_free(qr);
    assert(!puremp_fmatrix_qr(a, 0));
    assert(!puremp_qr_q(NULL));

    PurempSvd *svd = puremp_fmatrix_svd(b, 128, 64);
    PurempFMatrix *u = puremp_svd_u(svd);
    PurempFMatrix *s = puremp_svd_singular_values(svd);
    PurempFMatrix *vt = puremp_svd_vt(svd);
    puremp_svd_free(svd);
    assert(!puremp_fmatrix_svd(NULL, 128, 64));
    PurempFMatrix *values = puremp_fmatrix_singular_values(b, 120, 0);
    assert(!puremp_fmatrix_singular_values(NULL, 120, 64));
    assert(!puremp_fmatrix_singular_values(b, 0, 64));
    assert(!puremp_fmatrix_singular_values(a, 120, 0));
    /* Fit both columns of a with design c = [2, 2]^T.
     * The common denominator is 8 + lambda^2. */
    PurempFMatrix *fit = puremp_fmatrix_least_squares(c, a, 100, 0);
    PurempFMatrix *ridge = puremp_fmatrix_ridge_least_squares(c, a, two, 112, 0);
    PurempFMatrix *plain = puremp_fmatrix_ridge_least_squares(c, a, zero, 112, 0);
    PurempFloat *negative = puremp_float_from_double(-1, 96);
    assert(!puremp_fmatrix_ridge_least_squares(c, a, negative, 96, 0));
    assert(!puremp_fmatrix_ridge_least_squares(c, a, NULL, 96, 0));
    assert(!puremp_fmatrix_ridge_least_squares(c, b, two, 96, 64));
    assert(!puremp_fmatrix_ridge_least_squares(a, c, two, 96, 0));
    assert(!puremp_fmatrix_ridge_least_squares(c, a, two, 0, 0));
    assert(!puremp_fmatrix_least_squares(c, b, 96, 64));
    puremp_float_free(negative);

    PurempEigen *eigen = puremp_fmatrix_eigen(b, 112, 16);
    PurempComplex *value = puremp_eigen_value(eigen, 0);
    PurempComplex *vector = puremp_eigen_vector(eigen, 0, 0);
    assert(!puremp_eigen_value(eigen, 1));
    assert(!puremp_eigen_vector(eigen, 1, 0));
    assert(!puremp_fmatrix_eigen(c, 112, 16));
    puremp_eigen_free(eigen);

    PurempRefined *result = puremp_fmatrix_solve_refined(a, c, 80, 3);
    PurempFMatrix *solution = puremp_refined_solution(result);
    PurempFloat *residual = puremp_refined_residual_bound(result);
    PurempFloat *error = puremp_refined_error_bound(result);
    assert(puremp_refined_iterations(result) <= 3);
    assert(puremp_refined_iterations(NULL) == SIZE_MAX);
    assert(!puremp_fmatrix_solve_refined(a, a, 80, 3));
    puremp_refined_free(result);

    puremp_fmatrix_free(a);
    puremp_fmatrix_free(b);
    puremp_fmatrix_free(c);
    puremp_float_free(zero);
    puremp_float_free(one);
    puremp_float_free(two);
    puremp_float_free(half);
    assert(puremp_fmatrix_precision(root) == 128);
    expect(sum, 0, 1, 4.0);
    expect(diff, 0, 1, 0.0);
    expect(prod, 0, 0, 6.0);
    puremp_fmatrix_free(sum);
    puremp_fmatrix_free(diff);
    puremp_fmatrix_free(prod);
    expect(root, 0, 1, 1.0);
    expect(power, 0, 1, 1.0);
    expect(inverse, 0, 1, -6.0);
    expect(x, 0, 0, 0.0);
    expect(x, 1, 0, 1.0);
    puremp_fmatrix_free(root);
    puremp_fmatrix_free(power);
    puremp_fmatrix_free(inverse);
    puremp_fmatrix_free(x);
    expect(qr_product, 0, 1, 2);
    puremp_fmatrix_free(qr_product);
    puremp_fmatrix_free(q);
    puremp_fmatrix_free(r);
    assert(puremp_fmatrix_precision(u) == 128);
    assert(puremp_fmatrix_precision(vt) == 128);
    expect(s, 0, 0, 1);
    puremp_fmatrix_free(u);
    puremp_fmatrix_free(s);
    puremp_fmatrix_free(vt);
    assert(puremp_fmatrix_precision(values) == 120);
    assert(puremp_fmatrix_rows(values) == 1 && puremp_fmatrix_cols(values) == 1);
    expect(values, 0, 0, 1);
    assert(puremp_fmatrix_precision(ridge) == 112);
    assert(puremp_fmatrix_rows(ridge) == 1 && puremp_fmatrix_cols(ridge) == 2);
    expect(ridge, 0, 0, 1. / 6.);
    expect(ridge, 0, 1, 0.5);
    expect(fit, 0, 0, 0.25);
    expect(fit, 0, 1, 0.75);
    expect(plain, 0, 0, 0.25);
    expect(plain, 0, 1, 0.75);
    puremp_fmatrix_free(values);
    puremp_fmatrix_free(fit);
    puremp_fmatrix_free(ridge);
    puremp_fmatrix_free(plain);
    PurempFloat *real = puremp_complex_real(value);
    PurempFloat *modulus = puremp_complex_abs(vector);
    assert(real && puremp_float_to_double(real) == 1);
    assert(modulus && puremp_float_to_double(modulus) == 1);
    puremp_complex_free(value);
    puremp_complex_free(vector);
    puremp_float_free(real);
    puremp_float_free(modulus);
    expect(solution, 0, 0, -2);
    expect(solution, 1, 0, 2);
    assert(residual && puremp_float_to_double(residual) == 0);
    assert(error && puremp_float_to_double(error) == 0);
    puremp_fmatrix_free(solution);
    puremp_float_free(residual);
    puremp_float_free(error);
    return 0;
}
