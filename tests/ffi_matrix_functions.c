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
    PurempFMatrix *root = puremp_fmatrix_sqrt(a, 128, 0);
    PurempFMatrix *power = puremp_fmatrix_pow(a, half, 96, 32);
    PurempFMatrix *inverse = puremp_fmatrix_powi(a, -3, 96);
    PurempFMatrix *x = puremp_fmatrix_solve_sylvester(a, b, c, 96, 0);
    assert(!puremp_fmatrix_sqrt(NULL, 96, 32));
    assert(!puremp_fmatrix_pow(a, NULL, 96, 32));
    assert(!puremp_fmatrix_powi(c, 2, 96));
    assert(!puremp_fmatrix_solve_sylvester(a, b, a, 96, 32));
    assert(!puremp_fmatrix_solve_sylvester(a, b, NULL, 96, 32));
    puremp_fmatrix_free(a);
    puremp_fmatrix_free(b);
    puremp_fmatrix_free(c);
    puremp_float_free(zero);
    puremp_float_free(one);
    puremp_float_free(two);
    puremp_float_free(half);
    assert(puremp_fmatrix_precision(root) == 128);
    expect(root, 0, 1, 1.0);
    expect(power, 0, 1, 1.0);
    expect(inverse, 0, 1, -6.0);
    expect(x, 0, 0, 0.0);
    expect(x, 1, 0, 1.0);
    puremp_fmatrix_free(root);
    puremp_fmatrix_free(power);
    puremp_fmatrix_free(inverse);
    puremp_fmatrix_free(x);
    return 0;
}
