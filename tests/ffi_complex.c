/* Explicit precision, directed rounding and complex vector operations. */
#include "puremp.h"
#include <assert.h>

static PurempComplex *make(double x, double y) {
    PurempFloat *a = puremp_float_from_double(x, 96);
    PurempFloat *b = puremp_float_from_double(y, 107);
    PurempComplex *z = puremp_complex_new(a, b);
    puremp_float_free(a);
    puremp_float_free(b);
    assert(z && puremp_complex_precision(z) == 107);
    return z;
}

static void scalar(PurempFloat *x, double expected) {
    assert(x && puremp_float_to_double(x) == expected);
    puremp_float_free(x);
}

static void pair(PurempComplex *z, double x, double y) {
    assert(z);
    PurempFloat *real = puremp_complex_real(z);
    PurempFloat *imag = puremp_complex_imag(z);
    puremp_complex_free(z);
    scalar(real, x);
    scalar(imag, y);
}

int main(void) {
    PurempFloat *a = puremp_float_from_double(4, 80);
    PurempFloat *b = puremp_float_from_double(1, 80);
    PurempFloat *d = a;
    assert(!puremp_float_add_sub(a, NULL, 2, 0, &d) && d == a);
    assert(!puremp_float_add_sub(a, b, 2, 4, NULL));
    scalar(puremp_float_add_sub(a, b, 2, 2, &d), 6);
    scalar(d, 3);
    puremp_float_free(a);
    puremp_float_free(b);

    PurempComplex *z = make(3, 4), *w = make(1, -2), *zero = make(0, 0);
    const PurempComplex *xs[] = {z, w}, *ys[] = {w, z}, *bad[] = {z, NULL};
    assert(puremp_complex_precision(NULL) == 0);
    pair(puremp_complex_mul_rounded(z, w, 2, 2), 12, -2);
    pair(puremp_complex_mul_rounded(z, w, 2, 3), 8, -2);
    pair(puremp_complex_div_rounded(z, w, 80, 0), -1, 2);
    pair(puremp_complex_fma(z, w, z, 80, 0), 14, 2);
    pair(puremp_complex_sum(xs, 2, 80, 0), 4, 2);
    pair(puremp_complex_dot(xs, ys, 2, 80, 0), 22, -4);
    pair(puremp_complex_inner_product(xs, ys, 1, 80, 0), -5, -10);
    pair(puremp_complex_inner_product(xs, xs, 2, 80, 0), 30, 0);
    scalar(puremp_complex_norm(xs, 1, 80, 0), 5);
    scalar(puremp_complex_squared_norm(xs, 2, 80, 0), 30);
    pair(puremp_complex_sum(NULL, 0, 80, 0), 0, 0);
    pair(puremp_complex_dot(NULL, NULL, 0, 80, 0), 0, 0);
    scalar(puremp_complex_norm(NULL, 0, 80, 0), 0);

    assert(!puremp_complex_mul_rounded(z, w, 0, 0));
    assert(!puremp_complex_div_rounded(z, zero, 80, 0));
    assert(!puremp_complex_fma(z, w, NULL, 80, 0));
    assert(!puremp_complex_inner_product(xs, ys, 2, 80, 9));
    assert(!puremp_complex_sum(bad, 2, 80, 0));
    assert(!puremp_complex_dot(xs, bad, 2, 80, 0));
    assert(!puremp_complex_norm(NULL, 1, 80, 0));
    assert(!puremp_complex_squared_norm(xs, SIZE_MAX, 80, 0));
    PurempComplex *result = puremp_complex_dot(xs, xs, 1, 11, 0);
    puremp_complex_free(z);
    puremp_complex_free(w);
    puremp_complex_free(zero);
    assert(puremp_complex_precision(result) == 11);
    pair(result, -7, 24);
    return 0;
}
