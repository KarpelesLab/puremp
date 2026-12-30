/* Reuse FFT plans across real and complex transforms. */
#include "puremp.h"
#include <assert.h>
#include <math.h>

static void value(PurempFloat *x, double want) {
    assert(x && fabs(puremp_float_to_double(x) - want) < 1e-25);
    puremp_float_free(x);
}

static void bin(const PurempCVector *v, size_t k, double re, double im) {
    PurempComplex *z = puremp_cvector_get(v, k);
    assert(z);
    value(puremp_complex_real(z), re);
    value(puremp_complex_imag(z), im);
    puremp_complex_free(z);
}

static void samples(PurempFMatrix *v, const double *want, size_t n) {
    assert(v && puremp_fmatrix_rows(v) == n && puremp_fmatrix_cols(v) == 1);
    for (size_t i = 0; i < n; ++i) value(puremp_fmatrix_get(v, i, 0), want[i]);
    puremp_fmatrix_free(v);
}

int main(void) {
    PurempFloat *a = puremp_float_from_double(1, 104);
    PurempFloat *z = puremp_float_from_double(0, 104);
    PurempFloat *b = puremp_float_from_double(-1, 104);
    const PurempFloat *data[] = {a, z, b, z};
    PurempFMatrix *row = puremp_fmatrix_new(1, 4, data, 4);
    PurempFMatrix *matrix = puremp_fmatrix_new(2, 2, data, 4);
    PurempFftPlan *plan = puremp_fft_plan_new(4, 100);
    assert(puremp_fft_plan_len(plan) == 4 && puremp_fft_plan_precision(plan) == 100);
    assert(!puremp_fft_plan_new(1, 0) && !puremp_fft_plan_new(SIZE_MAX, 80));
    assert(puremp_fft_plan_len(NULL) == SIZE_MAX && !puremp_fft_plan_precision(NULL));
    assert(!puremp_fft_plan_rfft(plan, matrix));
    assert(!puremp_dct(matrix, 80));
    assert(!puremp_fft_plan_rfft(NULL, row));

    const double x[] = {1, 0, -1, 0}, h[] = {0, 1, 0, -1};
    const double ac[] = {2, 0, -1, 0}, conv[] = {1, 0, -2, 0, 1, 0, 0};
    const double corr[] = {0, -1, 0, 2, 0, -1, 0};
    const double half[] = {1, -1};
    samples(puremp_resample_real(row, 2, 100), half, 2);
    samples(puremp_fft_plan_hilbert_transform(plan, row), h, 4);
    samples(puremp_autocorrelate_real(row, 100), ac, 4);
    samples(puremp_convolve_real(row, row, 100), conv, 7);
    samples(puremp_correlate_real(row, row, 100), corr, 7);
    PurempFMatrix *c = puremp_dct(row, 100);
    samples(puremp_idct(c, 100), x, 4);
    puremp_fmatrix_free(c);
    c = puremp_dst_i(row, 100);
    samples(puremp_idst_i(c, 100), x, 4);
    puremp_fmatrix_free(c);
    c = puremp_dst_ii(row, 100);
    samples(puremp_idst_ii(c, 100), x, 4);
    puremp_fmatrix_free(c);

    PurempCVector *analytic = puremp_fft_plan_analytic_signal(plan, row);
    PurempCVector *v = puremp_fft_plan_rfft(plan, row);
    puremp_fmatrix_free(row);
    assert(puremp_cvector_len(v) == 3 && puremp_cvector_precision(v) == 100);
    assert(!puremp_cvector_get(v, 3));
    bin(v, 1, 2, 0);
    bin(analytic, 1, 0, 1);
    samples(puremp_fft_plan_irfft(plan, v), x, 4);
    assert(!puremp_fft_plan_irfft(plan, analytic));
    assert(!puremp_fft_plan_fft(plan, v));
    PurempCVector *spectrum = puremp_fft_plan_fft(plan, analytic);
    bin(spectrum, 1, 4, 0);
    PurempCVector *inverse = puremp_fft_plan_ifft(plan, spectrum);
    puremp_fft_plan_free(plan);
    puremp_cvector_free(spectrum);
    puremp_cvector_free(analytic);
    puremp_cvector_free(v);
    bin(inverse, 3, 0, -1);
    puremp_cvector_free(inverse);

    PurempComplex *i = puremp_complex_new(z, a);
    const PurempComplex *entries[] = {i, NULL};
    assert(!puremp_cvector_new(entries, 2) && !puremp_cvector_new(NULL, 1));
    assert(!puremp_cvector_new(entries, SIZE_MAX));
    v = puremp_cvector_new(entries, 1);
    puremp_complex_free(i);
    PurempCVector *u = puremp_convolve(v, v, 100);
    bin(u, 0, -1, 0);
    puremp_cvector_free(u);
    u = puremp_correlate(v, v, 100);
    bin(u, 0, 1, 0);
    puremp_cvector_free(u);
    u = puremp_autocorrelate(v, 100);
    bin(u, 0, 1, 0);
    puremp_cvector_free(u);
    puremp_cvector_free(v);
    v = puremp_cvector_new(NULL, 0);
    assert(v && puremp_cvector_len(v) == 0 && puremp_cvector_precision(v) == 0);
    puremp_cvector_free(v);
    puremp_fmatrix_free(matrix);
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(z);
    return 0;
}
