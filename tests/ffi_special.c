/* C ABI checks for directed special functions and integral order arguments. */
#include "puremp.h"
#include <assert.h>
#include <stddef.h>

static void expect(PurempFloat *value, double reference) {
    assert(value != NULL);
    assert(puremp_float_to_double(value) == reference);
    puremp_float_free(value);
}

int main(void) {
    expect(puremp_float_eval("sqrt(4) + sinpi(0.5)", 80, 0), 3.0);
    expect(puremp_float_eval("1 + 0.125 - 1", 3, 2), 0.25);
    assert(!puremp_float_eval(NULL, 80, 0));
    assert(!puremp_float_eval("1/0", 80, 0));
    assert(!puremp_float_eval("1", 80, 8));
    assert(!puremp_float_eval("\xff", 80, 0));
    PurempFloat *zero = puremp_float_from_double(0, 80);
    PurempFloat *half = puremp_float_from_double(0.5, 80);
    PurempFloat *one = puremp_float_from_double(1, 80);
    PurempFloat *two = puremp_float_from_double(2, 80);
    PurempFloat *neg = puremp_float_from_double(-1, 80);
    expect(puremp_float_riemann_zeta(neg, 80, 0), -1.0 / 12.0);
    expect(puremp_float_hurwitz_zeta(zero, two, 80, 0), -1.5);
    expect(puremp_float_polylog(half, -3, 80, 0), 26.0);
    expect(puremp_float_digamma(one, 80, 0), -0.5772156649015329);
    expect(puremp_float_polygamma(one, 1, 80, 0), 1.6449340668482264);
    expect(puremp_float_bessel_j(one, -1, 80, 0), -0.4400505857449335);
    expect(puremp_float_bessel_i(zero, 0, 80, 0), 1.0);
    expect(puremp_float_bessel_k(one, 0, 80, 0), 0.42102443824070834);
    expect(puremp_float_bessel_y(one, 0, 80, 0), 0.08825696421567696);
    expect(puremp_float_airy_ai(zero, 80, 0), 0.3550280538878172);
    expect(puremp_float_airy_bi(zero, 80, 0), 0.6149266274460007);
    expect(puremp_float_erf_inv_rounded(zero, 80, 3), 0.0);
    expect(puremp_float_erfc_inv_rounded(one, 80, 2), 0.0);
    expect(puremp_float_gamma_p_rounded(one, one, 3, 2), 0.75);
    expect(puremp_float_gamma_p_rounded(one, one, 3, 3), 0.625);
    expect(puremp_float_gamma_q_rounded(one, zero, 80, 0), 1.0);
    expect(puremp_float_upper_incomplete_gamma_rounded(one, zero, 80, 0), 1.0);
    expect(puremp_float_lower_incomplete_gamma_rounded(one, zero, 80, 0), 0.0);
    expect(puremp_float_regularized_beta_rounded(one, two, half, 80, 0), 0.75);
    expect(puremp_float_regularized_beta_complement_rounded(one, two, half, 80, 0), 0.25);
    expect(puremp_float_incomplete_beta_rounded(one, two, half, 80, 0), 0.375);
    assert(!puremp_float_bessel_j(NULL, 0, 80, 0));
    assert(!puremp_float_bessel_k(one, INT64_MIN, 80, 0));
    assert(!puremp_float_airy_ai(zero, 0, 0));
    assert(!puremp_float_hurwitz_zeta(one, half, 80, 0));
    assert(!puremp_float_gamma_p_rounded(one, one, 80, 5));
    puremp_float_free(zero);
    puremp_float_free(half);
    puremp_float_free(one);
    puremp_float_free(two);
    puremp_float_free(neg);
    return 0;
}
