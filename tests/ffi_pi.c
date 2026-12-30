/* Certified prefixes, BBP blocks, rational error bounds and exact identities. */
#include "puremp.h"
#include <assert.h>
#include <string.h>

static void expect(char *actual, const char *expected) {
    assert(actual && strcmp(actual, expected) == 0);
    puremp_string_free(actual);
}

static void constant(PurempFloat *value, const char *name) {
    PurempFloat *expected = puremp_float_eval(name, 137, 3);
    assert(value && expected && puremp_float_cmp(value, expected) == 0);
    puremp_float_free(value);
    puremp_float_free(expected);
}

int main(void) {
    expect(puremp_float_pi_digits(6), "3.141592");
    expect(puremp_float_pi_hex_digits(8), "3.243f6a88");
    expect(puremp_float_pi_hex_block(12, 7), "08d3131");
    expect(puremp_float_pi_hex_block(314, 12), "5a59b59c30d5");
    expect(puremp_float_pi_hex_block(UINT64_MAX, 0), "");
    assert(!puremp_float_pi_digits(UINT32_MAX));
    assert(!puremp_float_pi_hex_digits(UINT32_MAX));
    assert(!puremp_float_pi_hex_block(UINT64_MAX, 1));

    constant(puremp_float_pi_machin(137, 3), "pi");
    constant(puremp_float_pi_chudnovsky(137, 3), "pi");
    constant(puremp_float_tau(137, 3), "tau");
    constant(puremp_float_inv_pi(137, 3), "inv_pi");
    constant(puremp_float_sqrt_pi(137, 3), "sqrt_pi");
    constant(puremp_float_apery(137, 3), "apery");
    constant(puremp_float_golden_ratio(137, 3), "golden_ratio");
    constant(puremp_float_glaisher(137, 3), "glaisher");
    constant(puremp_float_khinchin(137, 3), "khinchin");
    assert(!puremp_float_pi_machin(0, 0));
    assert(!puremp_float_glaisher(32, -1));
    assert(!puremp_float_khinchin(32769, 0));

    PurempInt *limit = puremp_int_from_i64(314);
    PurempRat *pi = puremp_best_pi(limit), *lo = NULL, *hi = NULL;
    assert(pi);
    expect(puremp_rat_to_string(pi), "355/113");
    assert(!puremp_best_pi(NULL));
    assert(!puremp_best_rational(NULL, limit, &lo, &hi));
    assert(!puremp_best_rational("sin", limit, &lo, &hi));
    assert(!puremp_best_rational("pi", NULL, &lo, &hi));
    assert(!puremp_best_rational("pi", limit, &lo, &lo));
    assert(!puremp_best_rational("\xff", limit, &lo, &hi));
    assert(!lo && !hi);
    PurempRat *v = puremp_best_rational("pi", limit, &lo, &hi);
    assert(v && puremp_rat_cmp(pi, v) == 0 && lo && hi);
    assert(puremp_rat_cmp(lo, hi) < 0 && puremp_rat_to_double(hi) < 0);
    assert(!puremp_best_rational("?", limit, &lo, &hi));
    assert(lo && hi);
    puremp_rat_free(v);
    puremp_rat_free(lo);
    puremp_rat_free(hi);
    v = puremp_best_rational("golden_ratio", limit, NULL, NULL);
    assert(v);
    expect(puremp_rat_to_string(v), "377/233");
    puremp_rat_free(v);
    puremp_rat_free(pi);
    puremp_int_free(limit);

    const int64_t den[] = {5, 239};
    int64_t a[] = {-1, 4, -1};
    assert(puremp_verify_machin(den, 2, a, 3) == 1);
    a[0] += 8;
    assert(puremp_verify_machin(den, 2, a, 3) == 0);
    assert(puremp_verify_machin(NULL, 2, a, 3) == -1);
    assert(puremp_verify_machin(den, 2, NULL, 3) == -1);
    assert(puremp_verify_machin(den, 2, a, 2) == -1);
    assert(puremp_verify_machin(NULL, SIZE_MAX, NULL, 0) == -1);
    a[0] = 0;
    assert(puremp_verify_machin(NULL, 0, a, 1) == 1);
    a[0] = INT64_MIN;
    assert(puremp_verify_machin(NULL, 0, a, 1) == -1);
    return 0;
}
