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

int main(void) {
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
