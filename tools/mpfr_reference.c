/* Generate independent, correctly rounded binary reference values. The Rust
 * crate never links against MPFR or GMP. Only this test executable uses them.
 * Build with cc tools/mpfr_reference.c -lmpfr -lgmp -o mpfr_reference. */
#include <stdio.h>
#include <stdlib.h>
#include <mpfr.h>

typedef int (*unary)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);

static void exact(mpfr_srcptr value) {
    if (mpfr_zero_p(value)) {
        printf("%s0@%ld", mpfr_signbit(value) ? "-" : "", (long)mpfr_get_prec(value));
    } else {
        mpz_t mantissa;
        mpz_init(mantissa);
        mpfr_exp_t e = mpfr_get_z_2exp(mantissa, value);
        gmp_printf("%Zdp%ld@%ld", mantissa, (long)e, (long)mpfr_get_prec(value));
        mpz_clear(mantissa);
    }
}

static void emit(const char *name, unary f, mpfr_srcptr x, mpfr_prec_t precision) {
    static const mpfr_rnd_t modes[] = {MPFR_RNDN, MPFR_RNDZ, MPFR_RNDU, MPFR_RNDD, MPFR_RNDA};
    mpfr_t y;
    mpfr_init2(y, precision);
    for (int i = 0; i < 5; ++i) {
        f(y, x, modes[i]);
        if (!mpfr_number_p(y)) abort();
        printf("%s %d ", name, i);
        exact(x);
        putchar(' ');
        exact(y);
        putchar('\n');
    }
    mpfr_clear(y);
}

static void cases(mpfr_srcptr x, mpfr_prec_t p) {
    /* Bound the output exponent of exp. Very large inputs are for testing
     * trigonometric argument reduction and logarithm normalization. */
    if (mpfr_cmpabs_ui(x, 128) <= 0) emit("exp", mpfr_exp, x, p);
    if (mpfr_sgn(x) > 0) emit("ln", mpfr_log, x, p);
    if (mpfr_sgn(x) >= 0) emit("sqrt", mpfr_sqrt, x, p);
    emit("sin", mpfr_sin, x, p);
    emit("cos", mpfr_cos, x, p);
    emit("tan", mpfr_tan, x, p);
}

int main(int argc, char **argv) {
    static const mpfr_prec_t bits[] = {1, 2, 8, 24, 53, 63, 64, 65, 113, 192, 256, 512, 1024};
    unsigned long seed = argc > 1 ? strtoul(argv[1], NULL, 10) : 1729;
    unsigned long n = argc > 2 ? strtoul(argv[2], NULL, 10) : 64;
    gmp_randstate_t rng;
    gmp_randinit_mt(rng);
    gmp_randseed_ui(rng, seed);
    mpfr_t x, epsilon;
    mpfr_inits2(321, x, epsilon, (mpfr_ptr)0);
    for (int sign = -1; sign <= 1; sign += 2) {
        mpfr_set_zero(x, sign);
        cases(x, 53);
        mpfr_set_si_2exp(epsilon, sign, -256, MPFR_RNDN);
        cases(epsilon, 24);
        mpfr_add_ui(x, epsilon, 1, MPFR_RNDN);
        cases(x, 80);
        mpfr_const_pi(x, MPFR_RNDN);
        mpfr_div_2ui(x, x, 1, MPFR_RNDN);
        mpfr_add(x, x, epsilon, MPFR_RNDN);
        cases(x, 113);
        mpfr_set_si_2exp(x, sign, 1024, MPFR_RNDN);
        cases(x, 53);
    }
    mpfr_set_ui(x, 1, MPFR_RNDN);
    cases(x, 1);
    static const mpfr_prec_t large[] = {1536, 4096, 8192, 9216, 16384, 32768};
    for (size_t i = 0; i < sizeof large / sizeof large[0]; ++i) {
        mpfr_urandomb(x, rng);
        mpfr_add_ui(x, x, 3, MPFR_RNDN);
        cases(x, large[i]);
    }
    for (unsigned long i = 0; i < n; ++i) {
        mpfr_urandomb(x, rng);
        mpfr_mul_2si(x, x, (long)gmp_urandomm_ui(rng, 37) - 29, MPFR_RNDN);
        if (i % 3 == 0) mpfr_neg(x, x, MPFR_RNDN);
        cases(x, bits[i % (sizeof bits / sizeof bits[0])]);
    }
    mpfr_clears(x, epsilon, (mpfr_ptr)0);
    gmp_randclear(rng);
    mpfr_free_cache();
    return fflush(stdout) != 0;
}
