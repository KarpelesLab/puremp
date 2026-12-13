/* Independent complex reference. The Rust library never links with MPC. */
#include <stdio.h>
#include <stdlib.h>
#include <mpc.h>

typedef int (*unary)(mpc_ptr, mpc_srcptr, mpc_rnd_t);

static void exact(mpfr_srcptr x) {
    long p = (long)mpfr_get_prec(x);
    if (mpfr_zero_p(x)) {
        printf(" %s0@%ld", mpfr_signbit(x) ? "-" : "", p);
    } else {
        mpz_t n;
        mpz_init(n);
        mpfr_exp_t e = mpfr_get_z_2exp(n, x);
        gmp_printf(" %Zdp%ld@%ld", n, (long)e, p);
        mpz_clear(n);
    }
}

static void pair(mpc_srcptr z) {
    exact(mpc_realref(z));
    exact(mpc_imagref(z));
}

static void sample(mpc_srcptr z, mpfr_prec_t p) {
    static const mpc_rnd_t modes[] = {
        MPC_RNDNN, MPC_RNDZZ, MPC_RNDUU, MPC_RNDDD, MPC_RNDAA
    };
    static const struct {const char *name; unary op;} ops[] = {
        {"exp", mpc_exp}, {"ln", mpc_log}, {"sqrt", mpc_sqrt},
        {"sin", mpc_sin}, {"cos", mpc_cos}, {"tan", mpc_tan},
        {"sinh", mpc_sinh}, {"cosh", mpc_cosh}, {"tanh", mpc_tanh},
        {"asin", mpc_asin}, {"acos", mpc_acos}, {"atan", mpc_atan},
        {"asinh", mpc_asinh}, {"acosh", mpc_acosh}, {"atanh", mpc_atanh},
    };
    mpc_t result;
    mpc_init2(result, p);
    for (size_t j = 0; j < sizeof ops / sizeof *ops; ++j) {
        for (int k = 0; k < 5; ++k) {
            ops[j].op(result, z, modes[k]);
            if (!mpfr_number_p(mpc_realref(result)) || !mpfr_number_p(mpc_imagref(result))) {
                continue; /* exact poles */
            }
            printf("%s %d", ops[j].name, k);
            pair(z);
            pair(result);
            putchar('\n');
        }
    }
    /* A genuinely complex exponent, avoiding real-axis exact powers. */
    if (!mpfr_zero_p(mpc_realref(z)) && !mpfr_zero_p(mpc_imagref(z))) {
        mpc_t power;
        mpc_init2(power, 53);
        mpc_set_d_d(power, -0.125, 0.5, MPC_RNDNN);
        for (int k = 0; k < 5; ++k) {
            mpc_pow(result, z, power, modes[k]);
            printf("pow %d", k);
            pair(z);
            pair(power);
            pair(result);
            putchar('\n');
        }
        mpc_clear(power);
    }
    mpc_clear(result);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    unsigned long seed = strtoul(argv[1], NULL, 10);
    unsigned long count = strtoul(argv[2], NULL, 10);
    gmp_randstate_t rng;
    gmp_randinit_default(rng);
    gmp_randseed_ui(rng, seed);
    mpc_t z;
    mpc_init2(z, 80);
    const double axis[] = {-2, -1, -0.5, -0., 0., 0.5, 1, 2};
    for (size_t i = 0; i < sizeof axis / sizeof *axis; ++i) {
        for (size_t j = 0; j < sizeof axis / sizeof *axis; ++j) {
            mpc_set_d_d(z, axis[i], axis[j], MPC_RNDNN);
            sample(z, 53);
        }
    }
    mpc_set_d_d(z, 1., 1., MPC_RNDNN);
    mpfr_div_2ui(mpc_imagref(z), mpc_imagref(z), 300, MPFR_RNDN);
    sample(z, 113);
    mpc_set_d_d(z, -3., -4., MPC_RNDNN);
    sample(z, 512);
    for (unsigned long i = 0; i < count; ++i) {
        mpc_set_prec(z, 24 + gmp_urandomm_ui(rng, 245));
        mpfr_ptr parts[] = {mpc_realref(z), mpc_imagref(z)};
        for (int j = 0; j < 2; ++j) {
            mpfr_urandomb(parts[j], rng);
            long scale = (long)gmp_urandomm_ui(rng, 21) - 16;
            mpfr_mul_2si(parts[j], parts[j], scale, MPFR_RNDN);
            if (gmp_urandomm_ui(rng, 2)) mpfr_neg(parts[j], parts[j], MPFR_RNDN);
        }
        sample(z, 2 + gmp_urandomm_ui(rng, 255));
    }
    mpc_clear(z);
    gmp_randclear(rng);
    return ferror(stdout) != 0;
}
