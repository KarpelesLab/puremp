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

static const mpfr_rnd_t modes[] = {MPFR_RNDN, MPFR_RNDZ, MPFR_RNDU, MPFR_RNDD, MPFR_RNDA};

static void emit(const char *name, unary f, mpfr_srcptr x, mpfr_prec_t precision) {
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

/* For functions without a direct MPFR equivalent, refine both
 * directed bounds until every rounding is decided. */
enum composed_op {
    SINC, SINCPI, EXPREL, EXPM1MX, LOG1PMX, COSM1, COSPI_M1,
    COSHM1, SINHC, TANHC, ASINHC,
    SIGMOID, SOFTPLUS, LOG_SIGMOID, LOGIT
};

static void composed(mpfr_srcptr x, mpfr_prec_t p, enum composed_op op) {
    static const char *names[] = {
        "sinc", "sincpi", "exprel", "expm1mx", "log1pmx", "cosm1", "cospi_m1",
        "coshm1", "sinhc", "tanhc", "asinhc",
        "sigmoid", "softplus", "log_sigmoid", "logit"
    };
    mpfr_t a, lo, hi, pi, y, z;
    mpfr_init2(a, mpfr_get_prec(x));
    if (op == SIGMOID || op == LOG_SIGMOID) {
        mpfr_neg(a, x, MPFR_RNDN);
    } else {
        mpfr_abs(a, x, MPFR_RNDN);
    }
    mpfr_inits2(p, y, z, (mpfr_ptr)0);
    for (mpfr_prec_t guard = 32; ; guard *= 2) {
        if (guard > 65536) {
            fprintf(stderr, "MPFR bounds unresolved for %s at %ld bits\n", names[op], (long)p);
            abort();
        }
        mpfr_prec_t w = p + guard;
        mpfr_inits2(w, lo, hi, pi, (mpfr_ptr)0);
        for (int upper = 0; upper <= 1; ++upper) {
            mpfr_ptr b = upper ? hi : lo;
            mpfr_rnd_t d = upper ? MPFR_RNDU : MPFR_RNDD;
            mpfr_rnd_t opposite = upper ? MPFR_RNDD : MPFR_RNDU;
            if (op == SIGMOID) {
                mpfr_exp(b, a, opposite);
                mpfr_add_ui(b, b, 1, opposite);
                mpfr_ui_div(b, 1, b, d);
            } else if (op == SOFTPLUS) {
                mpfr_exp(b, x, d);
                mpfr_log1p(b, b, d);
            } else if (op == LOG_SIGMOID) {
                mpfr_exp(b, a, opposite);
                mpfr_log1p(b, b, opposite);
                mpfr_neg(b, b, d);
            } else if (op == LOGIT) {
                mpfr_ui_sub(b, 1, x, opposite);
                mpfr_div(b, x, b, d);
                mpfr_log(b, b, d);
            } else if (mpfr_zero_p(a)) {
                mpfr_set_ui(b, op == SINC || op == SINCPI || op == EXPREL ||
                               op == SINHC || op == TANHC || op == ASINHC, d);
            } else if (op == SINHC || op == TANHC || op == ASINHC) {
                unary f = op == SINHC ? mpfr_sinh : op == TANHC ? mpfr_tanh : mpfr_asinh;
                f(b, a, d);
                mpfr_div(b, b, a, d);
            } else if (op == COSHM1) {
                mpfr_cosh(b, a, d);
                mpfr_sub_ui(b, b, 1, d);
            } else if (op == COSM1 || op == COSPI_M1) {
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
                (op == COSPI_M1 ? mpfr_cospi : mpfr_cos)(b, a, d);
#else
                if (op == COSPI_M1) abort();
                mpfr_cos(b, a, d);
#endif
                mpfr_sub_ui(b, b, 1, d);
                if (mpfr_zero_p(b)) mpfr_set_zero(b, 1);
            } else if (op == EXPREL) {
                /* Division by x reverses the bounds for negative x. */
                int upper_num = upper != (mpfr_sgn(x) < 0);
                mpfr_expm1(b, x, upper_num ? MPFR_RNDU : MPFR_RNDD);
                mpfr_div(b, b, x, d);
            } else if (op == LOG1PMX || op == EXPM1MX) {
                (op == LOG1PMX ? mpfr_log1p : mpfr_expm1)(b, x, d);
                mpfr_sub(b, b, x, d);
            } else if (op == SINCPI && mpfr_integer_p(a)) {
                mpfr_set_zero(b, 1);
            } else {
                /* Both cardinal sines are even. */
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
                (op == SINCPI ? mpfr_sinpi : mpfr_sin)(b, a, d);
#else
                if (op == SINCPI) abort();
                mpfr_sin(b, a, d);
#endif
                mpfr_div(b, b, a, d);
                if (op == SINCPI) {
                    int round_pi_up = upper == (mpfr_sgn(b) < 0);
                    mpfr_const_pi(pi, round_pi_up ? MPFR_RNDU : MPFR_RNDD);
                    mpfr_div(b, b, pi, d);
                }
            }
        }
        int done = 1;
        for (int i = 0; i < 5; ++i) {
            mpfr_set(y, lo, modes[i]);
            mpfr_set(z, hi, modes[i]);
            if (!mpfr_number_p(y) || !mpfr_equal_p(y, z)) done = 0;
        }
        if (done) {
            for (int i = 0; i < 5; ++i) {
                mpfr_set(y, lo, modes[i]);
                printf("%s %d ", names[op], i);
                exact(x); putchar(' '); exact(y); putchar('\n');
            }
        }
        mpfr_clears(lo, hi, pi, (mpfr_ptr)0);
        if (done) break;
    }
    mpfr_clears(a, y, z, (mpfr_ptr)0);
}

static void constants(mpfr_prec_t p) {
    static const char *names[] = {"pi", "ln2", "euler_gamma", "catalan", "e"};
    mpfr_t y;
    mpfr_init2(y, p);
    for (int i = 0; i < 5; ++i) {
        for (int k = 0; k < 5; ++k) {
            switch (k) {
            case 0: mpfr_const_pi(y, modes[i]); break;
            case 1: mpfr_const_log2(y, modes[i]); break;
            case 2: mpfr_const_euler(y, modes[i]); break;
            case 3: mpfr_const_catalan(y, modes[i]); break;
            default:
                mpfr_set_ui(y, 1, MPFR_RNDN);
                mpfr_exp(y, y, modes[i]);
            }
            /* A dummy operand keeps all records in the same format. */
            printf("%s %d 0@1 ", names[k], i);
            exact(y);
            putchar('\n');
        }
    }
    mpfr_clear(y);
}

static void power(mpfr_srcptr a, mpfr_srcptr b, mpfr_prec_t p) {
    mpfr_t y;
    mpfr_init2(y, p);
    for (int i = 0; i < 5; ++i) {
        mpfr_pow(y, a, b, modes[i]);
        if (!mpfr_number_p(y)) abort();
        printf("pow %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(y); putchar('\n');
    }
    mpfr_clear(y);
}

static void arithmetic(mpfr_ptr a, mpfr_ptr b, mpfr_ptr c, mpfr_prec_t p) {
    mpfr_t r, one, minus_a;
    mpfr_init2(one, 1);
    mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_init2(minus_a, mpfr_get_prec(a));
    mpfr_neg(minus_a, a, MPFR_RNDN);
    mpfr_init2(r, p);
    for (int i = 0; i < 5; ++i) {
        mpfr_ptr xs[] = {a, b, c}, ys[] = {b, c, a};
        mpfr_sum(r, xs, 3, modes[i]);
        printf("sum %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(c); putchar(' '); exact(r); putchar('\n');
        mpfr_dot(r, xs, ys, 3, modes[i]);
        printf("dot %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(c); putchar(' '); exact(r); putchar('\n');
        if (mpfr_sgn(a) > 0 && mpfr_sgn(b) > 0) {
            mpfr_agm(r, a, b, modes[i]);
            printf("agm %d ", i);
            exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
        }
        mpfr_fma(r, a, b, c, modes[i]);
        printf("fma %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(c); putchar(' '); exact(r); putchar('\n');
        mpfr_add(r, a, b, modes[i]);
        mpfr_div_2ui(r, r, 1, MPFR_RNDN);
        printf("midpoint %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
        /* Exact a + b*c - c*a, including extrapolation. */
        mpfr_ptr weights[] = {one, c, minus_a};
        if (mpfr_zero_p(c)) mpfr_set(r, a, modes[i]);
        else if (mpfr_cmp_ui(c, 1) == 0) mpfr_set(r, b, modes[i]);
        else if (mpfr_zero_p(a) && mpfr_zero_p(b)) mpfr_add(r, a, b, modes[i]);
        else mpfr_dot(r, xs, weights, 3, modes[i]);
        printf("lerp %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(c); putchar(' '); exact(r); putchar('\n');
        mpfr_atan2(r, a, b, modes[i]);
        printf("atan2 %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
            mpfr_atan2pi(r, a, b, modes[i]);
            printf("atan2pi %d ", i);
            exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
#endif
        if (!mpfr_zero_p(b)) {
            mpfr_fmod(r, a, b, modes[i]);
            printf("fmod %d ", i);
            exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
        }
        if (!mpfr_zero_p(b)) {
            mpfr_remainder(r, a, b, modes[i]);
            printf("remainder %d ", i);
            exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
        }
        mpfr_hypot(r, a, b, modes[i]);
        printf("hypot %d ", i);
        exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
    }
    /* The smallest exponent at zero is specific to each library. */
    if (!mpfr_zero_p(a)) {
        mpfr_set_prec(r, mpfr_get_prec(a));
        mpfr_set(r, a, MPFR_RNDN);
        mpfr_nextabove(r);
        printf("next_up 0 "); exact(a); putchar(' '); exact(r); putchar('\n');
        mpfr_set(r, a, MPFR_RNDN);
        mpfr_nextbelow(r);
        printf("next_down 0 "); exact(a); putchar(' '); exact(r); putchar('\n');
        mpfr_set_prec(r, 1);
        mpfr_set_ui_2exp(r, 1, mpfr_get_exp(a) - mpfr_get_prec(a), MPFR_RNDN);
        printf("ulp 0 "); exact(a); putchar(' '); exact(r); putchar('\n');
    }
    mpfr_clears(r, one, minus_a, (mpfr_ptr)0);
}

static void cases(mpfr_srcptr x, mpfr_prec_t p) {
    /* Bound the output exponent of exp. Very large inputs are for testing
     * trigonometric argument reduction and logarithm normalization. */
    if (mpfr_cmpabs_ui(x, 128) <= 0) {
        emit("exp", mpfr_exp, x, p);
        emit("exp2", mpfr_exp2, x, p);
        emit("exp10", mpfr_exp10, x, p);
        emit("expm1", mpfr_expm1, x, p);
        composed(x, p, EXPREL);
        composed(x, p, EXPM1MX);
        composed(x, p, SIGMOID);
        composed(x, p, SOFTPLUS);
        composed(x, p, LOG_SIGMOID);
        if (mpfr_sgn(x) > 0 && mpfr_cmp_ui(x, 1) < 0) composed(x, p, LOGIT);
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
        emit("exp2m1", mpfr_exp2m1, x, p);
        emit("exp10m1", mpfr_exp10m1, x, p);
#endif
        emit("sinh", mpfr_sinh, x, p);
        emit("cosh", mpfr_cosh, x, p);
        composed(x, p, COSHM1);
        composed(x, p, SINHC);
        composed(x, p, TANHC);
        composed(x, p, ASINHC);
        if (p <= 1024) {
            emit("erf", mpfr_erf, x, p);
            emit("erfc", mpfr_erfc, x, p);
            if (mpfr_sgn(x) > 0) emit("ln_gamma", mpfr_lngamma, x, p);
            if (p <= 256 && mpfr_sgn(x) >= 0 && mpfr_cmp_ui(x, 1))
                emit("zeta", mpfr_zeta, x, p);
            if (mpfr_sgn(x) > 0 || !mpfr_integer_p(x)) emit("gamma", mpfr_gamma, x, p);
        }
    }
    if (mpfr_sgn(x) > 0) {
        emit("ln", mpfr_log, x, p);
        emit("log2", mpfr_log2, x, p);
        emit("log10", mpfr_log10, x, p);
        emit("recip_sqrt", mpfr_rec_sqrt, x, p);
    }
    if (mpfr_cmp_si(x, -1) > 0) {
        emit("log1p", mpfr_log1p, x, p);
        composed(x, p, LOG1PMX);
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
        emit("log2p1", mpfr_log2p1, x, p);
        emit("log10p1", mpfr_log10p1, x, p);
#endif
    }
    if (mpfr_sgn(x) >= 0) emit("sqrt", mpfr_sqrt, x, p);
    emit("cbrt", mpfr_cbrt, x, p);
    emit("sin", mpfr_sin, x, p);
    composed(x, p, SINC);
    composed(x, p, COSM1);
    emit("cos", mpfr_cos, x, p);
    emit("tan", mpfr_tan, x, p);
    emit("atan", mpfr_atan, x, p);
    emit("tanh", mpfr_tanh, x, p);
    emit("asinh", mpfr_asinh, x, p);
    if (mpfr_cmp_ui(x, 1) >= 0) emit("acosh", mpfr_acosh, x, p);
    if (mpfr_cmpabs_ui(x, 1) < 0) emit("atanh", mpfr_atanh, x, p);
    if (mpfr_cmpabs_ui(x, 1) <= 0) {
        emit("asin", mpfr_asin, x, p);
        emit("acos", mpfr_acos, x, p);
    }
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
    emit("sinpi", mpfr_sinpi, x, p);
    composed(x, p, SINCPI);
    composed(x, p, COSPI_M1);
    emit("cospi", mpfr_cospi, x, p);
    emit("atanpi", mpfr_atanpi, x, p);
    if (mpfr_cmpabs_ui(x, 1) <= 0) {
        emit("asinpi", mpfr_asinpi, x, p);
        emit("acospi", mpfr_acospi, x, p);
    }
    mpfr_t t;
    mpfr_init2(t, p);
    mpfr_tanpi(t, x, MPFR_RNDN);
    if (mpfr_number_p(t)) emit("tanpi", mpfr_tanpi, x, p);
    mpfr_clear(t);
#endif
}

/* Deterministic special-function samples anchored near poles, roots and
 * interval endpoints. Keep the additional cases independent of the seed. */
static void special_cases(mpfr_ptr x, mpfr_ptr epsilon) {
    static const mpfr_prec_t bits[] = {1, 2, 8, 24, 53, 64, 113};
    for (int i = 0; i < 70; ++i) {
        int k = (i * 83 + 11) % 2048 - 1024;
        if (k % 256 == 0) continue;
        mpfr_prec_t p = bits[i % (sizeof bits / sizeof bits[0])];
        mpfr_set_si_2exp(x, k, -8, MPFR_RNDN);
        emit("atan", mpfr_atan, x, p);
        emit("sinh", mpfr_sinh, x, p);
        emit("cosh", mpfr_cosh, x, p);
        composed(x, p, COSHM1);
        composed(x, p, SINHC);
        composed(x, p, TANHC);
        composed(x, p, ASINHC);
        emit("tanh", mpfr_tanh, x, p);
        emit("asinh", mpfr_asinh, x, p);
        emit("erf", mpfr_erf, x, p);
        emit("erfc", mpfr_erfc, x, p);
        if (abs(k) < 256) {
            emit("asin", mpfr_asin, x, p);
            emit("acos", mpfr_acos, x, p);
            emit("atanh", mpfr_atanh, x, p);
        }
        if (k > 256) emit("acosh", mpfr_acosh, x, p);
        emit("gamma", mpfr_gamma, x, p);
        emit("digamma", mpfr_digamma, x, p);
        if (k > 0) {
            emit("ln_gamma", mpfr_lngamma, x, p);
            emit("zeta", mpfr_zeta, x, p);
        }
    }
    for (int sign = -1; sign <= 1; sign += 2) {
        mpfr_set_si_2exp(epsilon, sign, -200, MPFR_RNDN);
        mpfr_add_ui(x, epsilon, 1, MPFR_RNDN);
        if (sign == 1) {
            emit("acosh", mpfr_acosh, x, 53);
        } else {
            emit("asin", mpfr_asin, x, 53);
            emit("acos", mpfr_acos, x, 53);
            emit("atanh", mpfr_atanh, x, 53);
        }
        emit("zeta", mpfr_zeta, x, 53);
        emit("ln_gamma", mpfr_lngamma, x, 53);
        mpfr_sub_ui(x, epsilon, 1, MPFR_RNDN);
        emit("gamma", mpfr_gamma, x, 53);
        emit("digamma", mpfr_digamma, x, 53);
    }
}

static void high_precision_special_cases(mpfr_ptr x, mpfr_ptr epsilon) {
    /* Exercise wide Stirling coefficients, long positive series and the
     * large-argument continued fraction on either side of the crossover. */
    static const mpfr_prec_t bits[] = {1024, 2048, 4096};
    for (size_t i = 0; i < sizeof bits / sizeof bits[0]; ++i) {
        mpfr_prec_t p = bits[i];
        /* Reach the direct small-argument series at high precision
         * and the first rectangular blocks of odd and even terms. */
        mpfr_set_si_2exp(x, -37, -22, MPFR_RNDN);
        emit("sinh", mpfr_sinh, x, p);
        emit("cosh", mpfr_cosh, x, p);
        emit("tanh", mpfr_tanh, x, p);
        composed(x, p, COSHM1);
        composed(x, p, SINHC);
        composed(x, p, TANHC);
        mpfr_set_ui_2exp(x, 37, -5, MPFR_RNDN);
        emit("gamma", mpfr_gamma, x, p);
        emit("ln_gamma", mpfr_lngamma, x, p);
        emit("erf", mpfr_erf, x, p);
        emit("erfc", mpfr_erfc, x, p);
        mpfr_set_ui_2exp(epsilon, 31, -4, MPFR_RNDN);
        power(x, epsilon, p);
        mpfr_neg(x, x, MPFR_RNDN);
        emit("gamma", mpfr_gamma, x, p);
        mpfr_set_ui(x, 23, MPFR_RNDN);
        emit("erfc", mpfr_erfc, x, p);
        mpfr_set_ui(x, 43, MPFR_RNDN);
        emit("erfc", mpfr_erfc, x, p);
    }
    /* Both short dyadic and full-precision inputs. Exercise the
     * direct inverse series and its high-precision block transition. */
    static const mpfr_prec_t inv_bits[] = {102, 103, 512, 999, 1000, 2048, 8192, 16384};
    static const int shifts[] = {2, 16, 17, 32, 33, 64, 256, 1024, 4000};
    for (size_t i = 0; i < sizeof inv_bits / sizeof inv_bits[0]; ++i) {
        mpfr_prec_t p = inv_bits[i];
        mpfr_t t;
        mpfr_init2(t, p + 17);
        for (size_t j = 0; j < sizeof shifts / sizeof shifts[0]; ++j) {
            if (2 * shifts[j] > p + 4) continue;
            for (int k = 0; k < 2; ++k) {
                if (k == 0) mpfr_set_si_2exp(t, -3, -1, MPFR_RNDN);
                else {
                    mpfr_const_pi(t, MPFR_RNDN);
                    mpfr_div_2ui(t, t, 1, MPFR_RNDN);
                }
                mpfr_div_2ui(t, t, shifts[j], MPFR_RNDN);
                emit("atan", mpfr_atan, t, p);
                emit("asinh", mpfr_asinh, t, p);
                emit("atanh", mpfr_atanh, t, p);
                composed(t, p, ASINHC);
            }
        }
        mpfr_clear(t);
    }
    /* First two terms exactly dyadic, third term far beyond the
     * default working-precision budget. Also test the paired calls. */
    for (int sign = -1; sign <= 1; sign += 2) {
        mpfr_set_si_2exp(x, 3 * sign, -4001, MPFR_RNDN);
        emit("sin", mpfr_sin, x, 8192);
        emit("cos", mpfr_cos, x, 8192);
        emit("tan", mpfr_tan, x, 8192);
        emit("asin", mpfr_asin, x, 8192);
        emit("sinh", mpfr_sinh, x, 8192);
        emit("cosh", mpfr_cosh, x, 8192);
        emit("tanh", mpfr_tanh, x, 8192);
        composed(x, 8192, SINC);
        composed(x, 8192, COSM1);
        composed(x, 8192, COSHM1);
        composed(x, 8192, SINHC);
        composed(x, 8192, TANHC);
        mpfr_t near;
        mpfr_init2(near, 8192);
        mpfr_set_si_2exp(near, 9 * sign, -8003, MPFR_RNDN);
        mpfr_add_ui(near, near, 1, MPFR_RNDN);
        if (sign < 0) emit("acos", mpfr_acos, near, 8192);
        else emit("acosh", mpfr_acosh, near, 8192);
        mpfr_clear(near);
    }
    /* MPFR's default exponent range can still represent these tails. */
    mpfr_set_ui_2exp(x, 1, 14, MPFR_RNDN);
    emit("erfc", mpfr_erfc, x, 113);
    mpfr_set_ui_2exp(x, 1, 1024, MPFR_RNDN);
    emit("ln_gamma", mpfr_lngamma, x, 113);
    mpfr_set_ui_2exp(x, 1, -1024, MPFR_RNDN);
    emit("gamma", mpfr_gamma, x, 113);
    emit("ln_gamma", mpfr_lngamma, x, 113);
    emit("erf", mpfr_erf, x, 113);
    emit("erfc", mpfr_erfc, x, 113);
    emit("zeta", mpfr_zeta, x, 113);
}

/* Hit paths that require equal operand and result widths. Ordinary
 * mixed-precision records rarely exercise fixed-width float kernels. */
static void aligned(gmp_randstate_t rng) {
    static const mpfr_prec_t sizes[] = {
        53, 128, 256, 1024, 2048, 4096,
        1, 2, 63, 64, 65, 80, 113, 127, 129, 160, 191, 192,
        193, 224, 255, 257, 302, 320, 321, 384, 385, 448, 449, 512, 513
    };
    for (size_t k = 0; k < sizeof sizes / sizeof sizes[0]; ++k) {
        mpfr_prec_t p = sizes[k];
        mpfr_t a, b, r;
        mpfr_inits2(p, a, b, r, (mpfr_ptr)0);
        for (int j = 0; j < 32; ++j) {
            mpfr_urandomb(a, rng);
            mpfr_urandomb(b, rng);
            mpfr_add_ui(a, a, 1, MPFR_RNDN);
            mpfr_add_ui(b, b, 1, MPFR_RNDN);
            if (j < 3) {
                /* On either side of a product rounding boundary. */
                mpfr_set_ui(a, 2, MPFR_RNDN);
                mpfr_nextbelow(a);
                mpfr_set_ui(b, 1, MPFR_RNDN);
                for (int t = 0; t < j; ++t) mpfr_nextabove(b);
            }
            mpfr_mul_2si(a, a, j - 16, MPFR_RNDN);
            mpfr_mul_2si(b, b, j - 16, MPFR_RNDN);
            emit("sqrt", mpfr_sqrt, a, p);
            if (j % 2) {
                mpfr_neg(a, a, MPFR_RNDN);
                mpfr_neg(b, b, MPFR_RNDN);
            }
            /* Vary the relative signs and alignment for both outputs
             * of the paired sum and difference. */
            if (j >= 8) {
                static const long gaps[] = {0, 1, 2, 31, 62, 63, 64, 65};
                mpfr_mul_2si(b, b, gaps[j % 8] * (j < 16 ? -1 : 1), MPFR_RNDN);
                if (j < 24) mpfr_neg(b, b, MPFR_RNDN);
            }
            for (int i = 0; i < 5; ++i) {
                mpfr_add(r, a, b, modes[i]);
                printf("add %d ", i);
                exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
                mpfr_sub(r, a, b, modes[i]);
                printf("sub %d ", i);
                exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
                mpfr_mul(r, a, b, modes[i]);
                printf("mul %d ", i);
                exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
                mpfr_div(r, a, b, modes[i]);
                printf("div %d ", i);
                exact(a); putchar(' '); exact(b); putchar(' '); exact(r); putchar('\n');
            }
        }
        mpfr_clears(a, b, r, (mpfr_ptr)0);
    }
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
        /* Near one and near a reciprocal, resolving a directed rounding
         * can require many more working bits than the output precision. */
        mpfr_set_si_2exp(x, sign, -5000, MPFR_RNDN);
        composed(x, 113, COSHM1);
        mpfr_set_si_2exp(x, sign, -20000, MPFR_RNDN);
        composed(x, 113, SINHC);
        composed(x, 113, TANHC);
        composed(x, 113, ASINHC);
        mpfr_set_si_2exp(x, sign, 12, MPFR_RNDN);
        composed(x, 113, COSHM1);
        composed(x, 113, SINHC);
        composed(x, 113, TANHC);
        composed(x, 113, ASINHC);
        /* Explore saturation, the linear sigmoid midpoint, and the
         * nearest neighbours of a probability of one half. */
        mpfr_set_si(x, sign * 20000, MPFR_RNDN);
        composed(x, 113, SIGMOID);
        composed(x, 113, SOFTPLUS);
        composed(x, 113, LOG_SIGMOID);
        mpfr_set_si_2exp(x, sign, sign < 0 ? -113 : -112, MPFR_RNDN);
        composed(x, 113, SIGMOID);
        mpfr_set_ui_2exp(x, 1, -1, MPFR_RNDN);
        if (sign < 0) mpfr_nextbelow(x);
        else mpfr_nextabove(x);
        composed(x, 113, LOGIT);
    }
    mpfr_set_ui_2exp(x, 1, -20000, MPFR_RNDN);
    composed(x, 113, LOGIT);
#if MPFR_VERSION >= MPFR_VERSION_NUM(4, 2, 0)
    /* Tiny arguments, shifted powers and their immediate neighbours. */
    for (int sign = -1; sign <= 1; sign += 2) {
        mpfr_set_si_2exp(x, sign, -5000, MPFR_RNDN);
        composed(x, 113, COSM1);
        composed(x, 113, COSPI_M1);
        mpfr_set_si_2exp(x, sign, -20000, MPFR_RNDN);
        composed(x, 113, EXPREL);
        composed(x, 113, EXPM1MX);
        composed(x, 113, LOG1PMX);
        emit("exp2m1", mpfr_exp2m1, x, 113);
        emit("exp10m1", mpfr_exp10m1, x, 113);
        emit("log2p1", mpfr_log2p1, x, 113);
        emit("log10p1", mpfr_log10p1, x, 113);
    }
    for (int k = 1; k <= 80; ++k) {
        mpfr_set_si(x, k, MPFR_RNDN);
        emit("exp2m1", mpfr_exp2m1, x, 24);
        emit("exp10m1", mpfr_exp10m1, x, 53);
        mpfr_set_ui_2exp(x, 1, -k, MPFR_RNDN);
        mpfr_sub_ui(x, x, 1, MPFR_RNDN);
        emit("log2p1", mpfr_log2p1, x, 5);
        mpfr_nextbelow(x);
        emit("log2p1", mpfr_log2p1, x, 5);
        mpfr_ui_pow_ui(x, 10, (unsigned long)k, MPFR_RNDN);
        mpfr_sub_ui(x, x, 1, MPFR_RNDN);
        emit("log10p1", mpfr_log10p1, x, 5);
        mpfr_nextabove(x);
        emit("log10p1", mpfr_log10p1, x, 5);
    }
#endif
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
    for (int k = -5; k <= 5; ++k) {
        mpfr_set_si_2exp(x, k, -1, MPFR_RNDN);
        cases(x, 24);
        mpfr_set_ui_2exp(epsilon, 1, -250, MPFR_RNDN);
        mpfr_add(x, x, epsilon, MPFR_RNDN);
        cases(x, 113);
    }
    mpfr_set_ui(x, 1, MPFR_RNDN);
    cases(x, 1);
    static const mpfr_prec_t large[] = {1536, 4096, 8192, 9216, 16384, 32768};
    for (size_t i = 0; i < sizeof bits / sizeof bits[0]; ++i) constants(bits[i]);
    for (size_t i = 0; i < sizeof large / sizeof large[0]; ++i) {
        constants(large[i]);
        mpfr_urandomb(x, rng);
        mpfr_add_ui(x, x, 3, MPFR_RNDN);
        cases(x, large[i]);
        mpfr_set_d(x, 0.7123, MPFR_RNDN);
        emit("ln", mpfr_log, x, large[i]);
        mpfr_set_ui_2exp(epsilon, 1, -250, MPFR_RNDN);
        mpfr_ui_sub(x, 1, epsilon, MPFR_RNDN);
        emit("ln", mpfr_log, x, large[i]);
    }
    for (unsigned long i = 0; i < n; ++i) {
        mpfr_urandomb(x, rng);
        mpfr_mul_2si(x, x, (long)gmp_urandomm_ui(rng, 37) - 29, MPFR_RNDN);
        if (i % 3 == 0) mpfr_neg(x, x, MPFR_RNDN);
        cases(x, bits[i % (sizeof bits / sizeof bits[0])]);
    }
    /* Use a separate stream so arithmetic draws do not change the
     * elementary cases associated with an existing seed. */
    gmp_randseed_ui(rng, seed ^ 0x4d504652ul);
    mpfr_t b, c;
    mpfr_init2(b, 83);
    mpfr_init2(c, 405);
    for (unsigned long i = 0; i < n; ++i) {
        mpfr_prec_t p = bits[i % (sizeof bits / sizeof bits[0])];
        mpfr_set_prec(x, bits[(i + 3) % (sizeof bits / sizeof bits[0])]);
        mpfr_urandomb(x, rng);
        mpfr_urandomb(b, rng);
        if (i % 2) mpfr_neg(x, x, MPFR_RNDN);
        if (i % 3) mpfr_neg(b, b, MPFR_RNDN);
        mpfr_mul_2si(x, x, (long)gmp_urandomm_ui(rng, 257) - 128, MPFR_RNDN);
        if (i % 4 == 0) {
            mpfr_mul(c, x, b, MPFR_RNDN);
            mpfr_neg(c, c, MPFR_RNDN);
        } else {
            mpfr_urandomb(c, rng);
            mpfr_mul_2si(c, c, i % 4 == 1 ? 1024 : -1024, MPFR_RNDN);
        }
        arithmetic(x, b, c, p);
        if (!mpfr_zero_p(x)) {
            mpfr_abs(c, x, MPFR_RNDN);
            power(c, b, p);
            mpfr_set_si(c, (long)(i % 79) - 39, MPFR_RNDN);
            power(x, c, p);
        }
        if (i % 16 == 0 && !mpfr_zero_p(x)) {
            /* Stress reciprocal windows crossing limb boundaries. */
            mpfr_mul_2si(x, x, 271 + (long)(i % 3601), MPFR_RNDN);
            cases(x, p);
        }
    }
    mpfr_clears(b, c, (mpfr_ptr)0);
    mpfr_set_prec(x, 321);
    special_cases(x, epsilon);
    high_precision_special_cases(x,epsilon);
    for (int k = 2; k <= 64; ++k) {
        mpfr_set_ui(x, k, MPFR_RNDN);
        emit("zeta", mpfr_zeta, x, 113);
    }
    mpfr_set_ui_2exp(x, 37, -5, MPFR_RNDN);
    emit("zeta", mpfr_zeta, x, 1024);
    emit("zeta", mpfr_zeta, x, 2048);
    mpfr_set_ui_2exp(epsilon, 1, -300, MPFR_RNDN);
    mpfr_add_ui(x, epsilon, 1, MPFR_RNDN);
    mpfr_set_ui_2exp(epsilon, 1, 300, MPFR_RNDN);
    power(x, epsilon, 256);
    mpfr_set_ui(x, 81, MPFR_RNDN);
    mpfr_set_ui_2exp(epsilon, 3, -2, MPFR_RNDN);
    power(x, epsilon, 4);
    mpfr_clears(x, epsilon, (mpfr_ptr)0);
    gmp_randseed_ui(rng, seed ^ 0x414c4947ul);
    aligned(rng);
    gmp_randclear(rng);
    mpfr_free_cache();
    return fflush(stdout) != 0;
}
