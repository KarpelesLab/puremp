/*
 * puremp.h — C ABI for the `puremp` arbitrary-precision arithmetic library.
 *
 * These declarations mirror the `#[unsafe(no_mangle)] extern "C"` entry points
 * in `src/ffi.rs`, built when the crate is compiled with the `ffi` feature:
 *
 *     cargo rustc --lib --release --features ffi --crate-type staticlib
 *     cargo rustc --lib --release --features ffi --crate-type cdylib
 *
 * Conventions:
 *   - `PurempInt` is an opaque, heap-allocated arbitrary-precision signed
 *     integer. Every constructor returns a handle the caller must release with
 *     `puremp_int_free`.
 *   - Fallible calls return NULL (pointer results) or a documented sentinel.
 *   - Strings returned by the library must be released with
 *     `puremp_string_free`.
 *   - Passing NULL where a handle is expected yields NULL / a sentinel rather
 *     than crashing; every call catches Rust panics at the boundary.
 *
 * Handles other than random streams are immutable. Never free a borrowed
 * handle or a static string.
 * The caller must bound input lengths, output digits, precision, scale and
 * exponents to fit available memory. Allocation failure can abort the process.
 *
 * This library is MIT-licensed. See LICENSE.
 */
#ifndef PUREMP_H
#define PUREMP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque arbitrary-precision signed integer. */
typedef struct PurempInt PurempInt;

/* Library version as a static NUL-terminated string (do not free). */
const char *puremp_version(void);

/* --- construction --- */

/* From a signed 64-bit value. */
PurempInt *puremp_int_from_i64(int64_t v);

/* Parse a decimal integer (optional leading '+'/'-'). NULL on error. */
PurempInt *puremp_int_from_str(const char *s);

/* Release an integer handle. NULL is ignored. */
void puremp_int_free(PurempInt *h);

/* --- arithmetic (each returns a fresh handle, NULL on a NULL argument) --- */

PurempInt *puremp_int_add(const PurempInt *a, const PurempInt *b);
PurempInt *puremp_int_sub(const PurempInt *a, const PurempInt *b);
PurempInt *puremp_int_mul(const PurempInt *a, const PurempInt *b);
/* Exponents above UINT32_MAX require base 0, 1, or -1. */
PurempInt *puremp_int_pow(const PurempInt *base, uint64_t exp);
PurempInt *puremp_int_neg(const PurempInt *a);

/* Integer division truncates toward zero. NULL for a zero divisor. */
PurempInt *puremp_int_div(const PurempInt *a, const PurempInt *b);
PurempInt *puremp_int_rem(const PurempInt *a, const PurempInt *b);
PurempInt *puremp_int_gcd(const PurempInt *a, const PurempInt *b);
/* Floor square root. NULL for negative input. */
PurempInt *puremp_int_isqrt(const PurempInt *a);
/* NULL for negative exponents or a zero modulus. */
PurempInt *puremp_int_modpow(const PurempInt *a, const PurempInt *e, const PurempInt *m);

/* --- inspection --- */

/* Compare: -1, 0, 1; returns -2 if either argument is NULL. */
int puremp_int_cmp(const PurempInt *a, const PurempInt *b);

/* Sign: -1, 0, 1; returns -2 if the argument is NULL. */
int puremp_int_sign(const PurempInt *a);

/* Decimal string (caller frees with puremp_string_free). NULL on error. */
char *puremp_int_to_string(const PurempInt *a);

/* Release a string returned by the library. NULL is ignored. */
void puremp_string_free(char *s);

/* --- Rational: opaque exact fraction (always in lowest terms) --- */

typedef struct PurempRat PurempRat;

/* Build num/den from two integer handles (reduced). NULL if den is zero. */
PurempRat *puremp_rat_new(const PurempInt *num, const PurempInt *den);

/* Parse "3", "-3/4", "1.5" or "1.5e-7". Decimal exponents have
 * magnitude at most 65536. NULL on error. */
PurempRat *puremp_rat_from_str(const char *s);

/* Exact binary64 input (NULL for nonfinite), nearest-even output (NaN on NULL). */
PurempRat *puremp_rat_from_double(double x);
double puremp_rat_to_double(const PurempRat *a);

/* Release a rational handle. NULL is ignored. */
void puremp_rat_free(PurempRat *h);

/* Arithmetic (each returns a fresh handle, NULL on a NULL argument). */
PurempRat *puremp_rat_add(const PurempRat *a, const PurempRat *b);
PurempRat *puremp_rat_sub(const PurempRat *a, const PurempRat *b);
PurempRat *puremp_rat_mul(const PurempRat *a, const PurempRat *b);
PurempRat *puremp_rat_div(const PurempRat *a, const PurempRat *b); /* NULL if b==0 */

PurempRat *puremp_rat_square(const PurempRat *a);
PurempRat *puremp_rat_recip(const PurempRat *a); /* NULL for zero */
/* Returns NULL for a negative power of zero or if any input or result
 * component exceeds UINT32_MAX bits. The zeroth power is one. */
PurempRat *puremp_rat_pow(const PurempRat *a, int32_t exponent);

/* Reduced components and integer rounding. Each result is an independent
 * handle owned by the caller. Release it with puremp_int_free. */
PurempInt *puremp_rat_numerator(const PurempRat *a);
PurempInt *puremp_rat_denominator(const PurempRat *a);
PurempInt *puremp_rat_floor(const PurempRat *a);
PurempInt *puremp_rat_ceil(const PurempRat *a);
PurempInt *puremp_rat_trunc(const PurempRat *a); /* toward zero */
PurempInt *puremp_rat_round(const PurempRat *a); /* nearest, ties to even */

/* Compare: -1, 0, 1; returns -2 if either argument is NULL. */
int puremp_rat_cmp(const PurempRat *a, const PurempRat *b);

/* "n" or "n/d" string (caller frees with puremp_string_free). NULL on error. */
char *puremp_rat_to_string(const PurempRat *r);

/* --- Float: opaque arbitrary-precision binary float --- */

typedef struct PurempFloat PurempFloat;

/*
 * The ABI caps precision at UINT32_MAX bits. Checked functions can impose
 * tighter working limits and return NULL for an invalid rounding code.
 * Rounding modes for the float operations:
 *   0 = to nearest (ties to even), 1 = toward zero, 2 = toward +inf,
 *   3 = toward -inf, 4 = away from zero. Use only these five codes.
 */

/* Construct from a C double / from an integer handle (rounded to `precision`). */
PurempFloat *puremp_float_from_double(double x, uint64_t precision);
PurempFloat *puremp_float_from_int(const PurempInt *n, uint64_t precision, int rounding);

PurempFloat *puremp_float_from_rat(const PurempRat *a, uint64_t precision, int rounding);
/* Precision in bits, or zero for NULL. */
uint64_t puremp_float_precision(const PurempFloat *a);
/* -1, 0, 1 or -2 for unordered (NaN) or NULL. */
int puremp_float_cmp(const PurempFloat *a, const PurempFloat *b);

/* Scalar numerical solvers. Callback arguments are borrowed only during
 * the call. Return a NEW float handle (ownership passes to the solver)
 * or NULL to abort. The state is NULL for quadrature. Never unwind or
 * longjmp across the ABI. The solver retains no inputs after returning. */
PurempFloat *puremp_float_clone(const PurempFloat *x);
typedef struct PurempEstimate PurempEstimate;
typedef PurempFloat *(*PurempCallback)(const PurempFloat *t, const PurempFloat *state, void *context);
enum { PUREMP_INTEGRATE = 0, PUREMP_DOPRI5 = 1, PUREMP_SDIRK2 = 2, PUREMP_BDF2 = 3 };
/* For ODEs provide an initial value. For implicit methods (2 and 3)
 * supply the derivative of f with respect to state as jacobian.
 * Returns a new estimate or NULL on any error. */
PurempEstimate *puremp_solve_scalar(int method, PurempCallback f, PurempCallback jacobian,
    void *context, const PurempFloat *a, const PurempFloat *b, const PurempFloat *initial,
    uint64_t precision, const PurempFloat *tolerance, size_t max_evaluations);
/* Each float accessor returns a new owned handle. The error is estimated. */
PurempFloat *puremp_estimate_value(const PurempEstimate *e);
PurempFloat *puremp_estimate_error(const PurempEstimate *e);
size_t puremp_estimate_evaluations(const PurempEstimate *e);
void puremp_estimate_free(PurempEstimate *e);

/* Pi rounded to `precision` bits. */
PurempFloat *puremp_float_pi(uint64_t precision, int rounding);

/* Truncated, certified prefixes include the leading 3. Supports 0..2^24
 * fractional places. Release the returned string with puremp_string_free. */
char *puremp_float_pi_digits(uint32_t places);
char *puremp_float_pi_hex_digits(uint32_t places);
/* Zero-based fractional hexadecimal digits. Nonempty requests support
 * offsets through 2^26 and up to 4096 digits. Returns an owned string. */
char *puremp_float_pi_hex_block(uint64_t offset, uint32_t count);

/* Closest fraction with positive denominator at most max_denominator
 * (1..4096 bits). Use a constant name accepted by puremp_float_eval.
 * Each optional, distinct output receives an owned rational bound on
 * constant minus fraction. On error returns NULL and leaves outputs
 * unchanged. Release all returned handles with puremp_rat_free. */
PurempRat *puremp_best_pi(const PurempInt *max_denominator);
PurempRat *puremp_best_rational(const char *name, const PurempInt *max_denominator,
    PurempRat **error_lower, PurempRat **error_upper);

/* Exactly test a[0]*pi/4 + sum(a[i+1]*atan(1/n[i])) == 0. Supply
 * count <= 4096 denominators >= 2 and count+1 coefficients.
 * Returns 1 for true, 0 for false, -1 for invalid input or resource limits. */
int puremp_verify_machin(const int64_t *denominators, size_t count,
    const int64_t *coefficients, size_t num_coefficients);

/* Release a float handle. NULL is ignored. */
void puremp_float_free(PurempFloat *h);

/* Arithmetic at `precision` bits (each returns a fresh handle, NULL on NULL). */
PurempFloat *puremp_float_add(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_sub(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_mul(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_div(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_sqrt(const PurempFloat *a, uint64_t precision, int rounding);

/* ln, exp, sin, cos and tan return NULL on exponent overflow or when rounding
 * cannot be certified within precision + 65536 working bits (at most 2^30 - 1).
 * IEEE special results remain handles, including ln(0) = -inf and ln(x < 0) = NaN. */
PurempFloat *puremp_float_ln(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_exp(const PurempFloat *a, uint64_t precision, int rounding);
/* Evaluate an ASCII expression with rounding at each literal and operation.
 * Accepts decimal numbers, parentheses, + - * / ^, constants such as pi and
 * mathematical functions such as sqrt and sin. A malformed expression, domain
 * error, input over 16384 bytes or precision outside 1..65536 returns NULL. */
PurempFloat *puremp_float_eval(const char *expression, uint64_t precision, int rounding);

/* Trigonometric arguments in radians. */
PurempFloat *puremp_float_sin(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cos(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_tan(const PurempFloat *a, uint64_t precision, int rounding);

/* Checked functions require finite inputs, a precision of 1 to 2^30-1
 * bits, and a rounding code from 0 through 4. Domain, exponent or working
 * precision errors return NULL. Angles are in radians except sinpi/cospi.
 * atan2(y,x) takes the ordinate first. fma(a,b,c) computes a*b+c.
 * rootn requires n > 0. */
PurempFloat *puremp_float_checked_round(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_sqrt(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_ln(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_exp(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_sin(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_cos(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_tan(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cbrt(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_recip_sqrt(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log10(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_exp10(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_add(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_sub(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_mul(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_checked_div(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_agm(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_rootn(const PurempFloat *a, uint32_t n, uint64_t precision, int rounding);
/* Exact exponents n and n/d. Require d > 0 and an odd reduced denominator
 * for negative bases. Zero to power zero is one. Negative powers exclude zero. */
PurempFloat *puremp_float_powi(const PurempFloat *a, int64_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_pow_ratio(const PurempFloat *a, int64_t n, uint32_t d, uint64_t precision, int rounding);

/* Checked scalar functions. Angles ending in pi are in half turns.
 * x is the evaluation point for hypergeometric functions and polynomials.
 * Hermite uses the physicists' normalization. */
PurempFloat *puremp_float_log1mexp(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_erfcx(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_atanpi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_acospi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_asinpi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_tanpi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_dawson(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_erfi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_logaddexp(const PurempFloat *x, const PurempFloat *other, uint64_t precision, int rounding);
PurempFloat *puremp_float_logsubexp(const PurempFloat *x, const PurempFloat *other, uint64_t precision, int rounding);
PurempFloat *puremp_float_remainder(const PurempFloat *x, const PurempFloat *other, uint64_t precision, int rounding);
PurempFloat *puremp_float_fmod(const PurempFloat *x, const PurempFloat *other, uint64_t precision, int rounding);
PurempFloat *puremp_float_atan2pi(const PurempFloat *y, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_hypergeometric_0f1(const PurempFloat *x, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_hypergeometric_1f1(const PurempFloat *x, const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_hypergeometric_2f1(const PurempFloat *x, const PurempFloat *a, const PurempFloat *b, const PurempFloat *c, uint64_t precision, int rounding);
/* Generalized pFq allows up to 64 borrowed handles in each parameter list.
 * An empty list may be NULL. Nonpositive integer lower parameters are poles.
 * 2F1 includes the continuation for x < 1 and convergent values at x = 1. */
PurempFloat *puremp_float_hypergeometric_pfq(const PurempFloat *x,
    const PurempFloat *const *upper, size_t n_upper,
    const PurempFloat *const *lower, size_t n_lower,
    uint64_t precision, int rounding);
PurempFloat *puremp_float_legendre(const PurempFloat *x, uint32_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_laguerre(const PurempFloat *x, uint32_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_hermite(const PurempFloat *x, uint32_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_chebyshev_t(const PurempFloat *x, uint32_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_chebyshev_u(const PurempFloat *x, uint32_t n, uint64_t precision, int rounding);

/* On success the return value and any handle written to an output pointer
 * are independently owned. Supply non-NULL writable output locations.
 * Failure returns NULL and leaves the output location unchanged.
 * frexp returns the fraction and writes an owned integer exponent. */
PurempFloat *puremp_float_frexp(const PurempFloat *a, PurempInt **exponent);
PurempFloat *puremp_float_ldexp(const PurempFloat *a, const PurempInt *shift);
/* Return sine, writing cosine to *cosine. */
PurempFloat *puremp_float_sin_cospi(const PurempFloat *a, uint64_t precision, int rounding, PurempFloat **cosine);
/* Return hyperbolic sine, writing hyperbolic cosine to *cosine. */
PurempFloat *puremp_float_sinh_cosh(const PurempFloat *a, uint64_t precision, int rounding, PurempFloat **cosine);
/* For positive x return Si (Shi) and write Ci (Chi) to *cosine. */
PurempFloat *puremp_float_si_ci(const PurempFloat *x, uint64_t precision, int rounding, PurempFloat **cosine);
PurempFloat *puremp_float_shi_chi(const PurempFloat *x, uint64_t precision, int rounding, PurempFloat **cosine);
/* Return IEEE remainder and write the signed low 31 bits of the quotient. */
PurempFloat *puremp_float_remquo(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding, int32_t *quotient);

/* Round the exact sum or dot product once. Each borrowed array has len
 * live finite handles. For len == 0, NULL arrays are allowed and yield +0. */
PurempFloat *puremp_float_sum(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_float_dot(const PurempFloat *const *xs, const PurempFloat *const *ys, size_t len, uint64_t precision, int rounding);

PurempFloat *puremp_float_weighted_sum(const PurempFloat *const *xs, const PurempFloat *const *weights, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_float_norm(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
/* Single-rounding averages require a nonempty finite sample. */
PurempFloat *puremp_float_mean(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_float_mean_square(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_float_root_mean_square(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
/* Stable log(sum(exp(xs))). Requires a nonempty array of finite values. */
PurempFloat *puremp_float_logsumexp(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding);
/* Signed weighted sum S = sum(weights[i] * exp(xs[i])). Return -1 or +1
 * and write an owned log(abs(S)) to *log_abs. For S == 0 return 0 and
 * write NULL. On error return -2 and leave the output unchanged. */
int puremp_float_signed_logsumexp(const PurempFloat *const *xs, const PurempFloat *const *weights, size_t len, uint64_t precision, int rounding, PurempFloat **log_abs);

/* Thread limits include the caller. 0 selects automatic scheduling, 1 forces
 * serial execution, higher limits require the parallel feature. Each function
 * has the input, rounding and ownership rules of its serial counterpart.
 * Inputs must stay immutable for the synchronous call. */
size_t puremp_parallel_threads(void);
PurempFloat *puremp_float_sum_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_dot_parallel(const PurempFloat *const *xs, const PurempFloat *const *ys, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_weighted_sum_parallel(const PurempFloat *const *xs, const PurempFloat *const *weights, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_norm_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_mean_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_mean_square_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_root_mean_square_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
PurempFloat *puremp_float_logsumexp_parallel(const PurempFloat *const *xs, size_t len, uint64_t precision, int rounding, size_t threads);
int puremp_float_signed_logsumexp_parallel(const PurempFloat *const *xs, const PurempFloat *const *weights, size_t len, uint64_t precision, int rounding, size_t threads, PurempFloat **log_abs);

PurempFloat *puremp_float_exp2(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_expm1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_exp2m1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_exp10m1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log2(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log1p(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log2p1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log10p1(const PurempFloat *a, uint64_t precision, int rounding);
/* (exp(x)-1)/x with value 1 at zero, exp(x)-1-x, log(1+x)-x for x > -1,
 * cos(x)-1 in radians, and cos(pi*x)-1 in half turns. */
PurempFloat *puremp_float_exprel(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_expm1mx(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log1pmx(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cosm1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cospi_m1(const PurempFloat *a, uint64_t precision, int rounding);
/* Logistic probability, ln(1+exp(x)), ln(sigmoid(x)) and log odds.
 * All require finite inputs. Logit also requires 0 < x < 1. */
PurempFloat *puremp_float_sigmoid(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_softplus(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_log_sigmoid(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_logit(const PurempFloat *a, uint64_t precision, int rounding);
/* Finite logits, target probability in [0,1]. GELU uses the Gaussian CDF. */
PurempFloat *puremp_float_sigmoid_derivative(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_silu(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_silu_derivative(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_gelu(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_gelu_derivative(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_binary_cross_entropy_with_logits(const PurempFloat *a,
    const PurempFloat *target, uint64_t precision, int rounding);
PurempFloat *puremp_float_sinpi(const PurempFloat *a, uint64_t precision, int rounding);
/* sinc(x) = sin(x)/x and sincpi(x) = sin(pi*x)/(pi*x). Both give 1 at zero. */
PurempFloat *puremp_float_sinc(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_sincpi(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cospi(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_asin(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_acos(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_atan(const PurempFloat *a, uint64_t precision, int rounding);
/* cosh(x)-1, sinh(x)/x, tanh(x)/x and asinh(x)/x.
 * All three ratios have value 1 at zero. */
PurempFloat *puremp_float_coshm1(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_sinhc(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_tanhc(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_asinhc(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_sinh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cosh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_tanh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_asinh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_acosh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_atanh(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_erf(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_erfc(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hypot(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_atan2(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_pow(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_fma(const PurempFloat *a, const PurempFloat *b, const PurempFloat *c, uint64_t precision, int rounding);
/* Finite inputs, one final rounding. lerp permits extrapolation.
 * sqrt_ratio computes sqrt(a/b) before rounding the ratio. */
PurempFloat *puremp_float_lerp(const PurempFloat *a, const PurempFloat *b, const PurempFloat *t, uint64_t precision, int rounding);
/* Return the sum and write the difference on success. Both are owned.
 * On error return NULL and leave *difference unchanged. */
PurempFloat *puremp_float_add_sub(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding, PurempFloat **difference);
PurempFloat *puremp_float_midpoint(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_sqrt_ratio(const PurempFloat *a, const PurempFloat *b, uint64_t precision, int rounding);
PurempFloat *puremp_float_sqrt_rational(const PurempRat *x, uint64_t precision, int rounding);

PurempFloat *puremp_float_gamma(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_ln_gamma(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_zeta(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_e(uint64_t precision, int rounding);
PurempFloat *puremp_float_ln2(uint64_t precision, int rounding);
PurempFloat *puremp_float_euler_gamma(uint64_t precision, int rounding);
PurempFloat *puremp_float_catalan(uint64_t precision, int rounding);
PurempFloat *puremp_float_pi_machin(uint64_t precision, int rounding);
PurempFloat *puremp_float_pi_chudnovsky(uint64_t precision, int rounding);
PurempFloat *puremp_float_tau(uint64_t precision, int rounding);
PurempFloat *puremp_float_sqrt_pi(uint64_t precision, int rounding);
PurempFloat *puremp_float_inv_pi(uint64_t precision, int rounding);
PurempFloat *puremp_float_golden_ratio(uint64_t precision, int rounding);
PurempFloat *puremp_float_apery(uint64_t precision, int rounding);
PurempFloat *puremp_float_glaisher(uint64_t precision, int rounding);
PurempFloat *puremp_float_khinchin(uint64_t precision, int rounding);

/* Positive shapes and probability q in [0,1]. Inverses solve for x.
 * P_inv(a,1) and Q_inv(a,0) return +infinity. Invalid inputs return NULL. */
PurempFloat *puremp_float_gamma_p_inv(const PurempFloat *a, const PurempFloat *q, uint64_t precision, int rounding);
PurempFloat *puremp_float_gamma_q_inv(const PurempFloat *a, const PurempFloat *q, uint64_t precision, int rounding);
PurempFloat *puremp_float_regularized_beta_inv(const PurempFloat *a, const PurempFloat *b, const PurempFloat *q, uint64_t precision, int rounding);
PurempFloat *puremp_float_regularized_beta_complement_inv(const PurempFloat *a, const PurempFloat *b, const PurempFloat *q, uint64_t precision, int rounding);

/* Real W branches 0 and -1, real Ei, E1(x) for x > 0, and Fresnel
 * integrals of cos(pi*t*t/2) or sin(pi*t*t/2) from zero to x. */
PurempFloat *puremp_float_lambert_w(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_lambert_wm1(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_ei(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_e1(const PurempFloat *x, uint64_t precision, int rounding);
/* Ci and Chi require x > 0. Cin is even and defined at zero. */
PurempFloat *puremp_float_si(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_ci(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_cin(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_shi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_chi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_fresnel_c(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_fresnel_s(const PurempFloat *x, uint64_t precision, int rounding);

/* Elliptic parameter m = k^2. Legendre integrals take m < 1, n < 1 and
 * amplitude phi in radians. At m = 1, both forms of E are defined, and
 * F and incomplete Pi require |phi| < pi/2. Jacobi sn, cn, dn take m in [0,1]. */
PurempFloat *puremp_float_elliptic_k(const PurempFloat *m, uint64_t precision, int rounding);
PurempFloat *puremp_float_elliptic_e(const PurempFloat *m, uint64_t precision, int rounding);
PurempFloat *puremp_float_elliptic_pi(const PurempFloat *m, const PurempFloat *n, uint64_t precision, int rounding);
PurempFloat *puremp_float_elliptic_f(const PurempFloat *m, const PurempFloat *phi, uint64_t precision, int rounding);
PurempFloat *puremp_float_incomplete_elliptic_e(const PurempFloat *m, const PurempFloat *phi, uint64_t precision, int rounding);
PurempFloat *puremp_float_incomplete_elliptic_pi(const PurempFloat *m, const PurempFloat *n, const PurempFloat *phi, uint64_t precision, int rounding);
PurempFloat *puremp_float_jacobi_sn(const PurempFloat *m, const PurempFloat *u, uint64_t precision, int rounding);
PurempFloat *puremp_float_jacobi_cn(const PurempFloat *m, const PurempFloat *u, uint64_t precision, int rounding);
PurempFloat *puremp_float_jacobi_dn(const PurempFloat *m, const PurempFloat *u, uint64_t precision, int rounding);

/* Correctly rounded finite real functions. riemann_zeta includes negative
 * arguments. hurwitz_zeta(s,a) takes a > 0. Airy arguments have |x| <= 2^32.
 * Bessel orders have |n| <= 65536. J and Y allow |x| <= 2^1024, I and K
 * allow |x| <= 2^60. All four require n^2 <= 128 |x| when
 * |x| > 16384. Y and K require x > 0. Polylogarithms have |n| <= 256,
 * with real x <= 1 for positive order. Poles and unsupported working
 * ranges return NULL. */
PurempFloat *puremp_float_riemann_zeta(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_digamma(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_airy_ai(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_airy_bi(const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta(const PurempFloat *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_bessel_j(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_bessel_i(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_bessel_y(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_bessel_k(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_polygamma(const PurempFloat *x, uint64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_polylog(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);

/* Spherical Bessel orders are at most 65536, with |x| <= 2^40.
 * y requires x != 0. k requires x > 0 and k_0(x) = pi exp(-x)/(2x).
 * Struve H and modified Struve L take |order| <= 65536, |x| <= 16384.
 * The origin is a pole for Struve orders below -1. */
PurempFloat *puremp_float_spherical_bessel_j(const PurempFloat *x, uint32_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_spherical_bessel_y(const PurempFloat *x, uint32_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_spherical_bessel_i(const PurempFloat *x, uint32_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_spherical_bessel_k(const PurempFloat *x, uint32_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_struve_h(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);
PurempFloat *puremp_float_struve_l(const PurempFloat *x, int64_t order, uint64_t precision, int rounding);

/* Directed, certified inverse error functions and incomplete gamma/beta
 * integrals. Gamma and beta shapes are strictly positive. */
PurempFloat *puremp_float_erf_inv_rounded(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_erfc_inv_rounded(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_gamma_p_rounded(const PurempFloat *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_gamma_q_rounded(const PurempFloat *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_lower_incomplete_gamma_rounded(const PurempFloat *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_upper_incomplete_gamma_rounded(const PurempFloat *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_regularized_beta_rounded(const PurempFloat *a, const PurempFloat *b, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_regularized_beta_complement_rounded(const PurempFloat *a, const PurempFloat *b, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_float_incomplete_beta_rounded(const PurempFloat *a, const PurempFloat *b, const PurempFloat *x, uint64_t precision, int rounding);

/* Short forms preserve the original signatures. Inverse errors use
 * nearest-even rounding. The gamma and beta forms are approximations. */
PurempFloat *puremp_float_erf_inv(const PurempFloat *a, uint64_t precision);
PurempFloat *puremp_float_erfc_inv(const PurempFloat *a, uint64_t precision);
PurempFloat *puremp_float_gamma_p(const PurempFloat *a, const PurempFloat *b, uint64_t precision);
PurempFloat *puremp_float_gamma_q(const PurempFloat *a, const PurempFloat *b, uint64_t precision);
PurempFloat *puremp_float_lower_incomplete_gamma(const PurempFloat *a, const PurempFloat *b, uint64_t precision);
PurempFloat *puremp_float_upper_incomplete_gamma(const PurempFloat *a, const PurempFloat *b, uint64_t precision);
PurempFloat *puremp_float_regularized_beta(const PurempFloat *a, const PurempFloat *b, const PurempFloat *c, uint64_t precision);
PurempFloat *puremp_float_regularized_beta_complement(const PurempFloat *a, const PurempFloat *b, const PurempFloat *c, uint64_t precision);
PurempFloat *puremp_float_incomplete_beta(const PurempFloat *a, const PurempFloat *b, const PurempFloat *c, uint64_t precision);

/* Convert to a C double (NaN if the handle is NULL). */
double puremp_float_to_double(const PurempFloat *a);

/* Fixed-point decimal string (caller frees with puremp_string_free). */
char *puremp_float_to_string(const PurempFloat *a, uint32_t frac_digits);

/* Exact encoding preserves precision, scale, special values and signed zero. */
char *puremp_float_to_exact_string(const PurempFloat *a);
PurempFloat *puremp_float_from_exact_string(const char *s);
char *puremp_float_to_shortest_string(const PurempFloat *a);

/* --- Decimal: exact signed coefficient times a power of ten --- */

typedef struct PurempDecimal PurempDecimal;

/* Invalid decimal rounding codes are rejected. */
enum PurempDecimalRounding {
    PUREMP_HALF_EVEN = 0,
    PUREMP_DOWN = 1,       /* toward zero */
    PUREMP_CEILING = 2,
    PUREMP_FLOOR = 3,
    PUREMP_UP = 4,         /* away from zero */
    PUREMP_HALF_UP = 5,    /* ties away from zero */
    PUREMP_HALF_DOWN = 6   /* ties toward zero */
};

PurempDecimal *puremp_decimal_from_str(const char *s);
void puremp_decimal_free(PurempDecimal *a);
/* Plain output requires |exponent| <= UINT32_MAX. Prefer scientific
 * notation for large scales. Release either string with puremp_string_free. */
char *puremp_decimal_to_string(const PurempDecimal *a);
char *puremp_decimal_to_scientific_string(const PurempDecimal *a);
int puremp_decimal_cmp(const PurempDecimal *a, const PurempDecimal *b); /* -2 on NULL */

/* Arithmetic returns a new handle, or NULL on domain, scale or input errors. */
PurempDecimal *puremp_decimal_add(const PurempDecimal *a, const PurempDecimal *b);
PurempDecimal *puremp_decimal_sub(const PurempDecimal *a, const PurempDecimal *b);
PurempDecimal *puremp_decimal_mul(const PurempDecimal *a, const PurempDecimal *b);
PurempDecimal *puremp_decimal_pow(const PurempDecimal *a, uint32_t exponent);
/* digits is a count of significant decimal digits. */
PurempDecimal *puremp_decimal_div(const PurempDecimal *a, const PurempDecimal *b, uint32_t digits, int rounding);
PurempDecimal *puremp_decimal_sqrt(const PurempDecimal *a, uint32_t digits, int rounding);
/* Round once to a multiple of 10^exponent. Use exponent -2 for hundredths. */
PurempDecimal *puremp_decimal_quantize(const PurempDecimal *a, int64_t exponent, int rounding);
PurempDecimal *puremp_decimal_div_quantized(const PurempDecimal *a, const PurempDecimal *b, int64_t exponent, int rounding);

/* Aggregate handles own copies of their components. All pointer results
 * are independently owned. Free each with its corresponding _free call.
 * Inputs remain owned by the caller. Invalid operations return NULL. */
typedef struct PurempComplex PurempComplex;
typedef struct PurempCVector PurempCVector;
typedef struct PurempFftPlan PurempFftPlan;
typedef struct PurempInterval PurempInterval;
typedef struct PurempIntervalList PurempIntervalList;
typedef struct PurempMatrix PurempMatrix;
typedef struct PurempFMatrix PurempFMatrix;

/* Exact root queries. Supply a single row of up to 129 rational coefficients,
 * constant first. The constructor checks a coefficient height budget. Indices
 * refer to distinct real roots in ascending order, starting at zero. Counts
 * return SIZE_MAX on error, predicates return -1. Precision is 1..4096. */
typedef struct PurempSturmSequence PurempSturmSequence;
PurempSturmSequence *puremp_sturm_sequence_new(const PurempMatrix *row);
void puremp_sturm_sequence_free(PurempSturmSequence *s);
size_t puremp_sturm_sequence_distinct_degree(const PurempSturmSequence *s);
size_t puremp_sturm_sequence_real_root_count(const PurempSturmSequence *s);
/* The two counts partition the distinct real roots into r <= x and r > x. */
size_t puremp_sturm_sequence_count_real_roots_at_most(const PurempSturmSequence *s, const PurempRat *x);
size_t puremp_sturm_sequence_count_real_roots_greater_than(const PurempSturmSequence *s, const PurempRat *x);
/* Count in (lo, hi]. The all-roots predicate uses [lo, hi] and fails for non-real roots. */
size_t puremp_sturm_sequence_count_real_roots_in(const PurempSturmSequence *s, const PurempRat *lo, const PurempRat *hi);
/* Sum sign(Q(r)) over distinct real roots r in (lo, hi]. Pass Q as a single
 * ascending rational row subject to the constructor and combined height
 * checks in docs/sturm_bindings.md. The error sentinel is INT32_MIN. */
int32_t puremp_sturm_sequence_tarski_query(const PurempSturmSequence *s, const PurempMatrix *q, const PurempRat *lo, const PurempRat *hi);
int puremp_sturm_sequence_has_all_roots_in(const PurempSturmSequence *s, const PurempRat *lo, const PurempRat *hi);
PurempMatrix *puremp_sturm_sequence_squarefree_part(const PurempSturmSequence *s);
/* One (lo, hi] interval per row, or a single selected row. */
PurempMatrix *puremp_sturm_sequence_isolate_real_roots(const PurempSturmSequence *s);
PurempMatrix *puremp_sturm_sequence_isolate_real_root(const PurempSturmSequence *s, size_t index);
PurempFMatrix *puremp_sturm_sequence_real_roots(const PurempSturmSequence *s, uint64_t precision, int rounding);
PurempFloat *puremp_sturm_sequence_real_root(const PurempSturmSequence *s, size_t index, uint64_t precision, int rounding);

/* Complex and interval components use less than 2^30 bits and normalized
 * binary exponents with magnitude below 2^59. Complex components must be
 * finite. Arithmetic on components uses nearest-even rounding. */
PurempComplex *puremp_complex_new(const PurempFloat *re, const PurempFloat *im);
void puremp_complex_free(PurempComplex *a);
PurempFloat *puremp_complex_real(const PurempComplex *a);
PurempFloat *puremp_complex_imag(const PurempComplex *a);
PurempFloat *puremp_complex_abs(const PurempComplex *a);
PurempComplex *puremp_complex_conj(const PurempComplex *a);
PurempComplex *puremp_complex_sqrt(const PurempComplex *a);
PurempComplex *puremp_complex_add(const PurempComplex *a, const PurempComplex *b);
PurempComplex *puremp_complex_sub(const PurempComplex *a, const PurempComplex *b);
PurempComplex *puremp_complex_mul(const PurempComplex *a, const PurempComplex *b);
PurempComplex *puremp_complex_div(const PurempComplex *a, const PurempComplex *b);
/* Larger of the component precisions, or zero for a null handle. */
uint64_t puremp_complex_precision(const PurempComplex *a);
/* Each exact component rounds once at the specified precision.
 * Arrays contain len borrowed handles. A null array is valid at len = 0.
 * The dot product is bilinear. The inner product conjugates xs. */
PurempComplex *puremp_complex_mul_rounded(const PurempComplex *a, const PurempComplex *b, uint64_t precision, int rounding);
PurempComplex *puremp_complex_div_rounded(const PurempComplex *a, const PurempComplex *b, uint64_t precision, int rounding);
PurempComplex *puremp_complex_fma(const PurempComplex *a, const PurempComplex *b, const PurempComplex *c, uint64_t precision, int rounding);
PurempComplex *puremp_complex_sum(const PurempComplex *const *xs, size_t len, uint64_t precision, int rounding);
PurempComplex *puremp_complex_dot(const PurempComplex *const *xs, const PurempComplex *const *ys, size_t len, uint64_t precision, int rounding);
PurempComplex *puremp_complex_inner_product(const PurempComplex *const *xs, const PurempComplex *const *ys, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_complex_norm(const PurempComplex *const *xs, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_complex_squared_norm(const PurempComplex *const *xs, size_t len, uint64_t precision, int rounding);

/* --- Fourier transforms and signal processing ---
 * Real inputs are rows, columns or empty matrices. Real results are
 * columns. Complex vectors own their entries. Accessors return copies.
 * Lengths use SIZE_MAX on a null handle, precisions use zero.
 * Transforms use nearest rounding with guard bits and are approximate.
 * Bound transform lengths and precision to the available memory. */
PurempCVector *puremp_cvector_new(const PurempComplex *const *data, size_t len);
void puremp_cvector_free(PurempCVector *v);
size_t puremp_cvector_len(const PurempCVector *v);
uint64_t puremp_cvector_precision(const PurempCVector *v);
PurempComplex *puremp_cvector_get(const PurempCVector *v, size_t index);

PurempFftPlan *puremp_fft_plan_new(size_t len, uint64_t precision);
void puremp_fft_plan_free(PurempFftPlan *plan);
size_t puremp_fft_plan_len(const PurempFftPlan *plan);
uint64_t puremp_fft_plan_precision(const PurempFftPlan *plan);
PurempCVector *puremp_fft_plan_fft(const PurempFftPlan *plan, const PurempCVector *x);
PurempCVector *puremp_fft_plan_ifft(const PurempFftPlan *plan, const PurempCVector *x);
/* rfft returns floor(n/2) + 1 bins for n > 0. irfft uses the plan's
 * original signal length and requires real DC and Nyquist bins. */
PurempCVector *puremp_fft_plan_rfft(const PurempFftPlan *plan, const PurempFMatrix *x);
PurempFMatrix *puremp_fft_plan_irfft(const PurempFftPlan *plan, const PurempCVector *bins);
PurempFMatrix *puremp_fft_plan_hilbert_transform(const PurempFftPlan *plan, const PurempFMatrix *x);
PurempCVector *puremp_fft_plan_analytic_signal(const PurempFftPlan *plan, const PurempFMatrix *x);
PurempFMatrix *puremp_resample_real(const PurempFMatrix *x, size_t len, uint64_t precision);
PurempFMatrix *puremp_dct(const PurempFMatrix *x, uint64_t precision);
PurempFMatrix *puremp_idct(const PurempFMatrix *x, uint64_t precision);
PurempFMatrix *puremp_dst_i(const PurempFMatrix *x, uint64_t precision);
PurempFMatrix *puremp_idst_i(const PurempFMatrix *x, uint64_t precision);
PurempFMatrix *puremp_dst_ii(const PurempFMatrix *x, uint64_t precision);
PurempFMatrix *puremp_idst_ii(const PurempFMatrix *x, uint64_t precision);

/* Linear products include both edges. Cross-correlation conjugates the
 * second input and starts at lag 1 - len(y). Autocorrelation starts at 0. */
PurempCVector *puremp_convolve(const PurempCVector *x, const PurempCVector *y, uint64_t precision);
PurempCVector *puremp_correlate(const PurempCVector *x, const PurempCVector *y, uint64_t precision);
PurempCVector *puremp_autocorrelate(const PurempCVector *x, uint64_t precision);
PurempFMatrix *puremp_convolve_real(const PurempFMatrix *x, const PurempFMatrix *y, uint64_t precision);
PurempFMatrix *puremp_correlate_real(const PurempFMatrix *x, const PurempFMatrix *y, uint64_t precision);
PurempFMatrix *puremp_autocorrelate_real(const PurempFMatrix *x, uint64_t precision);

/* --- Exact Bernoulli and Euler values ---
 *
 * The Bernoulli convention is B_1 = -1/2. bernoulli_numbers returns an
 * owned one-row matrix of B_0 through B_n inclusive. Signed Euler numbers
 * start 1, 0, -1, 0, 5. The zeta functions return zeta(-n) or zeta(-n,a)
 * for positive rational a. power_sum returns 1^k + ... + end^k for end >= 0.
 *
 * Bernoulli indices may reach 2048. Other indices must be below 2048.
 * Polynomial work is limited to 262144 bits for degree times the larger
 * input component bit length. Euler polynomials use degree n+1 with one
 * extra input bit, Hurwitz uses n+1, and power sums use k+1 at end+1.
 */
PurempRat *puremp_rat_bernoulli(uint64_t n);
PurempMatrix *puremp_rat_bernoulli_numbers(uint64_t n);
PurempRat *puremp_rat_bernoulli_polynomial(const PurempRat *x, uint64_t n);
PurempRat *puremp_rat_euler_polynomial(const PurempRat *x, uint64_t n);
PurempInt *puremp_int_euler_number(uint64_t n);
PurempRat *puremp_rat_riemann_zeta_at_nonpositive(uint64_t n);
PurempRat *puremp_rat_hurwitz_zeta_at_nonpositive(const PurempRat *a, uint64_t n);
PurempInt *puremp_int_power_sum(const PurempInt *end, uint64_t k);

/* --- Dirichlet characters and L-functions ---
 *
 * Each constructor or transformation returns a fresh, owned handle.
 * Moduli range from 1 through 65536. The quadratic discriminant must be
 * nonzero, congruent to 0 or 1 modulo 4, and have magnitude at most 65536.
 * from_exponents copies a table of exactly modulus entries, indexed by
 * residues starting at 0. Use SIZE_MAX for zero, otherwise e < order for
 * exp(2*pi*i*e/order). It validates multiplicativity and reduces the order.
 */
typedef struct PurempCharacter PurempCharacter;
PurempCharacter *puremp_character_principal(size_t modulus);
PurempCharacter *puremp_character_quadratic(int64_t discriminant);
PurempCharacter *puremp_character_from_exponents(size_t modulus, size_t order, const size_t *table);
void puremp_character_free(PurempCharacter *c);

/* Modulus, order and conductor return zero on error. */
size_t puremp_character_modulus(const PurempCharacter *c);
size_t puremp_character_order(const PurempCharacter *c);
size_t puremp_character_conductor(const PurempCharacter *c);
/* Parity is 0 for even and 1 for odd. Predicates give 0 or 1.
 * These four accessors return -1 on error. */
int puremp_character_parity(const PurempCharacter *c);
int puremp_character_is_real(const PurempCharacter *c);
int puremp_character_is_principal(const PurempCharacter *c);
int puremp_character_is_primitive(const PurempCharacter *c);
/* Exponent in the reduced order, -1 for a zero value, -2 on error. */
int puremp_character_exponent(const PurempCharacter *c, size_t n);
/* Value at n, or -2 for a nonreal character or invalid handle. */
int puremp_character_real_value(const PurempCharacter *c, size_t n);

/* Induction requires a multiple of the original modulus. Multiplication
 * uses the least common multiple. The zeroth power is principal. */
PurempCharacter *puremp_character_primitive(const PurempCharacter *c);
PurempCharacter *puremp_character_conjugate(const PurempCharacter *c);
PurempCharacter *puremp_character_induce(const PurempCharacter *c, size_t modulus);
PurempCharacter *puremp_character_pow(const PurempCharacter *c, uint64_t n);
PurempCharacter *puremp_character_mul(const PurempCharacter *a, const PurempCharacter *b);

/* Sum over 1 through a nonnegative endpoint. The integer result requires a
 * real character. The coefficient row counts each nonzero value in increasing
 * exponent order and includes complete periods even when they cancel. */
PurempInt *puremp_character_summatory(const PurempCharacter *c, const PurempInt *end);
PurempMatrix *puremp_character_summatory_coefficients(const PurempCharacter *c, const PurempInt *end);

/* Weight each summand above by n^k for k <= 512. The scalar requires
 * a real character. The row contains one integer per root in the same
 * exponent order. Domain and resource errors return NULL. */
PurempInt *puremp_character_power_sum(const PurempCharacter *c, const PurempInt *end, uint64_t k);
PurempMatrix *puremp_character_power_sum_coefficients(const PurempCharacter *c, const PurempInt *end, uint64_t k);

/* Exact L(-n,chi) for a real character, with n <= 512. */
PurempRat *puremp_character_l_at_nonpositive(const PurempCharacter *c, uint64_t n);
/* Each coefficient vector is an owned one-row rational matrix, indexed by
 * increasing powers of the root of unity starting at exponent zero. For
 * L(-n,chi) its width is the order of chi. For a Jacobi sum the characters
 * must have equal moduli and the width is the LCM of their orders. */
PurempMatrix *puremp_character_l_at_nonpositive_coefficients(const PurempCharacter *c, uint64_t n);
PurempMatrix *puremp_character_jacobi_sum_coefficients(const PurempCharacter *a, const PurempCharacter *b);

PurempCharacter *puremp_character_local_component(const PurempCharacter *c, size_t p);
PurempRat *puremp_character_l_residue(const PurempCharacter *c);

/* All rounded functions below take precision > 0 in bits and rounding
 * code 0 through 4. Components are rounded independently. Poles, domain
 * errors and unresolved rounding at the work limit give NULL. */
PurempComplex *puremp_character_value(const PurempCharacter *c, size_t n, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_summatory(const PurempCharacter *c, const PurempInt *end, uint64_t precision, int rounding);
PurempFloat *puremp_character_l(const PurempCharacter *c, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
/* Subtract the residue divided by (s-1), including the removable value at one.
 * The Euler-Kronecker constant is the finite part divided by the residue
 * and requires a principal character. Laurent matrices contain the regular
 * coefficients c_0,...,c_n as columns, excluding the residue. Real results
 * have one row. Complex results have real and imaginary rows. */
PurempFloat *puremp_character_l_finite_part(const PurempCharacter *c, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l_finite_part(const PurempCharacter *c, uint64_t precision, int rounding);
PurempFloat *puremp_character_euler_kronecker(const PurempCharacter *c, uint64_t precision, int rounding);
PurempFMatrix *puremp_character_l_laurent(const PurempCharacter *c, size_t n, uint64_t precision, int rounding);
PurempFMatrix *puremp_character_complex_l_laurent(const PurempCharacter *c, size_t n, uint64_t precision, int rounding);
PurempFloat *puremp_character_l_regularized(const PurempCharacter *c, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l_regularized(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
PurempFloat *puremp_character_l_regularized_derivative(const PurempCharacter *c, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l_regularized_derivative(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
/* The first derivative is taken with respect to s. */
PurempFloat *puremp_character_l_derivative(const PurempCharacter *c, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l_derivative(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
/* L'(s,chi)/L(s,chi). Poles and zeros return NULL. */
PurempFloat *puremp_character_l_log_derivative(const PurempCharacter *c, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_complex_l_log_derivative(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
/* The completion multiplies L(s,chi) by (q/pi)^((s+a)/2) Gamma((s+a)/2)
 * using modulus q and parity a. */
PurempComplex *puremp_character_completed_l(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_character_completed_l_derivative(const PurempCharacter *c, const PurempComplex *s, uint64_t precision, int rounding);

/* The Gauss sum uses exp(2*pi*i*k*n/q), with k = 1 by default.
 * Root numbers require primitive characters. Jacobi sums require equal moduli. */
PurempComplex *puremp_character_gauss_sum(const PurempCharacter *c, uint64_t precision, int rounding);
PurempComplex *puremp_character_gauss_sum_at(const PurempCharacter *c, int64_t k, uint64_t precision, int rounding);
PurempComplex *puremp_character_root_number(const PurempCharacter *c, uint64_t precision, int rounding);
PurempComplex *puremp_character_jacobi_sum(const PurempCharacter *a, const PurempCharacter *b, uint64_t precision, int rounding);

/* Gamma_R(s) = pi^(-s/2) Gamma(s/2), Gamma_C(s) = 2 (2*pi)^(-s) Gamma(s).
 * Completed zeta is Gamma_R(s) zeta(s), with poles at zero and one. */
PurempComplex *puremp_complex_gamma_r(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_gamma_r_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_gamma_c(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_gamma_c_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_completed_zeta(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_completed_zeta_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_digamma(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_polygamma(const PurempComplex *s, uint64_t n, uint64_t precision, int rounding);

/* Dirichlet eta and beta. At s=1 these give log(2) and pi/4.
 * Derivatives are finite at 1 and tend to zero at positive infinity. */
PurempFloat *puremp_float_dirichlet_eta(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_dirichlet_eta_derivative(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_dirichlet_beta(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_dirichlet_beta_derivative(const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_dirichlet_eta(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_dirichlet_eta_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_dirichlet_beta(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_dirichlet_beta_derivative(const PurempComplex *s, uint64_t precision, int rounding);

/* Entire Riemann xi equals s*(s-1)/2 times completed zeta, with xi(0)
 * and xi(1) equal to 1/2. Riemann-Siegel theta is continuous from theta(0)=0.
 * Hardy Z(t) = exp(i*theta(t)) zeta(1/2+i*t) is real and even. */
PurempFloat *puremp_float_riemann_xi(const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_riemann_xi(const PurempComplex *s, uint64_t precision, int rounding);
/* The first derivative vanishes at 1/2 and is purely imaginary on Re(s)=1/2. */
PurempFloat *puremp_float_riemann_xi_derivative(const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_riemann_xi_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_riemann_siegel_theta(const PurempFloat *t, uint64_t precision, int rounding);
/* The derivative is even and requires |t| <= 2^30. Gram points solve
 * theta(t) = n*pi on [9, 2^30], for -1 <= n <= 3068616521 and 1 to 8160 bits. */
PurempFloat *puremp_float_riemann_siegel_theta_derivative(const PurempFloat *t, uint64_t precision, int rounding);
PurempFloat *puremp_float_gram_point(int64_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_hardy_z(const PurempFloat *t, uint64_t precision, int rounding);
PurempFloat *puremp_float_hardy_z_derivative(const PurempFloat *t, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_hardy_z_and_derivative(const PurempFloat *t, uint64_t precision, int rounding);
/* Critical-line methods require a primitive character and |t| <= 65536.
 * Paired evaluations return a single row [Z(t), Z'(t)]. */
PurempFloat *puremp_character_theta(const PurempCharacter *c, const PurempFloat *t, uint64_t precision, int rounding);
PurempFloat *puremp_character_theta_derivative(const PurempCharacter *c, const PurempFloat *t, uint64_t precision, int rounding);
PurempFloat *puremp_character_hardy_z(const PurempCharacter *c, const PurempFloat *t, uint64_t precision, int rounding);
PurempFloat *puremp_character_hardy_z_derivative(const PurempCharacter *c, const PurempFloat *t, uint64_t precision, int rounding);
PurempFMatrix *puremp_character_hardy_z_and_derivative(const PurempCharacter *c, const PurempFloat *t, uint64_t precision, int rounding);
/* Full-strip counts include multiplicities. A failed count returns SIZE_MAX.
 * Zeta counts positive heights through t (1 <= t <= 65536). Character counts
 * cover both endpoints of a signed interval. */
size_t puremp_float_zeta_zero_count(const PurempFloat *t, size_t budget);
size_t puremp_character_critical_strip_zero_count(const PurempCharacter *c, const PurempInterval *t, size_t budget);

/* The regularized functions subtract 1/(s-1) and continue through s=1.
 * Derivatives are first derivatives in s, after regularization when requested.
 * A Hurwitz shift a must be positive. The rational variants take a exactly. */
PurempComplex *puremp_complex_riemann_zeta(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta(const PurempComplex *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_zeta_regularized(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_zeta_derivative(const PurempFloat *s, uint64_t precision, int rounding);
/* zeta'(s)/zeta(s). Poles and zeros return NULL. */
PurempFloat *puremp_float_zeta_log_derivative(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_zeta_regularized_derivative(const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_rational(const PurempFloat *s, const PurempRat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_regularized(const PurempFloat *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_regularized_rational(const PurempFloat *s, const PurempRat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_derivative(const PurempFloat *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_derivative_rational(const PurempFloat *s, const PurempRat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_regularized_derivative(const PurempFloat *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_hurwitz_zeta_regularized_derivative_rational(const PurempFloat *s, const PurempRat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_zeta_regularized(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_zeta_derivative(const PurempComplex *s, uint64_t precision, int rounding);
/* zeta'(s)/zeta(s). Poles and zeros return NULL. */
PurempComplex *puremp_complex_zeta_log_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_zeta_regularized_derivative(const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_rational(const PurempComplex *s, const PurempRat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_regularized(const PurempComplex *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_regularized_rational(const PurempComplex *s, const PurempRat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_derivative(const PurempComplex *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_derivative_rational(const PurempComplex *s, const PurempRat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_regularized_derivative(const PurempComplex *s, const PurempFloat *a, uint64_t precision, int rounding);
PurempComplex *puremp_complex_hurwitz_zeta_regularized_derivative_rational(const PurempComplex *s, const PurempRat *a, uint64_t precision, int rounding);

/* Stieltjes constants use zeta(1+z,a) = 1/z + sum gamma_j(a)*(-z)^j/j!.
 * A missing offset means a = 1. Generalized constants require a positive
 * finite offset. Orders are 0 through 256. Each batch returns an owned
 * one-row floating matrix with entries at orders 0 through n inclusive. */
PurempFloat *puremp_float_stieltjes(uint64_t n, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_stieltjes_constants(uint64_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_generalized_stieltjes(const PurempFloat *a, uint64_t n, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_generalized_stieltjes_constants(const PurempFloat *a, uint64_t n, uint64_t precision, int rounding);
PurempFloat *puremp_float_generalized_stieltjes_rational(const PurempRat *a, uint64_t n, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_generalized_stieltjes_constants_rational(const PurempRat *a, uint64_t n, uint64_t precision, int rounding);

/* --- Periodic Dirichlet series F(s) = sum a(n) n^(-s) ---
 *
 * Supply a(1) through a(q) in a 1 by q rational matrix for real data,
 * or two rows of real and imaginary parts, with 1 <= q <= 65536.
 * The constructor copies the input and reduces to the least period.
 * A character must be real or quartic. The period accessor returns
 * zero on error and the real predicate returns -1 on error.
 */
typedef struct PurempPeriodicDirichletSeries PurempPeriodicDirichletSeries;
PurempPeriodicDirichletSeries *puremp_periodic_dirichlet_series_new(const PurempMatrix *m);
PurempPeriodicDirichletSeries *puremp_periodic_dirichlet_series_from_character(const PurempCharacter *c);
void puremp_periodic_dirichlet_series_free(PurempPeriodicDirichletSeries *f);
size_t puremp_periodic_dirichlet_series_period(const PurempPeriodicDirichletSeries *f);
int puremp_periodic_dirichlet_series_is_real(const PurempPeriodicDirichletSeries *f);

/* Each exact complex result occupies one column, real part first.
 * coefficients returns the shortest period. coefficient requires n >= 1.
 * residue returns the mean R. value_at_nonpositive gives F(-n), n <= 512. */
PurempMatrix *puremp_periodic_dirichlet_series_coefficient(const PurempPeriodicDirichletSeries *f, size_t n);
PurempMatrix *puremp_periodic_dirichlet_series_coefficients(const PurempPeriodicDirichletSeries *f);
/* Regular coefficients at one, in the same layout as puremp_character_l_laurent. */
PurempFMatrix *puremp_periodic_dirichlet_series_laurent(const PurempPeriodicDirichletSeries *f, size_t n, uint64_t precision, int rounding);
PurempFMatrix *puremp_periodic_dirichlet_series_complex_laurent(const PurempPeriodicDirichletSeries *f, size_t n, uint64_t precision, int rounding);
PurempMatrix *puremp_periodic_dirichlet_series_residue(const PurempPeriodicDirichletSeries *f);
PurempMatrix *puremp_periodic_dirichlet_series_value_at_nonpositive(const PurempPeriodicDirichletSeries *f, uint64_t n);

/* The real entry points require all coefficients to be real. Regularized
 * methods evaluate F(s) - R/(s-1) or its derivative, including at s=1.
 * Paired methods return a 2 by 2 matrix. Column 0 holds the value and
 * column 1 the derivative, each with the real part first. */
PurempFloat *puremp_periodic_dirichlet_series_value(const PurempPeriodicDirichletSeries *f, const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_periodic_dirichlet_series_derivative(const PurempPeriodicDirichletSeries *f, const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_periodic_dirichlet_series_regularized(const PurempPeriodicDirichletSeries *f, const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_periodic_dirichlet_series_regularized_derivative(const PurempPeriodicDirichletSeries *f, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_periodic_dirichlet_series_complex_value(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_periodic_dirichlet_series_complex_derivative(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_periodic_dirichlet_series_complex_regularized(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_periodic_dirichlet_series_complex_regularized_derivative(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);
PurempFMatrix *puremp_periodic_dirichlet_series_complex_value_and_derivative(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);
PurempFMatrix *puremp_periodic_dirichlet_series_complex_regularized_and_derivative(const PurempPeriodicDirichletSeries *f, const PurempComplex *s, uint64_t precision, int rounding);

/* --- Exact Dirichlet series and Laurent expansions ---
 *
 * Coefficient vectors are one-row rational matrices. The constructors
 * copy their inputs. All returned handles are independently owned.
 * Coefficients outside the stored interval and invalid inputs give NULL.
 */
typedef struct PurempDirichletSeries PurempDirichletSeries;
typedef struct PurempQExpansion PurempQExpansion;

/* A Dirichlet series stores integers a(1) through a(N), with 0 <= N <= 2^20.
 * The empty series uses a 1 by 0 matrix. A character must be real for
 * from_character and twist. The exponent in divisor_sigma is at most 512.
 * A Ramanujan tau prefix has N <= 65536. The individual tau function also
 * accepts larger indices whose prime divisors are at most 65536. */
PurempDirichletSeries *puremp_dirichlet_series_new(const PurempMatrix *row);
PurempDirichletSeries *puremp_dirichlet_series_unit(size_t through);
PurempDirichletSeries *puremp_dirichlet_series_zeta(size_t through);
PurempDirichletSeries *puremp_dirichlet_series_from_character(const PurempCharacter *c, size_t through);
PurempDirichletSeries *puremp_dirichlet_series_divisor_sigma(uint32_t k, size_t through);
PurempDirichletSeries *puremp_dirichlet_series_ramanujan_tau(size_t through);
PurempInt *puremp_int_ramanujan_tau(size_t n);
void puremp_dirichlet_series_free(PurempDirichletSeries *s);
/* The upper bound returns SIZE_MAX on error. The predicate returns -1 on error. */
size_t puremp_dirichlet_series_through(const PurempDirichletSeries *s);
int puremp_dirichlet_series_is_multiplicative(const PurempDirichletSeries *s);
PurempInt *puremp_dirichlet_series_coefficient(const PurempDirichletSeries *s, size_t n);
PurempMatrix *puremp_dirichlet_series_coefficients(const PurempDirichletSeries *s);
/* For multiplicative s with a(1) = 1, entry n-1 is the coefficient of
 * -F'/F divided by log(p) at n = p^j, j >= 1, and zero elsewhere.
 * The inverse requires a nonempty integral row with this support and
 * checks integrality of the recovered series. */
PurempMatrix *puremp_dirichlet_series_log_derivative_coefficients(const PurempDirichletSeries *s);
PurempDirichletSeries *puremp_dirichlet_series_from_log_derivative_coefficients(const PurempMatrix *row);
PurempDirichletSeries *puremp_dirichlet_series_truncate(const PurempDirichletSeries *s, size_t through);
/* Convolution requires equal bounds. Inversion and negative powers require
 * a(1) = 1 or -1. */
PurempDirichletSeries *puremp_dirichlet_series_convolve(const PurempDirichletSeries *a, const PurempDirichletSeries *b);
PurempDirichletSeries *puremp_dirichlet_series_inverse(const PurempDirichletSeries *s);
PurempDirichletSeries *puremp_dirichlet_series_pow(const PurempDirichletSeries *s, int64_t exponent);
/* Exact convolution roots and rational powers through the input bound.
 * Require a(1) = 1 and positive degree or denominator. The result also
 * has b(1) = 1. Nonintegral coefficients and other errors return NULL. */
PurempDirichletSeries *puremp_dirichlet_series_root(const PurempDirichletSeries *s, uint64_t degree);
PurempDirichletSeries *puremp_dirichlet_series_pow_ratio(const PurempDirichletSeries *s, int64_t numerator, uint64_t denominator);
PurempDirichletSeries *puremp_dirichlet_series_twist(const PurempDirichletSeries *s, const PurempCharacter *c);
/* Summatory values include index n. Partial sums start at n = 1.
 * A twisted sum accepts any character and returns one coefficient per
 * character exponent, starting at zero. */
PurempInt *puremp_dirichlet_series_summatory(const PurempDirichletSeries *s, size_t n);
PurempMatrix *puremp_dirichlet_series_partial_sums(const PurempDirichletSeries *s);
PurempMatrix *puremp_dirichlet_series_twisted_summatory(const PurempDirichletSeries *s, const PurempCharacter *c, size_t n);

/* Exact sums from 1 through n, with value zero at n = 0. These functions
 * do not require a coefficient table. Divisor counts equal sigma_0.
 * For k <= 1, n <= 2^48. For 2 <= k <= 512, n <= 2^40 and
 * floor(sqrt(n)) * (k+1)^2 <= 2^28. Mertens and totient sums need n <= 2^40. */
PurempInt *puremp_dirichlet_series_divisor_count_summatory(uint64_t n);
PurempInt *puremp_dirichlet_series_divisor_sigma_summatory(uint32_t k, uint64_t n);
PurempInt *puremp_dirichlet_series_mertens(uint64_t n);
PurempInt *puremp_dirichlet_series_euler_phi_summatory(uint64_t n);

/* Reuse one sieve for n <= through <= 2^40. The joint call returns M(n)
 * and writes the totient sum to *totient. Both handles are independently
 * owned. A NULL output pointer is invalid. Errors leave *totient untouched. */
typedef struct PurempMertensPlan PurempMertensPlan;
PurempMertensPlan *puremp_mertens_plan_new(uint64_t through);
void puremp_mertens_plan_free(PurempMertensPlan *plan);
uint64_t puremp_mertens_plan_through(const PurempMertensPlan *plan); /* UINT64_MAX on error */
PurempInt *puremp_mertens_plan_mertens(const PurempMertensPlan *plan, uint64_t n);
PurempInt *puremp_mertens_plan_euler_phi_summatory(const PurempMertensPlan *plan, uint64_t n);
PurempInt *puremp_mertens_plan_mertens_and_totient(const PurempMertensPlan *plan, uint64_t n, PurempInt **totient);

/* Count squarefree or k-free positive integers through n for k >= 2.
 * The plan accepts all uint64_t bounds. Queries above its bound give NULL.
 * The through accessor returns one on success. On error (including either
 * NULL pointer) it returns zero and leaves the output untouched. */
PurempInt *puremp_dirichlet_series_squarefree_count(uint64_t n);
PurempInt *puremp_dirichlet_series_power_free_count(uint32_t k, uint64_t n);
typedef struct PurempPowerFreePlan PurempPowerFreePlan;
PurempPowerFreePlan *puremp_power_free_plan_new(uint32_t k, uint64_t through);
void puremp_power_free_plan_free(PurempPowerFreePlan *plan);
uint32_t puremp_power_free_plan_exponent(const PurempPowerFreePlan *plan); /* 0 on error */
int puremp_power_free_plan_through(const PurempPowerFreePlan *plan, uint64_t *through);
PurempInt *puremp_power_free_plan_count(const PurempPowerFreePlan *plan, uint64_t n);

/* Families of characters modulo q in 1..65536. An optional conductor f
 * must be a positive divisor of q. Primitive means f = q.
 * By-parity calls return an owned 1-by-2 matrix, even then odd.
 * Orthogonality sums chi(a) times the complex conjugate of chi(b).
 * Second moments sum the squared absolute values of the twists through n
 * without dividing by the family size. */
typedef struct PurempCharacterFamily PurempCharacterFamily;
PurempCharacterFamily *puremp_character_family_all(size_t q);
PurempCharacterFamily *puremp_character_family_primitive(size_t q);
PurempCharacterFamily *puremp_character_family_of_conductor(size_t q, size_t f);
void puremp_character_family_free(PurempCharacterFamily *family);
size_t puremp_character_family_modulus(const PurempCharacterFamily *family); /* 0 on error */
size_t puremp_character_family_conductor(const PurempCharacterFamily *family); /* 0 if unrestricted, SIZE_MAX on error */
size_t puremp_character_family_count(const PurempCharacterFamily *family); /* SIZE_MAX on error */
PurempMatrix *puremp_character_family_counts_by_parity(const PurempCharacterFamily *family);
int32_t puremp_character_family_orthogonality(const PurempCharacterFamily *family, size_t a, size_t b); /* INT32_MIN on error */
PurempMatrix *puremp_character_family_orthogonality_by_parity(const PurempCharacterFamily *family, size_t a, size_t b);
PurempInt *puremp_character_family_twisted_second_moment(const PurempCharacterFamily *family, const PurempDirichletSeries *s, size_t n);
PurempMatrix *puremp_character_family_twisted_second_moment_by_parity(const PurempCharacterFamily *family, const PurempDirichletSeries *s, size_t n);

/* Finite sum of a(n) n^(-x) through N, with no tail estimate.
 * At integer x the exact rational sum allows up to 2^24 bits of index
 * powers, counted as |x| times each active index bit length for n > 1.
 * Numerical evaluation requires |Re(x)| <= 256 and |Im(x)| <= 65536. */
PurempRat *puremp_dirichlet_series_partial_sum_at_integer(const PurempDirichletSeries *s, int32_t x);
PurempFloat *puremp_dirichlet_series_partial_sum(const PurempDirichletSeries *s, const PurempFloat *x, uint64_t precision, int rounding);
PurempComplex *puremp_dirichlet_series_complex_partial_sum(const PurempDirichletSeries *s, const PurempComplex *x, uint64_t precision, int rounding);
/* First derivative of the finite polynomial. Each term gains a factor -ln(n). */
PurempFloat *puremp_dirichlet_series_partial_sum_derivative(const PurempDirichletSeries *s, const PurempFloat *x, uint64_t precision, int rounding);
PurempComplex *puremp_dirichlet_series_complex_partial_sum_derivative(const PurempDirichletSeries *s, const PurempComplex *x, uint64_t precision, int rounding);

/* A Laurent expansion in q stores consecutive rational coefficients at
 * signed exponents from first to the inclusive upper bound, within [-65536, 65536].
 * Eisenstein weights are positive even integers up to 512. The j-invariant
 * starts at exponent -1. The j, partition, theta and product constructors
 * allow degree at most 8192. Theta series allow dimension up to 512. */
PurempQExpansion *puremp_qexpansion_new(const PurempMatrix *row, int32_t first);
PurempQExpansion *puremp_qexpansion_eisenstein(uint32_t weight, size_t through);
PurempQExpansion *puremp_qexpansion_discriminant(size_t through);
PurempQExpansion *puremp_qexpansion_j_invariant(size_t through);
PurempQExpansion *puremp_qexpansion_partitions(size_t through);
PurempQExpansion *puremp_qexpansion_theta_series(uint32_t dimension, size_t through);
/* Each factor is a row (d,r), where 1 <= d <= 65536 and r is a signed
 * integer. Use at most 64 rows with sum of absolute powers <= 512.
 * The empty product accepts a 0 by 0 or 0 by 2 matrix. q_product multiplies
 * (1-q^(d*m))^r for all positive m. eta_quotient also includes the leading
 * q^(sum(d*r)/24), whose exponent must be integral. */
PurempQExpansion *puremp_qexpansion_q_product(const PurempMatrix *pairs, size_t through);
PurempQExpansion *puremp_qexpansion_eta_quotient(const PurempMatrix *pairs, size_t through);
void puremp_qexpansion_free(PurempQExpansion *f);
/* Both exponent accessors give INT32_MIN on error. */
int32_t puremp_qexpansion_first_exponent(const PurempQExpansion *f);
int32_t puremp_qexpansion_through(const PurempQExpansion *f);
PurempRat *puremp_qexpansion_coefficient(const PurempQExpansion *f, int32_t n);
PurempMatrix *puremp_qexpansion_coefficients(const PurempQExpansion *f);
PurempQExpansion *puremp_qexpansion_truncate(const PurempQExpansion *f, int32_t through);
/* Positive-index coefficients must be integral. */
PurempDirichletSeries *puremp_qexpansion_to_dirichlet_series(const PurempQExpansion *f);
PurempQExpansion *puremp_qexpansion_add(const PurempQExpansion *a, const PurempQExpansion *b);
PurempQExpansion *puremp_qexpansion_sub(const PurempQExpansion *a, const PurempQExpansion *b);
PurempQExpansion *puremp_qexpansion_mul(const PurempQExpansion *a, const PurempQExpansion *b);
PurempQExpansion *puremp_qexpansion_scale(const PurempQExpansion *f, const PurempRat *scalar);
/* theta applies q*d/dq. The Serre derivative also subtracts weight*E2*f/12.
 * Twist requires a real character. U, V and Hecke operators accept m in
 * 1 through 65536. The Hecke and Serre weights are at most 512. */
PurempQExpansion *puremp_qexpansion_theta(const PurempQExpansion *f);
PurempQExpansion *puremp_qexpansion_serre_derivative(const PurempQExpansion *f, uint32_t weight);
PurempQExpansion *puremp_qexpansion_twist(const PurempQExpansion *f, const PurempCharacter *c);
PurempQExpansion *puremp_qexpansion_u_operator(const PurempQExpansion *f, size_t m);
PurempQExpansion *puremp_qexpansion_v_operator(const PurempQExpansion *f, size_t m);
PurempQExpansion *puremp_qexpansion_hecke(const PurempQExpansion *f, uint32_t weight, size_t m);

/* Formal Rankin-Cohen bracket. Weights and order are at most 512.
 * Order zero gives a*b. Order one gives weight*a*theta(b) - rhs_weight*theta(a)*b. */
PurempQExpansion *puremp_qexpansion_rankin_cohen(const PurempQExpansion *a, const PurempQExpansion *b,
    uint32_t weight, uint32_t rhs_weight, uint32_t order);

/* Infinite series with an explicit tail bound. The caller must guarantee
 * |a(n)| <= bound * n^growth at every omitted index. A positive bound
 * requires Re(s) > growth + 1. Zero encloses just the supplied terms.
 * A complex enclosure owns its two intervals. The accessors return
 * separate copies that can outlive the enclosure. */
typedef struct PurempComplexInterval PurempComplexInterval;
PurempInterval *puremp_dirichlet_series_enclose_sum(const PurempDirichletSeries *a,
    const PurempFloat *s, const PurempRat *bound, int32_t growth, uint64_t precision);
PurempComplexInterval *puremp_dirichlet_series_enclose_complex_sum(const PurempDirichletSeries *a,
    const PurempComplex *s, const PurempRat *bound, int32_t growth, uint64_t precision);
/* The derivative uses the same bound on the original coefficients. */
PurempInterval *puremp_dirichlet_series_enclose_sum_derivative(const PurempDirichletSeries *a,
    const PurempFloat *s, const PurempRat *bound, int32_t growth, uint64_t precision);
PurempComplexInterval *puremp_dirichlet_series_enclose_complex_sum_derivative(const PurempDirichletSeries *a,
    const PurempComplex *s, const PurempRat *bound, int32_t growth, uint64_t precision);
void puremp_complex_interval_free(PurempComplexInterval *z);
PurempInterval *puremp_complex_interval_real(const PurempComplexInterval *z);
PurempInterval *puremp_complex_interval_imag(const PurempComplexInterval *z);

/* --- Verified zero tables and smoothed explicit formulas ---
 * Zeta uses positive heights. Primitive characters use signed heights.
 * Bracket arrays contain 1..131072 (zeta) or 1..524288 (character) disjoint
 * intervals in ascending order. Tables own all their data and are immutable.
 * The accessors return independent handles. Indexes start at zero.
 * Length functions return SIZE_MAX on error and precision returns zero. */
typedef struct PurempZeroTable PurempZeroTable;
typedef struct PurempWeilComparison PurempWeilComparison;
typedef struct PurempComplexIntervalList PurempComplexIntervalList;
PurempZeroTable *puremp_zeta_zero_table_isolate(const PurempInterval *t,
    const PurempFloat *tolerance, size_t budget);
PurempZeroTable *puremp_character_zero_table_isolate(const PurempCharacter *c,
    const PurempInterval *t, const PurempFloat *tolerance, size_t budget);
PurempZeroTable *puremp_zeta_zero_table_from_brackets(const PurempInterval *const *brackets, size_t count);
PurempZeroTable *puremp_character_zero_table_from_brackets(const PurempCharacter *c,
    const PurempInterval *const *brackets, size_t count);
void puremp_zero_table_free(PurempZeroTable *t);
size_t puremp_zero_table_len(const PurempZeroTable *t);
uint64_t puremp_zero_table_precision(const PurempZeroTable *t);
PurempInterval *puremp_zero_table_get(const PurempZeroTable *t, size_t index);
/* Combine disjoint verified brackets, preserving the larger certified cutoff.
 * Returns a new table or NULL on overlap, different kinds or characters, or error. */
PurempZeroTable *puremp_zero_table_merged(const PurempZeroTable *a, const PurempZeroTable *b);
/* Return a certified copy or NULL for a mismatch or inconclusive count.
 * The cutoff is symmetric for character tables. complete_through returns
 * NULL if no completeness certificate is present. */
PurempZeroTable *puremp_zero_table_certified_through(const PurempZeroTable *t,
    const PurempFloat *height, size_t budget);
PurempFloat *puremp_zero_table_complete_through(const PurempZeroTable *t);
PurempInterval *puremp_zero_table_remaining_reciprocal_mass(const PurempZeroTable *t);
PurempComplexInterval *puremp_zero_table_exponential_sum(const PurempZeroTable *t, const PurempFloat *x);
/* Enclosures of finite sums only, with no bound on coefficient recovery.
 * For prime powers through exponent 256, divide by log(prime) and keep
 * just the real part for zeta. */
PurempComplexInterval *puremp_zero_table_landau_sum(const PurempZeroTable *t,
    const PurempFloat *height, uint64_t m);
PurempComplexIntervalList *puremp_zero_table_landau_coefficients(const PurempZeroTable *t,
    const PurempFloat *height, size_t prime, size_t through);
void puremp_complex_interval_list_free(PurempComplexIntervalList *v);
size_t puremp_complex_interval_list_len(const PurempComplexIntervalList *v);
PurempComplexInterval *puremp_complex_interval_list_get(const PurempComplexIntervalList *v, size_t index);
/* Enclose chi(m) Lambda(m) with a compact spline of even order 2..256.
 * m >= 2. Plans, results and all returned handles are independently owned.
 * Suggested order and index return zero on error. */
typedef struct PurempMangoldtPlan PurempMangoldtPlan;
typedef struct PurempMangoldtRecovery PurempMangoldtRecovery;
typedef struct PurempMangoldtCoefficient PurempMangoldtCoefficient;

/* Exact coefficients at positive indices. The first two constructors
 * use direct arithmetic. Resolve tries spectral identification first.
 * Identify returns 1 and writes an owned coefficient, or leaves *out
 * unchanged and returns 0 if inconclusive or -1 on error. */
PurempMangoldtCoefficient *puremp_mangoldt_coefficient_new(uint64_t m);
PurempMangoldtCoefficient *puremp_character_von_mangoldt(const PurempCharacter *c, uint64_t m);
PurempMangoldtCoefficient *puremp_mangoldt_plan_resolve(const PurempMangoldtPlan *v, uint64_t m);
int32_t puremp_mangoldt_recovery_identify(const PurempMangoldtRecovery *v,
                                         PurempMangoldtCoefficient **out);
void puremp_mangoldt_coefficient_free(PurempMangoldtCoefficient *v);
/* A nonzero value is exp(2 pi i exponent/order) times log(prime).
 * Prime, power, exponent and order are all zero for a zero coefficient.
 * Index, prime and power return 0 on error, phase accessors SIZE_MAX.
 * is_spectral returns 1 for spectral, 0 for arithmetic, -1 on error. */
uint64_t puremp_mangoldt_coefficient_index(const PurempMangoldtCoefficient *v);
uint64_t puremp_mangoldt_coefficient_prime(const PurempMangoldtCoefficient *v);
uint32_t puremp_mangoldt_coefficient_power(const PurempMangoldtCoefficient *v);
size_t puremp_mangoldt_coefficient_exponent(const PurempMangoldtCoefficient *v);
size_t puremp_mangoldt_coefficient_order(const PurempMangoldtCoefficient *v);
int32_t puremp_mangoldt_coefficient_is_spectral(const PurempMangoldtCoefficient *v);
PurempComplexInterval *puremp_mangoldt_coefficient_enclosure(
    const PurempMangoldtCoefficient *v, uint64_t precision);
PurempMangoldtPlan *puremp_zero_table_mangoldt_plan(const PurempZeroTable *t);
void puremp_mangoldt_plan_free(PurempMangoldtPlan *plan);
uint32_t puremp_mangoldt_plan_suggested_order(const PurempMangoldtPlan *plan, uint64_t m);
PurempFloat *puremp_mangoldt_plan_zero_tail_bound(const PurempMangoldtPlan *plan,
    uint64_t m, uint32_t order);
PurempMangoldtRecovery *puremp_mangoldt_plan_recover(const PurempMangoldtPlan *plan,
    uint64_t m, uint32_t order);
void puremp_mangoldt_recovery_free(PurempMangoldtRecovery *v);
uint64_t puremp_mangoldt_recovery_index(const PurempMangoldtRecovery *v);
PurempInterval *puremp_mangoldt_recovery_pole(const PurempMangoldtRecovery *v);
PurempInterval *puremp_mangoldt_recovery_trivial_zeros(const PurempMangoldtRecovery *v);
PurempComplexInterval *puremp_mangoldt_recovery_zeros(const PurempMangoldtRecovery *v);
PurempFloat *puremp_mangoldt_recovery_zero_tail(const PurempMangoldtRecovery *v);
PurempComplexInterval *puremp_mangoldt_recovery_value(const PurempMangoldtRecovery *v);
/* 1 for a certified zero, 0 for inconclusive, -1 on error. */
int32_t puremp_mangoldt_recovery_certifies_zero(const PurempMangoldtRecovery *v);
/* For m = prime^j, j >= 1, divide by log(prime). */
PurempComplexInterval *puremp_mangoldt_recovery_prime_power_coefficient(
    const PurempMangoldtRecovery *v, uint64_t prime);
/* 2 for exp(2 pi i exponent/order), 1 for zero, 0 for inconclusive, -1 on error.
 * Writes the two distinct size_t outputs only on return 2. */
int32_t puremp_mangoldt_recovery_identify_prime_power(const PurempMangoldtRecovery *v,
    uint64_t prime, size_t *exponent, size_t *order);
/* Smoothed formula with both remainders bounded. Use 2 <= sigma <= 256,
 * 1 <= power <= 256. through is the last integer in the finite prime sum.
 * The series variant alone computes a finite sum with no remainder. */
PurempInterval *puremp_dirichlet_series_weil_sum(const PurempDirichletSeries *a,
    uint32_t sigma, uint32_t power, uint64_t precision);
PurempWeilComparison *puremp_zero_table_compare(const PurempZeroTable *t,
    uint32_t sigma, uint32_t power, size_t through);
/* Consecutive powers from first through last inclusive. get() returns
 * an independent comparison at a zero-based index. */
typedef struct PurempWeilComparisonList PurempWeilComparisonList;
PurempWeilComparisonList *puremp_zero_table_compare_powers(const PurempZeroTable *t,
    uint32_t sigma, uint32_t first, uint32_t last, size_t through);
void puremp_weil_comparison_list_free(PurempWeilComparisonList *v);
size_t puremp_weil_comparison_list_len(const PurempWeilComparisonList *v);
PurempWeilComparison *puremp_weil_comparison_list_get(const PurempWeilComparisonList *v, size_t index);
PurempIntervalList *puremp_dirichlet_series_weil_sums(const PurempDirichletSeries *a,
    uint32_t sigma, uint32_t first, uint32_t last, uint64_t precision);
void puremp_weil_comparison_free(PurempWeilComparison *c);
PurempInterval *puremp_weil_comparison_poles(const PurempWeilComparison *c);
PurempInterval *puremp_weil_comparison_archimedean(const PurempWeilComparison *c);
PurempFloat *puremp_weil_comparison_prime_tail(const PurempWeilComparison *c);
PurempFloat *puremp_weil_comparison_zero_tail(const PurempWeilComparison *c);
PurempComplexInterval *puremp_weil_comparison_primes(const PurempWeilComparison *c);
PurempComplexInterval *puremp_weil_comparison_zeros(const PurempWeilComparison *c);
PurempComplexInterval *puremp_weil_comparison_arithmetic(const PurempWeilComparison *c);
PurempComplexInterval *puremp_weil_comparison_spectral(const PurempWeilComparison *c);
PurempComplexInterval *puremp_weil_comparison_intersection(const PurempWeilComparison *c);

/* --- Local Euler factors ---
 *
 * A factor is 1/P(X) with integral coefficients and P(0) = 1.
 * Polynomial rows start at degree zero and include the constant term.
 * The degree limit is 4096. The matrix constructor uses P(X) = det(I-XA)
 * for an integral square matrix of size at most 128. The Hecke constructor
 * uses P(X) = 1 - eigenvalue*X + p^(weight-1)*X^2 at a prime p.
 */
typedef struct PurempEulerFactor PurempEulerFactor;
PurempEulerFactor *puremp_euler_factor_new(const PurempMatrix *row);
PurempEulerFactor *puremp_euler_factor_from_parameters(const PurempMatrix *row);
PurempEulerFactor *puremp_euler_factor_from_matrix(const PurempMatrix *a);
PurempEulerFactor *puremp_euler_factor_hecke(const PurempInt *eigenvalue, uint32_t weight, size_t p);
PurempEulerFactor *puremp_euler_factor_ramanujan(size_t p);
void puremp_euler_factor_free(PurempEulerFactor *f);
/* Degree gives SIZE_MAX on error. Coefficients expand 1/P(X) starting at
 * degree zero. Power sums of the parameters start with the degree. */
size_t puremp_euler_factor_degree(const PurempEulerFactor *f);
PurempMatrix *puremp_euler_factor_polynomial(const PurempEulerFactor *f);
PurempMatrix *puremp_euler_factor_coefficients(const PurempEulerFactor *f, size_t through);
PurempMatrix *puremp_euler_factor_power_sums(const PurempEulerFactor *f, size_t through);
/* A single term, also available beyond the table limit. At index zero
 * the coefficient is 1 and the power sum is the degree. */
PurempInt *puremp_euler_factor_coefficient(const PurempEulerFactor *f, uint64_t index);
PurempInt *puremp_euler_factor_power_sum(const PurempEulerFactor *f, uint64_t index);
/* Recover P from the integral row [degree, sum(alpha), ..., sum(alpha^degree)].
 * Base change raises each parameter alpha to a positive power. Substitution
 * replaces X by X^power, and parameter scaling replaces X by a*X. */
PurempEulerFactor *puremp_euler_factor_from_power_sums(const PurempMatrix *row);
PurempEulerFactor *puremp_euler_factor_base_change(const PurempEulerFactor *f, size_t power);
PurempEulerFactor *puremp_euler_factor_substitute_power(const PurempEulerFactor *f, size_t power);
PurempEulerFactor *puremp_euler_factor_scale_parameters(const PurempEulerFactor *f, const PurempInt *a);
/* Exact direct summands, rational scaling and duals require integral output.
 * The adjoint removes one copy of q from the ratios q α_i / α_j. */
PurempInt *puremp_euler_factor_determinant(const PurempEulerFactor *f);
PurempEulerFactor *puremp_euler_factor_exact_quotient(const PurempEulerFactor *f, const PurempEulerFactor *g);
PurempEulerFactor *puremp_euler_factor_scale_parameters_rational(const PurempEulerFactor *f, const PurempRat *a);
PurempEulerFactor *puremp_euler_factor_scaled_dual(const PurempEulerFactor *f, const PurempInt *q);
PurempEulerFactor *puremp_euler_factor_scaled_tensor_dual(const PurempEulerFactor *f,
    const PurempEulerFactor *g, const PurempInt *scale);
PurempEulerFactor *puremp_euler_factor_scaled_adjoint(const PurempEulerFactor *f, const PurempInt *q);
/* For positive q, transform P(X) = X^m H(1/X + qX) using one ascending
 * integer row of up to 513 coefficients for the monic polynomial H. */
PurempMatrix *puremp_euler_factor_real_weil_polynomial(const PurempEulerFactor *f, const PurempInt *q);
PurempEulerFactor *puremp_euler_factor_from_real_weil_polynomial(const PurempMatrix *row, const PurempInt *q);
/* 1 if every parameter has squared absolute value q, 0 if false, -1 on error. */
int puremp_euler_factor_is_pure(const PurempEulerFactor *f, const PurempInt *q);
PurempEulerFactor *puremp_euler_factor_direct_sum(const PurempEulerFactor *a, const PurempEulerFactor *b);
PurempEulerFactor *puremp_euler_factor_tensor(const PurempEulerFactor *a, const PurempEulerFactor *b);
PurempEulerFactor *puremp_euler_factor_direct_sum_power(const PurempEulerFactor *f, size_t k);
PurempEulerFactor *puremp_euler_factor_symmetric_power(const PurempEulerFactor *f, size_t k);
PurempEulerFactor *puremp_euler_factor_exterior_power(const PurempEulerFactor *f, size_t k);
/* Borrow count weakly decreasing partition row lengths, allowing trailing
 * zeros. For the empty partition count is zero and rows may be NULL.
 * The trace is the Schur polynomial on the parameters. The functor gives
 * the full factor. Each returns a new handle, or NULL on error. */
PurempInt *puremp_euler_factor_schur_trace(const PurempEulerFactor *f, const size_t *rows, size_t count);
PurempEulerFactor *puremp_euler_factor_schur_functor(const PurempEulerFactor *f, const size_t *rows, size_t count);
PurempEulerFactor *puremp_euler_factor_twist(const PurempEulerFactor *f, const PurempCharacter *c, size_t p);
PurempEulerFactor *puremp_character_euler_factor(const PurempCharacter *c, size_t p);
PurempEulerFactor *puremp_dirichlet_series_euler_factor(const PurempDirichletSeries *s, size_t p);

/* Use one integral row [p, 1, c1, ..., cd] per prime p through the bound
 * in ascending order. Each row gives P(X) = 1 + c1*X + ... + cd*X^d.
 * Pad smaller denominators on the right with zeros. When there are no
 * primes use a 0 by 0 matrix. Recovery requires a multiplicative prefix
 * and determines each denominator only through the known prime powers. */
PurempDirichletSeries *puremp_dirichlet_series_from_euler_product(const PurempMatrix *table, size_t through);
PurempMatrix *puremp_dirichlet_series_to_euler_product(const PurempDirichletSeries *s);

/* A plan stores prime powers and index splits for repeated expansions
 * at one bound. It accepts the same table format. The upper index accessor
 * returns SIZE_MAX on error. */
typedef struct PurempEulerProductPlan PurempEulerProductPlan;
PurempEulerProductPlan *puremp_euler_product_plan_new(size_t through);
void puremp_euler_product_plan_free(PurempEulerProductPlan *plan);
size_t puremp_euler_product_plan_through(const PurempEulerProductPlan *plan);
PurempDirichletSeries *puremp_euler_product_plan_expand(const PurempEulerProductPlan *plan, const PurempMatrix *table);

/* Direct expansion from equally long arrays of primes and local factors.
 * Include each prime through the bound exactly once in ascending order.
 * For bounds 0 and 1 pass count 0 and optionally NULL arrays. Handles
 * may repeat. All pointers are borrowed only during the call. */
PurempDirichletSeries *puremp_dirichlet_series_from_factors(const size_t *primes,
    const PurempEulerFactor *const *factors, size_t count, size_t through);
PurempDirichletSeries *puremp_euler_product_plan_expand_factors(const PurempEulerProductPlan *plan,
    const size_t *primes, const PurempEulerFactor *const *factors, size_t count);

/* Local rational functions A(X)/B(X). Supply single rows of integers
 * in ascending degree order, each beginning with one. Signed power
 * sums begin with deg B - deg A. Reconstruction requires at least
 * m+n+1 entries and checks all additional data. */
typedef struct PurempEulerRatio PurempEulerRatio;
void puremp_euler_ratio_free(PurempEulerRatio *ratio);
PurempEulerRatio *puremp_euler_ratio_new(const PurempMatrix *num, const PurempMatrix *den);
PurempEulerRatio *puremp_euler_factor_quotient(const PurempEulerFactor *a, const PurempEulerFactor *b);
PurempEulerRatio *puremp_euler_ratio_from_coefficients(const PurempMatrix *row, size_t m, size_t n);
PurempMatrix *puremp_euler_ratio_coefficients(const PurempEulerRatio *a, size_t through);
PurempEulerRatio *puremp_euler_ratio_from_power_sums(const PurempMatrix *row, size_t m, size_t n);
PurempMatrix *puremp_euler_ratio_power_sums(const PurempEulerRatio *a, size_t through);
PurempInt *puremp_euler_ratio_coefficient(const PurempEulerRatio *a, uint64_t index);
PurempInt *puremp_euler_ratio_power_sum(const PurempEulerRatio *a, uint64_t index);
PurempMatrix *puremp_euler_ratio_numerator(const PurempEulerRatio *a);
PurempMatrix *puremp_euler_ratio_denominator(const PurempEulerRatio *a);
PurempEulerRatio *puremp_euler_ratio_reciprocal(const PurempEulerRatio *a);
PurempEulerRatio *puremp_euler_ratio_reduced(const PurempEulerRatio *a);
PurempEulerFactor *puremp_euler_ratio_to_euler_factor(const PurempEulerRatio *a);
PurempEulerRatio *puremp_euler_ratio_mul(const PurempEulerRatio *a, const PurempEulerRatio *b);
PurempEulerRatio *puremp_euler_ratio_div(const PurempEulerRatio *a, const PurempEulerRatio *b);
PurempEulerRatio *puremp_euler_ratio_tensor(const PurempEulerRatio *a, const PurempEulerRatio *b);
PurempEulerRatio *puremp_euler_ratio_base_change(const PurempEulerRatio *a, size_t k);
PurempEulerRatio *puremp_euler_ratio_substitute_power(const PurempEulerRatio *a, size_t k);
PurempEulerRatio *puremp_euler_ratio_scale_parameters(const PurempEulerRatio *a, const PurempInt *scale);

/* Use the same ordered prime arrays and borrowing rules as _from_factors. */
PurempDirichletSeries *puremp_dirichlet_series_from_ratios(const size_t *primes,
    const PurempEulerRatio *const *ratios, size_t count, size_t through);
PurempDirichletSeries *puremp_euler_product_plan_expand_ratios(const PurempEulerProductPlan *plan,
    const size_t *primes, const PurempEulerRatio *const *ratios, size_t count);

/* --- Dedekind zeta functions of quadratic fields ---
 *
 * Supply a fundamental discriminant D other than 1 with |D| <= 65536.
 * The discriminant accessor returns 0 on error. All returned handles
 * are independently owned and use the release function for their type.
 * Ideal counts allow through <= 2^20 for the coefficient series and
 * through <= 2^48 for a single total. Exact zeta(-n) allows n <= 512.
 */
typedef struct PurempQuadraticZeta PurempQuadraticZeta;
PurempQuadraticZeta *puremp_quadratic_zeta_new(int64_t discriminant);
void puremp_quadratic_zeta_free(PurempQuadraticZeta *z);
int64_t puremp_quadratic_zeta_discriminant(const PurempQuadraticZeta *z);
PurempCharacter *puremp_quadratic_zeta_character(const PurempQuadraticZeta *z);
PurempEulerFactor *puremp_quadratic_zeta_euler_factor(const PurempQuadraticZeta *z, size_t p);

/* Integral local Weil-Deligne parameters with scalar inertia. A length-m
 * string has eigenvalues a, qa, ..., q^(m-1)a for each kernel parameter a.
 * Operations preserve the full strings before taking inertia invariants.
 * All handle results are independent. Sizes return SIZE_MAX on error.
 * Character inputs use local prime-power conductor for block(), or
 * primitive global characters for character_weil_deligne() and twist(). */
typedef struct PurempWeilDeligne PurempWeilDeligne;
PurempWeilDeligne *puremp_character_weil_deligne(const PurempCharacter *c, size_t p);
PurempWeilDeligne *puremp_quadratic_zeta_weil_deligne(const PurempQuadraticZeta *z, size_t p);
PurempWeilDeligne *puremp_weil_deligne_block(const PurempEulerFactor *kernel,
    const PurempCharacter *inertia, size_t prime, size_t length);
PurempWeilDeligne *puremp_weil_deligne_special(const PurempEulerFactor *kernel, size_t prime, size_t length);
PurempWeilDeligne *puremp_weil_deligne_multiplicative(size_t prime, int split); /* split = 0 or 1 */
void puremp_weil_deligne_free(PurempWeilDeligne *v);
size_t puremp_weil_deligne_prime(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_residue_degree(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_dimension(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_kernel_dimension(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_monodromy_rank(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_inertia_invariants_dimension(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_local_degree(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_swan_conductor(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_conductor_exponent(const PurempWeilDeligne *v);
PurempInt *puremp_weil_deligne_residue_cardinality(const PurempWeilDeligne *v);
/* Blocks are indexed from zero. */
size_t puremp_weil_deligne_block_count(const PurempWeilDeligne *v);
size_t puremp_weil_deligne_block_length(const PurempWeilDeligne *v, size_t i);
size_t puremp_weil_deligne_block_inertia_exponent(const PurempWeilDeligne *v, size_t i);
PurempEulerFactor *puremp_weil_deligne_block_kernel(const PurempWeilDeligne *v, size_t i);
PurempCharacter *puremp_weil_deligne_block_inertia(const PurempWeilDeligne *v, size_t i);
PurempEulerFactor *puremp_weil_deligne_euler_factor(const PurempWeilDeligne *v);
PurempEulerFactor *puremp_weil_deligne_kernel_factor(const PurempWeilDeligne *v);
PurempEulerFactor *puremp_weil_deligne_frobenius_factor(const PurempWeilDeligne *v);
PurempWeilDeligne *puremp_weil_deligne_determinant(const PurempWeilDeligne *v);
PurempWeilDeligne *puremp_weil_deligne_base_change(const PurempWeilDeligne *v, size_t degree);
PurempWeilDeligne *puremp_weil_deligne_symmetric_power(const PurempWeilDeligne *v, size_t k);
PurempWeilDeligne *puremp_weil_deligne_exterior_power(const PurempWeilDeligne *v, size_t k);
PurempWeilDeligne *puremp_weil_deligne_twist(const PurempWeilDeligne *v, const PurempCharacter *chi);
PurempWeilDeligne *puremp_weil_deligne_direct_sum(const PurempWeilDeligne *v, const PurempWeilDeligne *w);
PurempWeilDeligne *puremp_weil_deligne_tensor(const PurempWeilDeligne *v, const PurempWeilDeligne *w);
PurempEulerFactor *puremp_weil_deligne_tensor_euler_factor(const PurempWeilDeligne *v, const PurempWeilDeligne *w);
size_t puremp_weil_deligne_tensor_conductor_exponent(const PurempWeilDeligne *v, const PurempWeilDeligne *w);
PurempWeilDeligne *puremp_weil_deligne_scaled_dual(const PurempWeilDeligne *v, const PurempInt *scale);
PurempWeilDeligne *puremp_weil_deligne_scaled_adjoint(const PurempWeilDeligne *v, const PurempInt *scale);
PurempWeilDeligne *puremp_weil_deligne_scaled_tensor_dual(const PurempWeilDeligne *v,
    const PurempWeilDeligne *w, const PurempInt *scale);

/* Rational finite inertia data. Label 0 is the identity. table is an
 * n by n row-major multiplication table and phi is geometric Frobenius.
 * A nonidentity element has depth i if it belongs to G_i but not G_(i+1).
 * Set depths[0] to zero or pass NULL for all depths zero. 1 <= n <= 1024.
 * Each handle is independently owned. Scalar getters return SIZE_MAX on error. */
typedef struct PurempInertiaGroup PurempInertiaGroup;
typedef struct PurempMatrixWeilDeligne PurempMatrixWeilDeligne;
PurempInertiaGroup *puremp_inertia_group_tame(size_t p, size_t n);
PurempInertiaGroup *puremp_inertia_group_new(size_t p, size_t n, const size_t *table,
    const size_t *phi, const size_t *depths);
void puremp_inertia_group_free(PurempInertiaGroup *g);
size_t puremp_inertia_group_prime(const PurempInertiaGroup *g);
size_t puremp_inertia_group_order(const PurempInertiaGroup *g);
size_t puremp_inertia_group_generator_count(const PurempInertiaGroup *g);
size_t puremp_inertia_group_generator(const PurempInertiaGroup *g, size_t i);
size_t puremp_inertia_group_frobenius(const PurempInertiaGroup *g, size_t i);
size_t puremp_inertia_group_lower_order(const PurempInertiaGroup *g, size_t i);
/* Herbrand conversion and group order at nonnegative rational indices. */
PurempRat *puremp_inertia_group_upper_index(const PurempInertiaGroup *g, const PurempRat *lower);
PurempRat *puremp_inertia_group_lower_index(const PurempInertiaGroup *g, const PurempRat *upper);
size_t puremp_inertia_group_upper_order(const PurempInertiaGroup *g, const PurempRat *upper);
size_t puremp_inertia_group_depth(const PurempInertiaGroup *g, size_t i);
size_t puremp_inertia_group_product(const PurempInertiaGroup *g, size_t i, size_t j);
/* Units modulo p^level in increasing order with their lower ramification groups. */
PurempInertiaGroup *puremp_inertia_group_cyclotomic(size_t p, size_t level);
/* Permutation action on left cosets and its sum-zero subspace.
 * List all elements of the Frobenius-stable stabilizer exactly once. */
PurempMatrixWeilDeligne *puremp_inertia_group_regular(const PurempInertiaGroup *g);
PurempMatrixWeilDeligne *puremp_inertia_group_permutation(
    const PurempInertiaGroup *g, const size_t *labels, size_t count);
PurempMatrixWeilDeligne *puremp_inertia_group_augmentation(
    const PurempInertiaGroup *g, const size_t *labels, size_t count);
/* F = diag(1,p,...), N has ones on the superdiagonal. */
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_special(size_t p, size_t length);
/* The first parameter represents the full Galois orbit of a primitive
 * character, with dimension phi(order). For the local square class d
 * supply a nonzero radicand. The quadratic zeta parameter is 1 + chi_D. */
PurempMatrixWeilDeligne *puremp_character_matrix_weil_deligne(const PurempCharacter *c, size_t p);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_quadratic(size_t p, int64_t d);
PurempMatrixWeilDeligne *puremp_quadratic_zeta_matrix_weil_deligne(const PurempQuadraticZeta *z, size_t p);
/* Supply F, N and one matrix per generator in the order listed above.
 * Dimension <= 256, at most 2^20 entries across all matrices.
 * With no generators pass NULL and count 0. */
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_new(const PurempInertiaGroup *g,
    const PurempMatrix *f, const PurempMatrix *n, const PurempMatrix *const *generators, size_t count);
void puremp_matrix_weil_deligne_free(PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_prime(const PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_dimension(const PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_residue_degree(const PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_local_degree(const PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_monodromy_rank(const PurempMatrixWeilDeligne *v);
size_t puremp_matrix_weil_deligne_fixed_dimension(const PurempMatrixWeilDeligne *v, size_t i);
/* Rows (upper break, dimension) in increasing order. Label -1 denotes
 * finite inertia invariants, 0 the complementary tame summand. */
PurempMatrix *puremp_matrix_weil_deligne_break_profile(const PurempMatrixWeilDeligne *v);
/* Independently owned decomposition and independently owned accessors.
 * For piece i the projector is basis(i) times coordinates(i). */
typedef struct PurempRamificationPieces PurempRamificationPieces;
PurempRamificationPieces *puremp_matrix_weil_deligne_break_decomposition(
    const PurempMatrixWeilDeligne *v);
void puremp_ramification_pieces_free(PurempRamificationPieces *v);
size_t puremp_ramification_pieces_len(const PurempRamificationPieces *v);
PurempRat *puremp_ramification_pieces_upper(const PurempRamificationPieces *v, size_t i);
PurempMatrix *puremp_ramification_pieces_basis(const PurempRamificationPieces *v, size_t i);
PurempMatrix *puremp_ramification_pieces_coordinates(const PurempRamificationPieces *v, size_t i);
PurempMatrixWeilDeligne *puremp_ramification_pieces_parameter(
    const PurempRamificationPieces *v, size_t i);
/* One primitive quotient for each distinct Jordan length. Indices
 * are zero-based. The returned parameters are independently owned. */
typedef struct PurempMonodromyPrimitives PurempMonodromyPrimitives;
PurempMonodromyPrimitives *puremp_matrix_weil_deligne_monodromy_primitives(
    const PurempMatrixWeilDeligne *v);
void puremp_monodromy_primitives_free(PurempMonodromyPrimitives *v);
size_t puremp_monodromy_primitives_len(const PurempMonodromyPrimitives *v);
size_t puremp_monodromy_primitives_length(const PurempMonodromyPrimitives *v, size_t i);
PurempMatrixWeilDeligne *puremp_monodromy_primitives_parameter(
    const PurempMonodromyPrimitives *v, size_t i);
PurempInertiaGroup *puremp_matrix_weil_deligne_group(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_frobenius(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_monodromy(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_inertia(const PurempMatrixWeilDeligne *v, size_t i);
PurempMatrix *puremp_matrix_weil_deligne_inertia_basis(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_local_basis(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_local_frobenius(const PurempMatrixWeilDeligne *v);
/* Both denominators are single rows in ascending powers of T. */
PurempMatrix *puremp_matrix_weil_deligne_euler_denominator(const PurempMatrixWeilDeligne *v);
PurempMatrix *puremp_matrix_weil_deligne_frobenius_denominator(const PurempMatrixWeilDeligne *v);
PurempRat *puremp_matrix_weil_deligne_conductor_exponent(const PurempMatrixWeilDeligne *v);
PurempRat *puremp_matrix_weil_deligne_swan_conductor(const PurempMatrixWeilDeligne *v);
PurempEulerFactor *puremp_matrix_weil_deligne_euler_factor(const PurempMatrixWeilDeligne *v);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_dual(
    const PurempMatrixWeilDeligne *v);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_determinant(
    const PurempMatrixWeilDeligne *v);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_base_change(
    const PurempMatrixWeilDeligne *v, size_t k);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_symmetric_power(
    const PurempMatrixWeilDeligne *v, size_t k);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_exterior_power(
    const PurempMatrixWeilDeligne *v, size_t k);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_unramified_twist(
    const PurempMatrixWeilDeligne *v, const PurempRat *scale);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_direct_sum(
    const PurempMatrixWeilDeligne *v, const PurempMatrixWeilDeligne *w);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_tensor(
    const PurempMatrixWeilDeligne *v, const PurempMatrixWeilDeligne *w);
PurempMatrixWeilDeligne *puremp_matrix_weil_deligne_pullback(
    const PurempMatrixWeilDeligne *v, const PurempInertiaGroup *g,
    const size_t *labels, size_t count);

PurempDirichletSeries *puremp_quadratic_zeta_coefficients(const PurempQuadraticZeta *z, size_t through);
/* Count ideals of one norm from count <= 2^20 borrowed prime/exponent
 * pairs. Primes must be strictly increasing and exponents positive.
 * For norm one, count is zero and both arrays may be NULL. */
PurempInt *puremp_quadratic_zeta_coefficient_from_prime_powers(const PurempQuadraticZeta *z,
    const uint64_t *primes, const uint64_t *exponents, size_t count);
PurempInt *puremp_quadratic_zeta_summatory(const PurempQuadraticZeta *z, uint64_t through);
PurempRat *puremp_quadratic_zeta_at_nonpositive(const PurempQuadraticZeta *z, uint64_t n);

/* A plan owns its character sums independently of z, and accepts
 * n <= through <= 2^56. Larger endpoints give NULL. */
typedef struct PurempQuadraticIdealPlan PurempQuadraticIdealPlan;
PurempQuadraticIdealPlan *puremp_quadratic_ideal_plan_new(const PurempQuadraticZeta *z, uint64_t through);
void puremp_quadratic_ideal_plan_free(PurempQuadraticIdealPlan *plan);
int64_t puremp_quadratic_ideal_plan_discriminant(const PurempQuadraticIdealPlan *plan); /* 0 on error */
uint64_t puremp_quadratic_ideal_plan_through(const PurempQuadraticIdealPlan *plan); /* UINT64_MAX on error */
PurempInt *puremp_quadratic_ideal_plan_summatory(const PurempQuadraticIdealPlan *plan, uint64_t n);

/* At s=1, zeta_K(s) = residue/(s-1) + finite_part + O(s-1).
 * The Euler-Kronecker constant equals finite_part / residue.
 * The completion multiplies zeta_K(s) by |D|^(s/2) and Gamma_R(s)^2
 * for D > 0 or Gamma_C(s) for D < 0. Its poles are at 0 and 1.
 * Xi multiplies the completion by s*(s-1)/2 and is entire. Both
 * derivatives are purely imaginary on the critical line. */
/* One row of the regular coefficients c_0,...,c_n at one (n <= 255). */
PurempFMatrix *puremp_quadratic_zeta_laurent(const PurempQuadraticZeta *z, size_t n, uint64_t precision, int rounding);
PurempFloat *puremp_quadratic_zeta_residue(const PurempQuadraticZeta *z, uint64_t precision, int rounding);
PurempFloat *puremp_quadratic_zeta_finite_part(const PurempQuadraticZeta *z, uint64_t precision, int rounding);
PurempFloat *puremp_quadratic_zeta_euler_kronecker(const PurempQuadraticZeta *z, uint64_t precision, int rounding);
PurempFloat *puremp_quadratic_zeta_value(const PurempQuadraticZeta *z, const PurempFloat *s, uint64_t precision, int rounding);
PurempFloat *puremp_quadratic_zeta_derivative(const PurempQuadraticZeta *z, const PurempFloat *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_complex_value(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_complex_derivative(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_completed(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_completed_derivative(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_xi(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);
PurempComplex *puremp_quadratic_zeta_xi_derivative(const PurempQuadraticZeta *z, const PurempComplex *s, uint64_t precision, int rounding);

/* --- Eisenstein series with two primitive real characters ---
 *
 * Weight k is in 1..512 and the parity product must equal (-1)^k.
 * Positive coefficients are sum_{d|n} first(n/d) second(d) d^(k-1).
 * The constant is L(1-k,second)/2 for trivial first, L(0,first)/2
 * for k=1 and trivial second, and zero otherwise. The level is the
 * product of the conductors. Weight two at level one gives -E2/24.
 * All returned handles are independently owned. On error weight and
 * level return zero and is_quasimodular returns -1. */
typedef struct PurempEisensteinSeries PurempEisensteinSeries;
PurempEisensteinSeries *puremp_eisenstein_series_new(const PurempCharacter *first, const PurempCharacter *second, uint32_t weight);
void puremp_eisenstein_series_free(PurempEisensteinSeries *f);
uint32_t puremp_eisenstein_series_weight(const PurempEisensteinSeries *f);
uint64_t puremp_eisenstein_series_level(const PurempEisensteinSeries *f);
int puremp_eisenstein_series_is_quasimodular(const PurempEisensteinSeries *f);
PurempCharacter *puremp_eisenstein_series_first_character(const PurempEisensteinSeries *f);
PurempCharacter *puremp_eisenstein_series_second_character(const PurempEisensteinSeries *f);
PurempRat *puremp_eisenstein_series_constant_term(const PurempEisensteinSeries *f);
/* n=0 gives the constant. After removing factors <=65536 the remaining
 * cofactor must be one or prime. The positive table supports through
 * <=1048576. The full q-expansion supports through <=65536. */
PurempRat *puremp_eisenstein_series_coefficient(const PurempEisensteinSeries *f, size_t n);
PurempDirichletSeries *puremp_eisenstein_series_coefficients(const PurempEisensteinSeries *f, size_t through);
PurempQExpansion *puremp_eisenstein_series_q_expansion(const PurempEisensteinSeries *f, size_t through);
PurempEulerFactor *puremp_eisenstein_series_euler_factor(const PurempEisensteinSeries *f, size_t p);

/* --- Level-one modular forms ---
 *
 * A basis has fixed weight up to 512 and inclusive upper exponent up to
 * 8192. Forms are indexed starting at zero. Coordinates use one rational
 * row with as many entries as the dimension. Decomposition checks the
 * supplied coefficients. Hecke matrices record basis images in columns.
 */
typedef struct PurempModularFormBasis PurempModularFormBasis;
PurempModularFormBasis *puremp_modular_form_basis_new(uint32_t weight, size_t through);
void puremp_modular_form_basis_free(PurempModularFormBasis *b);
/* Weight gives UINT32_MAX on error. Dimension and through give SIZE_MAX. */
uint32_t puremp_modular_form_basis_weight(const PurempModularFormBasis *b);
size_t puremp_modular_form_basis_dimension(const PurempModularFormBasis *b);
size_t puremp_modular_form_basis_through(const PurempModularFormBasis *b);
PurempQExpansion *puremp_modular_form_basis_form(const PurempModularFormBasis *b, size_t index);
PurempQExpansion *puremp_modular_form_basis_compose(const PurempModularFormBasis *b, const PurempMatrix *row);
PurempMatrix *puremp_modular_form_basis_decompose(const PurempModularFormBasis *b, const PurempQExpansion *f);
PurempMatrix *puremp_modular_form_basis_hecke_matrix(const PurempModularFormBasis *b, size_t m);

/* The cusp basis omits the constant-term vector. Its dimension gives
 * SIZE_MAX on error. Cusp Hecke operators accept 1 <= m <= 65536 at any
 * basis precision. The matrix has integral entries. The characteristic
 * polynomial det(XI - T_m) is one row in ascending degree order.
 * For prime p <= 65536, the local denominator is det(I - T_p X + p^(k-1) X^2 I).
 * A zero-dimensional space gives a 0 by 0 matrix and both polynomials are one. */
size_t puremp_modular_form_basis_cusp_dimension(const PurempModularFormBasis *b);
PurempInt *puremp_modular_form_basis_cusp_hecke_trace(const PurempModularFormBasis *b, size_t m);
/* Owned integral series of Tr(T_n), n=1..through, with through <= 65536. */
PurempDirichletSeries *puremp_modular_form_basis_cusp_hecke_traces(const PurempModularFormBasis *b, size_t through);
/* Tr(T_m T_n) accepts m and n independently from 1 through 65536.
 * Power traces are one row of Tr(T_m^j), j=0..through, starting with
 * the dimension. The upper exponent is at most 65536. */
PurempInt *puremp_modular_form_basis_cusp_hecke_product_trace(const PurempModularFormBasis *b, size_t m, size_t n);
PurempMatrix *puremp_modular_form_basis_cusp_hecke_power_traces(const PurempModularFormBasis *b, size_t m, size_t through);
PurempMatrix *puremp_modular_form_basis_cusp_hecke_matrix(const PurempModularFormBasis *b, size_t m);
PurempMatrix *puremp_modular_form_basis_cusp_hecke_polynomial(const PurempModularFormBasis *b, size_t m);
PurempEulerFactor *puremp_modular_form_basis_cusp_euler_factor(const PurempModularFormBasis *b, size_t p);

/* --- Level-one cusp forms and critical L-values ---
 *
 * discriminant constructs Ramanujan's weight-12 Delta. The basis constructor
 * requires a positive even weight k and zero constant term. It returns the
 * cusp form in that basis matching the supplied prefix. Weight gives
 * UINT32_MAX on error. The root number is (-1)^(k/2), or zero on error.
 */
typedef struct PurempLevelOneCuspForm PurempLevelOneCuspForm;
PurempLevelOneCuspForm *puremp_level_one_cusp_form_discriminant(void);
PurempLevelOneCuspForm *puremp_modular_form_basis_cusp_form(const PurempModularFormBasis *b, const PurempQExpansion *f);
/* The form with Fourier coefficients Tr(T_n), for positive even weight. */
PurempLevelOneCuspForm *puremp_modular_form_basis_cusp_trace_form(const PurempModularFormBasis *b);
void puremp_level_one_cusp_form_free(PurempLevelOneCuspForm *f);
uint32_t puremp_level_one_cusp_form_weight(const PurempLevelOneCuspForm *f);
int puremp_level_one_cusp_form_root_number(const PurempLevelOneCuspForm *f);
PurempQExpansion *puremp_level_one_cusp_form_q_expansion(const PurempLevelOneCuspForm *f, size_t through);
/* One coefficient, including n=0. Every prime divisor of n must be <=65536. */
PurempRat *puremp_level_one_cusp_form_coefficient(const PurempLevelOneCuspForm *f, size_t n);
/* T_m f for 1 <= m <= 65536. The result can be expanded independently. */
PurempLevelOneCuspForm *puremp_level_one_cusp_form_hecke(const PurempLevelOneCuspForm *f, size_t m);
/* Critical integers satisfy 1 <= s < k. Completion multiplies L(f,s) by
 * Gamma(s)/(2*pi)^s. Each batch is an owned one-row floating matrix with
 * the value at s in column s-1. Precision is 1 through 4096 bits. */
PurempFloat *puremp_level_one_cusp_form_l(const PurempLevelOneCuspForm *f, uint32_t s, uint64_t precision, int rounding);
PurempFloat *puremp_level_one_cusp_form_completed_l(const PurempLevelOneCuspForm *f, uint32_t s, uint64_t precision, int rounding);
PurempFMatrix *puremp_level_one_cusp_form_critical_values(const PurempLevelOneCuspForm *f, uint64_t precision, int rounding);
PurempFMatrix *puremp_level_one_cusp_form_completed_critical_values(const PurempLevelOneCuspForm *f, uint64_t precision, int rounding);

/* --- Exact normalized level-one Hecke eigenforms ---
 *
 * Requires nonzero cusp dimension d. Each root a of the monic
 * characteristic polynomial chi of T_2 gives a normalized eigenform
 * with nth coefficient N_n(a) / chi'(a). The roots are certified simple.
 * Returned handles are independently owned. Weight gives UINT32_MAX
 * on error. Dimension and through give SIZE_MAX on error.
 *
 * Polynomial rows are in ascending degree order. The polynomial chi
 * has d+1 entries. Its derivative and each numerator have d entries,
 * with trailing zeros included. The coordinate matrix has d rows in
 * cusp basis order. The Fourier table has rows 0 through the basis
 * order, starting with a zero row. Individual N_n are available for
 * every n with prime divisors <=65536, even beyond the stored table.
 */
typedef struct PurempHeckeEigenforms PurempHeckeEigenforms;
PurempHeckeEigenforms *puremp_modular_form_basis_cusp_eigenforms(const PurempModularFormBasis *b);
void puremp_hecke_eigenforms_free(PurempHeckeEigenforms *f);
uint32_t puremp_hecke_eigenforms_weight(const PurempHeckeEigenforms *f);
size_t puremp_hecke_eigenforms_dimension(const PurempHeckeEigenforms *f);
size_t puremp_hecke_eigenforms_through(const PurempHeckeEigenforms *f);
PurempMatrix *puremp_hecke_eigenforms_polynomial(const PurempHeckeEigenforms *f);
PurempMatrix *puremp_hecke_eigenforms_denominator(const PurempHeckeEigenforms *f);
PurempMatrix *puremp_hecke_eigenforms_coordinate_numerators(const PurempHeckeEigenforms *f);
PurempMatrix *puremp_hecke_eigenforms_coefficient_numerators(const PurempHeckeEigenforms *f);
PurempMatrix *puremp_hecke_eigenforms_coefficient_numerator(const PurempHeckeEigenforms *f, size_t n);

/* Certified real embeddings in increasing order of the exact T_2 roots.
 * Indices start at zero. The plan owns its exact table. Precision ranges
 * from 1 through 4096 bits. All nonempty spaces through weight 512 fit.
 * Scalar getters use the same sentinels as above, with zero for precision.
 * A null pointer signals failure, including unresolved rounding. The
 * interval encloses the coefficient with tight directed endpoints.
 * Conjugates returns a 1 x d row for a single Fourier index n. */
typedef struct PurempHeckeEmbeddings PurempHeckeEmbeddings;
PurempHeckeEmbeddings *puremp_hecke_eigenforms_real_embeddings(const PurempHeckeEigenforms *f, uint64_t precision);
void puremp_hecke_embeddings_free(PurempHeckeEmbeddings *p);
uint32_t puremp_hecke_embeddings_weight(const PurempHeckeEmbeddings *p);
size_t puremp_hecke_embeddings_dimension(const PurempHeckeEmbeddings *p);
size_t puremp_hecke_embeddings_through(const PurempHeckeEmbeddings *p);
uint64_t puremp_hecke_embeddings_precision(const PurempHeckeEmbeddings *p);
PurempFloat *puremp_hecke_embeddings_eigenvalue(const PurempHeckeEmbeddings *p, size_t index, int rounding);
PurempFloat *puremp_hecke_embeddings_coefficient(const PurempHeckeEmbeddings *p, size_t index, size_t n, int rounding);
PurempInterval *puremp_hecke_embeddings_coefficient_interval(const PurempHeckeEmbeddings *p, size_t index, size_t n);
PurempFMatrix *puremp_hecke_embeddings_conjugates(const PurempHeckeEmbeddings *p, size_t n, int rounding);

/* --- Exact Manin relations and critical period ratios ---
 *
 * Even weights from 2 through 128 are supported. The odd and even
 * systems have integral entries and one column per critical integer of
 * the indicated parity, in increasing order. Each kernel is a rational
 * matrix with one basis vector per row and the same number of columns as
 * its system. The weight accessors return UINT32_MAX on error.
 */
typedef struct PurempManinRelations PurempManinRelations;
typedef struct PurempCriticalPeriods PurempCriticalPeriods;
PurempManinRelations *puremp_manin_relations_new(uint32_t weight);
void puremp_manin_relations_free(PurempManinRelations *a);
uint32_t puremp_manin_relations_weight(const PurempManinRelations *a);
PurempMatrix *puremp_manin_relations_odd(const PurempManinRelations *a);
PurempMatrix *puremp_manin_relations_even(const PurempManinRelations *a);
PurempMatrix *puremp_manin_relations_odd_kernel(const PurempManinRelations *a);
PurempMatrix *puremp_manin_relations_even_kernel(const PurempManinRelations *a);

/* The form must be a nonzero rational T_2 eigenform with uniquely
 * determined ratios. Completed values use Lambda(f,s) = Gamma(s) L(f,s)
 * / (2*pi)^s. Ratios divide by Lambda(f,1) at odd s and Lambda(f,2)
 * at even s. The ratios row starts with s = 1. Quotients require equal
 * parity and nonzero denominators. The scaled quotient returns
 * L(f,s) / ((2*pi)^(s-t) L(f,t)). */
PurempCriticalPeriods *puremp_level_one_cusp_form_critical_periods(const PurempLevelOneCuspForm *f);
void puremp_critical_periods_free(PurempCriticalPeriods *a);
uint32_t puremp_critical_periods_weight(const PurempCriticalPeriods *a);
PurempInt *puremp_critical_periods_t2_eigenvalue(const PurempCriticalPeriods *a);
PurempMatrix *puremp_critical_periods_ratios(const PurempCriticalPeriods *a);
PurempRat *puremp_critical_periods_ratio(const PurempCriticalPeriods *a, uint32_t s);
PurempRat *puremp_critical_periods_quotient(const PurempCriticalPeriods *a, uint32_t s, uint32_t t);
PurempRat *puremp_critical_periods_scaled_l_quotient(const PurempCriticalPeriods *a, uint32_t s, uint32_t t);
/* Normalized period polynomial parts in increasing powers, one row each.
 * Even terms are divided by i*Lambda(f,1), odd terms by Lambda(f,2).
 * Trailing zero coefficients are omitted. */
PurempMatrix *puremp_critical_periods_even_polynomial(const PurempCriticalPeriods *a);
PurempMatrix *puremp_critical_periods_odd_polynomial(const PurempCriticalPeriods *a);

/* Hecke translates apply to any rational cusp form of even weight
 * 2 <= k <= 128. For cusp dimension d, the matrix has k-1 rows and d
 * columns. Row s-1 gives the coefficients of g in ascending powers
 * of T_2 applied to f. Then Lambda(f,s) equals Lambda(g,1) at odd s
 * and Lambda(g,2) at even s. The T_2 matrix is d by d. All returned
 * objects are independently owned. Weight gives UINT32_MAX on error
 * and dimension gives SIZE_MAX. */
typedef struct PurempHeckePeriodRelations PurempHeckePeriodRelations;
PurempHeckePeriodRelations *puremp_hecke_period_relations_new(uint32_t weight);
void puremp_hecke_period_relations_free(PurempHeckePeriodRelations *h);
uint32_t puremp_hecke_period_relations_weight(const PurempHeckePeriodRelations *h);
size_t puremp_hecke_period_relations_dimension(const PurempHeckePeriodRelations *h);
PurempMatrix *puremp_hecke_period_relations_t2_matrix(const PurempHeckePeriodRelations *h);
PurempMatrix *puremp_hecke_period_relations_matrix(const PurempHeckePeriodRelations *h);
PurempMatrix *puremp_hecke_period_relations_coefficients(const PurempHeckePeriodRelations *h, uint32_t s);
PurempLevelOneCuspForm *puremp_hecke_period_relations_reference_form(const PurempHeckePeriodRelations *h,
    const PurempLevelOneCuspForm *f, uint32_t s);

/* The bounds must be ordered. They are rounded outward. Infinite endpoints
 * are allowed for unbounded real intervals. Precision is a positive bit count. */
PurempInterval *puremp_interval_new(const PurempFloat *lo, const PurempFloat *hi, uint64_t precision);
void puremp_interval_free(PurempInterval *a);
PurempFloat *puremp_interval_lower(const PurempInterval *a);
PurempFloat *puremp_interval_upper(const PurempInterval *a);
uint64_t puremp_interval_precision(const PurempInterval *a); /* 0 for NULL */
int puremp_interval_contains(const PurempInterval *a, const PurempFloat *x); /* 1 or 0, -1 for NULL */
PurempInterval *puremp_interval_add(const PurempInterval *a, const PurempInterval *b);
PurempInterval *puremp_interval_sub(const PurempInterval *a, const PurempInterval *b);
PurempInterval *puremp_interval_mul(const PurempInterval *a, const PurempInterval *b);
PurempInterval *puremp_interval_div(const PurempInterval *a, const PurempInterval *b); /* NULL if b contains 0 */
PurempInterval *puremp_interval_sqrt(const PurempInterval *a); /* Nonnegative part only */
/* Outward-rounded powers on finite intervals. The scalar power domain
 * must hold over the whole interval, including both endpoints. */
PurempInterval *puremp_interval_powi(const PurempInterval *a, int64_t n);
PurempInterval *puremp_interval_pow_ratio(const PurempInterval *a, int64_t n, uint32_t d);
PurempInterval *puremp_interval_exp(const PurempInterval *a);
PurempInterval *puremp_interval_ln(const PurempInterval *a); /* Requires a strictly positive lower bound */
PurempInterval *puremp_interval_sin(const PurempInterval *a);
PurempInterval *puremp_interval_cos(const PurempInterval *a);
PurempInterval *puremp_interval_tan(const PurempInterval *a); /* NULL across a pole */

/* Enclose Hardy Z or its derivative on a height interval in [-65536,65536].
 * For a certified critical-line zero, supply a sign-changing bracket and
 * a positive absolute tolerance. The returned interval contains at least
 * one zero and has width at most the tolerance. On success unique is 1 if
 * uniqueness in the returned interval was proved and 0 otherwise. The
 * evaluation count includes function and derivative calls. Either output
 * pointer may be NULL. Failure returns NULL and leaves both outputs intact.
 */
PurempInterval *puremp_interval_hardy_z(const PurempInterval *t);
PurempInterval *puremp_interval_hardy_z_derivative(const PurempInterval *t);
PurempInterval *puremp_interval_hardy_z_zero(const PurempInterval *t, const PurempFloat *tolerance,
    size_t budget, int *unique, size_t *evaluations);

/* Isolate every zero of Hardy Z in t, allowing equal endpoint signs.
 * The list is sorted and the intervals are strictly disjoint. Each encloses
 * one simple zero with width at most the positive finite tolerance. The budget
 * counts evaluations of Z and its derivative. A non-NULL empty list proves
 * there are no zeros. Failure returns NULL without partial results.
 * Each zero-based get returns an independent copy. The copy remains
 * valid after freeing the list. Free each copy with puremp_interval_free. */
PurempIntervalList *puremp_interval_hardy_z_zeros(const PurempInterval *t,
    const PurempFloat *tolerance, size_t budget);
/* The character variants use the same budgets and output conventions as
 * the corresponding interval methods. */
PurempInterval *puremp_character_hardy_z_interval(const PurempCharacter *c, const PurempInterval *t);
PurempInterval *puremp_character_hardy_z_derivative_interval(const PurempCharacter *c, const PurempInterval *t);
PurempInterval *puremp_character_hardy_z_zero(const PurempCharacter *c, const PurempInterval *t, const PurempFloat *tolerance,
                                             size_t budget, int *unique, size_t *evaluations);
PurempIntervalList *puremp_character_hardy_z_zeros(const PurempCharacter *c, const PurempInterval *t,
                                                  const PurempFloat *tolerance, size_t budget);
size_t puremp_interval_list_len(const PurempIntervalList *list); /* SIZE_MAX for NULL */
PurempInterval *puremp_interval_list_get(const PurempIntervalList *list, size_t index); /* NULL on error */
void puremp_interval_list_free(PurempIntervalList *list);

/* Exact matrices. Pass rows*cols rational handles in row-major order,
 * or NULL for zero entries. Dimension and rank queries return SIZE_MAX
 * on a null handle. Coordinates are zero-based. */
PurempMatrix *puremp_matrix_new(size_t rows, size_t cols, const PurempRat *const *data, size_t count);
/* Direct integer constructors use the same layout. All inputs are
 * borrowed for the duration of the call and copied into the matrix. */
PurempMatrix *puremp_matrix_from_i64(size_t rows, size_t cols, const int64_t *data, size_t count);
PurempMatrix *puremp_matrix_from_ints(size_t rows, size_t cols, const PurempInt *const *data, size_t count);
void puremp_matrix_free(PurempMatrix *a);
size_t puremp_matrix_rows(const PurempMatrix *a);
size_t puremp_matrix_cols(const PurempMatrix *a);
size_t puremp_matrix_rank(const PurempMatrix *a);
PurempRat *puremp_matrix_get(const PurempMatrix *a, size_t row, size_t col);
/* An owned integer copy, or NULL for a nonintegral value or invalid index. */
PurempInt *puremp_matrix_get_integer(const PurempMatrix *a, size_t row, size_t col);
PurempRat *puremp_matrix_determinant(const PurempMatrix *a);
PurempMatrix *puremp_matrix_inverse(const PurempMatrix *a);
PurempMatrix *puremp_matrix_transpose(const PurempMatrix *a);
PurempMatrix *puremp_matrix_add(const PurempMatrix *a, const PurempMatrix *b);
PurempMatrix *puremp_matrix_sub(const PurempMatrix *a, const PurempMatrix *b);
PurempMatrix *puremp_matrix_mul(const PurempMatrix *a, const PurempMatrix *b);

/* Exact rectangular systems. Each successful matrix output is owned
 * separately and freed with puremp_matrix_free. Errors return NULL
 * (SIZE_MAX for skeleton_indices) and leave output slots untouched.
 * Optional index buffers have capacity entries each. Allocate at least
 * min(rows, cols) to accommodate any rank. Index buffers and output
 * slots must be disjoint from each other and the inputs. */
PurempMatrix *puremp_matrix_rref(const PurempMatrix *a, size_t *pivots,
                                 size_t capacity, size_t *rank); /* both outputs optional */
/* Copy the original row and column indices of a nonsingular maximal
 * minor. Either buffer may be NULL. Returns the rank. */
size_t puremp_matrix_skeleton_indices(const PurempMatrix *a, size_t *rows,
                                      size_t *cols, size_t capacity);
PurempMatrix *puremp_matrix_image_basis(const PurempMatrix *a);
PurempMatrix *puremp_matrix_right_kernel_basis(const PurempMatrix *a);
/* A = C R. Returns C and writes R to the required coordinates slot. */
PurempMatrix *puremp_matrix_rank_factorization(const PurempMatrix *a, PurempMatrix **coordinates);
/* Return the image basis and write a right kernel basis to the required slot. */
PurempMatrix *puremp_matrix_image_and_kernel(const PurempMatrix *a, PurempMatrix **kernel);
/* Return the unique solution of A X = B, or NULL otherwise. */
PurempMatrix *puremp_matrix_solve_columns(const PurempMatrix *a, const PurempMatrix *b);
/* Return P and write K to the required kernel slot. X = P + K Z. */
PurempMatrix *puremp_matrix_solve_affine(const PurempMatrix *a, const PurempMatrix *b, PurempMatrix **kernel);

/* Spectral operations on square matrices. Lengths are ascending.
 * Non-null output buffers must be disjoint from inputs and each other.
 * Capacity equal to the dimension always suffices. Output slots are
 * optional and are left untouched on failure. */
size_t puremp_matrix_jordan_block_lengths(const PurempMatrix *a, const PurempRat *eigenvalue,
                                          size_t *lengths, size_t capacity); /* count or SIZE_MAX */
PurempMatrix *puremp_matrix_jordan_chains(const PurempMatrix *a, const PurempRat *eigenvalue,
                                         size_t *lengths, size_t capacity, size_t *count);
PurempMatrix *puremp_matrix_spectral_projector(const PurempMatrix *a, const PurempRat *eigenvalue);
PurempMatrix *puremp_matrix_drazin_inverse(const PurempMatrix *a, size_t *index);
PurempMatrix *puremp_matrix_group_inverse(const PurempMatrix *a); /* NULL for index > 1 */

/* Unique solutions over the rationals. Return NULL for incompatible
 * dimensions or a singular operator. A and B must be square.
 * In order the equations are AX + XB = C, X - AXB = C,
 * AX + X transpose(A) + Q = 0, and X = AX transpose(A) + Q. */
PurempMatrix *puremp_matrix_solve_sylvester(const PurempMatrix *a, const PurempMatrix *b, const PurempMatrix *c);
PurempMatrix *puremp_matrix_solve_stein(const PurempMatrix *a, const PurempMatrix *b, const PurempMatrix *c);
PurempMatrix *puremp_matrix_solve_continuous_lyapunov(const PurempMatrix *a, const PurempMatrix *q);
PurempMatrix *puremp_matrix_solve_discrete_lyapunov(const PurempMatrix *a, const PurempMatrix *q);

/* Polynomial inputs and results are single columns in ascending order
 * of degree. An empty column represents zero. All require square A.
 * The characteristic polynomial also requires A to be nonempty.
 * A singular q(A) returns NULL, even for a removable singularity.
 * E and G have the shape of A. Derivatives hold coefficients fixed. */
PurempMatrix *puremp_matrix_characteristic_polynomial(const PurempMatrix *a);
PurempMatrix *puremp_matrix_minimal_polynomial(const PurempMatrix *a);
PurempMatrix *puremp_matrix_minimal_polynomial_on(const PurempMatrix *a, const PurempMatrix *b);
PurempMatrix *puremp_matrix_evaluate_polynomial(const PurempMatrix *a, const PurempMatrix *p);
PurempMatrix *puremp_matrix_apply_polynomial(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *b);
PurempMatrix *puremp_matrix_evaluate_rational_function(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *q);
PurempMatrix *puremp_matrix_polynomial_jvp(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *e);
PurempMatrix *puremp_matrix_polynomial_vjp(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *g);
PurempMatrix *puremp_matrix_rational_function_jvp(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *q, const PurempMatrix *e);
PurempMatrix *puremp_matrix_rational_function_vjp(const PurempMatrix *a, const PurempMatrix *p, const PurempMatrix *q, const PurempMatrix *g);

/* Exact minimum-norm fits with any number of observation columns.
 * Weights form a nonnegative column of length rows(A). They multiply
 * squared residuals directly. The penalty is lambda^2 times the squared
 * Frobenius norm of X, with lambda >= 0. */
PurempMatrix *puremp_matrix_pseudoinverse(const PurempMatrix *a);
PurempMatrix *puremp_matrix_column_projector(const PurempMatrix *a);
PurempMatrix *puremp_matrix_row_projector(const PurempMatrix *a);
PurempMatrix *puremp_matrix_leverage_scores(const PurempMatrix *a); /* rows(A) x 1 */
PurempMatrix *puremp_matrix_least_squares(const PurempMatrix *a, const PurempMatrix *b);
PurempMatrix *puremp_matrix_ridge_least_squares(const PurempMatrix *a, const PurempMatrix *b,
                                                const PurempRat *lambda);
PurempMatrix *puremp_matrix_weighted_least_squares(const PurempMatrix *a, const PurempMatrix *b,
                                                   const PurempMatrix *weights);
PurempMatrix *puremp_matrix_weighted_ridge_least_squares(const PurempMatrix *a, const PurempMatrix *b,
                                                         const PurempMatrix *weights, const PurempRat *lambda);

/* Integer lattice operations. Each row is one generator or target. Supply
 * rows*cols integer handles in row-major order. Coordinates start at zero.
 * Dimension queries return SIZE_MAX on NULL. All outputs own their data.
 * Zero and dependent generators are allowed. Widths must match, except
 * that a 0-by-0 matrix leaves the ambient dimension unspecified.
 *
 * threads = 1 selects serial execution, 0 chooses automatically and larger
 * limits require the parallel feature. Enumeration time can be exponential
 * in the lattice rank or the BKZ block size. */
typedef struct PurempIMatrix PurempIMatrix;
typedef struct PurempCvpPlan PurempCvpPlan;
PurempIMatrix *puremp_imatrix_new(size_t rows, size_t cols, const PurempInt *const *data, size_t count);
void puremp_imatrix_free(PurempIMatrix *a);
size_t puremp_imatrix_rows(const PurempIMatrix *a);
size_t puremp_imatrix_cols(const PurempIMatrix *a);
PurempInt *puremp_imatrix_get(const PurempIMatrix *a, size_t row, size_t col);
/* Certified floating-point LLL and BKZ drop dependent rows. */
PurempIMatrix *puremp_imatrix_lll_reduce_fp(const PurempIMatrix *basis, size_t threads);
PurempIMatrix *puremp_imatrix_bkz_reduce(const PurempIMatrix *basis, size_t block_size, size_t threads);
/* Vector results have one row. The shortest-vector result has zero rows
 * for the zero lattice. A single target must have exactly one row. */
PurempIMatrix *puremp_imatrix_shortest_vector(const PurempIMatrix *basis, size_t threads);
PurempIMatrix *puremp_imatrix_closest_vector(const PurempIMatrix *basis, const PurempIMatrix *target,
                                            size_t threads);
/* Babai's nearest-plane approximation returns one nearby lattice vector.
 * Both membership tests return 1 for a member, 0 for a nonmember and -1
 * on error, including a target of the wrong shape.
 * Both coordinate queries return one row for a member, zero rows for a
 * nonmember and NULL on error. The width equals the number of basis rows.
 * An empty basis therefore has a 1-by-0 solution for the zero target. */
PurempIMatrix *puremp_imatrix_babai_nearest_plane(const PurempIMatrix *basis, const PurempIMatrix *target);
int puremp_imatrix_lattice_contains(const PurempIMatrix *basis, const PurempIMatrix *target);
/* Coordinates refer to the original rows, even for dependent generators. */
PurempIMatrix *puremp_imatrix_lattice_coordinates(const PurempIMatrix *basis, const PurempIMatrix *target);
/* The plan retains its own reduced basis. The original matrix may be freed
 * immediately. Batch results follow the order of the target rows. */
PurempCvpPlan *puremp_cvp_plan_new(const PurempIMatrix *basis, size_t threads);
void puremp_cvp_plan_free(PurempCvpPlan *plan);
/* Returns an owned copy. Plan coordinates refer to these independent rows. */
PurempIMatrix *puremp_cvp_plan_reduced_basis(const PurempCvpPlan *plan);
PurempIMatrix *puremp_cvp_plan_babai_nearest_plane(const PurempCvpPlan *plan, const PurempIMatrix *target);
int puremp_cvp_plan_contains(const PurempCvpPlan *plan, const PurempIMatrix *target);
PurempIMatrix *puremp_cvp_plan_reduced_coordinates(const PurempCvpPlan *plan, const PurempIMatrix *target);
PurempIMatrix *puremp_cvp_plan_closest_vector(const PurempCvpPlan *plan, const PurempIMatrix *target,
                                             size_t threads);
PurempIMatrix *puremp_cvp_plan_closest_vectors(const PurempCvpPlan *plan, const PurempIMatrix *targets,
                                              size_t threads);

/* Dense floating matrices own copies of their finite inputs. Dimensions,
 * coordinates, count, null errors and ownership follow PurempMatrix.
 * Square solves take a single column. Least squares accepts multiple columns.
 * Statistics use all entries. Precision is in bits. Sweeps limit the SVD. */
PurempFMatrix *puremp_fmatrix_clone(const PurempFMatrix *a);

/* Synchronous vector ODE solver. The initial state and derivatives are
 * n-by-1 columns. Return a new owned matrix or NULL to abort. The solver
 * consumes every callback result. Only borrow t and y during the callback.
 * DOPRI5 takes a NULL Jacobian. SDIRK2 and BDF2 require an n-by-n Jacobian.
 * Result accessors return independent handles. The error is an estimate. */
typedef struct PurempSystemEstimate PurempSystemEstimate;
typedef PurempFMatrix *(*PurempSystemCallback)(const PurempFloat *t, const PurempFMatrix *y, void *context);
PurempSystemEstimate *puremp_solve_system(int method, PurempSystemCallback f,
    PurempSystemCallback jacobian, void *context, const PurempFloat *a, const PurempFloat *b,
    const PurempFMatrix *initial, uint64_t precision, const PurempFloat *tolerance,
    size_t max_evaluations);
PurempFMatrix *puremp_system_estimate_value(const PurempSystemEstimate *e);
PurempFloat *puremp_system_estimate_error(const PurempSystemEstimate *e);
size_t puremp_system_estimate_evaluations(const PurempSystemEstimate *e);
void puremp_system_estimate_free(PurempSystemEstimate *e);
PurempFMatrix *puremp_fmatrix_new(size_t rows, size_t cols, const PurempFloat *const *data, size_t count);
void puremp_fmatrix_free(PurempFMatrix *a);
size_t puremp_fmatrix_rows(const PurempFMatrix *a);
size_t puremp_fmatrix_cols(const PurempFMatrix *a);
uint64_t puremp_fmatrix_precision(const PurempFMatrix *a); /* maximum, 0 if empty or NULL */
PurempFloat *puremp_fmatrix_get(const PurempFMatrix *a, size_t row, size_t col);
PurempFMatrix *puremp_fmatrix_transpose(const PurempFMatrix *a);
/* Copy count consecutive columns beginning at the zero-based index first. */
PurempFMatrix *puremp_fmatrix_columns(const PurempFMatrix *a, size_t first, size_t count);
/* Add and subtract equal shapes. Matrix multiplication requires matching
 * inner dimensions and rounds each exact dot product once. Rounding is
 * 0 through 4 and precision is 1 through 2^30 - 1. Errors return NULL. */
PurempFMatrix *puremp_fmatrix_add(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_sub(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_mul(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision, int rounding);
/* Same thread limits as puremp_float_dot_parallel. */
PurempFMatrix *puremp_fmatrix_mul_parallel(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision, int rounding, size_t threads);
/* Binary interchange. The small formats preserve signed zeros and
 * subnormals. Native overflow gives infinity in IEEE formats and E5M2,
 * NaN in E4M3FN, and an error in FP6 and FP4. Saturation clamps to
 * the largest finite magnitude. FP4 and FP6 reject all NaN inputs. */
enum PurempFloatFormat {
    PUREMP_BINARY64 = 0, PUREMP_BINARY32 = 1, PUREMP_BINARY16 = 2, PUREMP_BFLOAT16 = 3,
    PUREMP_E5M2 = 4, PUREMP_E4M3FN = 5, PUREMP_E3M2 = 6, PUREMP_E2M3 = 7, PUREMP_E2M1 = 8
};
enum PurempFloatOverflow { PUREMP_OVERFLOW_NATIVE = 0, PUREMP_OVERFLOW_SATURATE = 1 };
/* Encode writes one pattern on success (1), leaving bits untouched on failure (0).
 * Decode rejects excess bits. Quantize returns a decoded value at the target precision. */
int puremp_float_encode(const PurempFloat *x, int format, int rounding, int overflow, uint64_t *bits);
PurempFloat *puremp_float_decode(int format, uint64_t bits);
PurempFloat *puremp_float_quantize(const PurempFloat *x, int format, int rounding, int overflow);

/* Microscaling matrices store 32 finite FP4, FP6 or FP8 values per
 * block. The original quantize requires a positive multiple of 32 columns. Supply
 * one E8M0 byte per block (0..254), or NULL, 0 for automatic scales.
 * Each scale byte represents 2^(byte-127). Quantization saturates. */
typedef struct PurempMxMatrix PurempMxMatrix;
PurempMxMatrix *puremp_mxmatrix_quantize(const PurempFMatrix *x, int format,
    const uint8_t *scales, size_t count, int rounding);
/* Any positive column count. A short final block in each row takes a
 * separate scale. The interleaved format pads unused codes with zeros. */
PurempMxMatrix *puremp_mxmatrix_quantize_padded(const PurempFMatrix *x, int format,
    const uint8_t *scales, size_t count, int rounding);
void puremp_mxmatrix_free(PurempMxMatrix *x);
size_t puremp_mxmatrix_rows(const PurempMxMatrix *x); /* SIZE_MAX on NULL */
size_t puremp_mxmatrix_cols(const PurempMxMatrix *x); /* scalar columns, SIZE_MAX on NULL */
size_t puremp_mxmatrix_byte_len(const PurempMxMatrix *x); /* SIZE_MAX on NULL */
int puremp_mxmatrix_format(const PurempMxMatrix *x); /* -1 on NULL */
/* Concatenate blocks in row-major order. Each is a scale byte then 32
 * fields packed least significant bit first. Length must match exactly.
 * Writing returns 1 on success or 0 on error with the output untouched. */
PurempMxMatrix *puremp_mxmatrix_from_bytes(int format, size_t rows, size_t cols,
    const uint8_t *data, size_t len);
int puremp_mxmatrix_to_bytes(const PurempMxMatrix *x, uint8_t *out, size_t len);
/* Separate row-major elements [rows,cols] and E8M0 scales [rows,ceil(cols/32)].
 * Packed codes form a single low-bit-first stream with zero final padding.
 * Bytes uses one byte per element with unused high bits zero. Writers
 * require the exact length and return 1 on success or 0 without writing. */
enum PurempMxPacking { PUREMP_MX_PACKED = 0, PUREMP_MX_BYTES = 1 };
PurempMxMatrix *puremp_mxmatrix_from_planes(int format, size_t rows, size_t cols, int packing,
    const uint8_t *elements, size_t len, const uint8_t *scales, size_t count);
size_t puremp_mxmatrix_blocks_per_row(const PurempMxMatrix *x); /* SIZE_MAX on NULL */
size_t puremp_mxmatrix_element_byte_len(const PurempMxMatrix *x, int packing); /* SIZE_MAX on error */
int puremp_mxmatrix_write_elements(const PurempMxMatrix *x, int packing, uint8_t *out, size_t len);
int puremp_mxmatrix_write_scales(const PurempMxMatrix *x, uint8_t *out, size_t len);
PurempFMatrix *puremp_mxmatrix_decode(const PurempMxMatrix *x);
/* X W^T, one rounding per result. Thread limits follow puremp_fmatrix_mul_parallel. */
PurempFMatrix *puremp_mxmatrix_matmul_transposed(const PurempMxMatrix *x,
    const PurempMxMatrix *weights, uint64_t precision, int rounding, size_t threads);

/* Joint scalar evaluations return one row [value, derivative]. */
PurempFMatrix *puremp_float_silu_and_derivative(const PurempFloat *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_gelu_and_derivative(const PurempFloat *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_float_binary_cross_entropy_with_logits_and_gradient(
    const PurempFloat *x, const PurempFloat *target, uint64_t precision, int rounding);

/* Each row is an independent nonempty vector. Paired inputs must have
 * the same shape. JVP applies the Jacobian to a direction v. Reductions
 * return one column. All probabilities use logits. Logarithmic losses
 * are in nats.
 * Errors (including an uncertified result) return NULL. */
PurempFMatrix *puremp_fmatrix_softmax(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_log_softmax(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_jvp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_log_softmax_jvp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
/* Apply the transposed log-softmax Jacobian to upstream derivatives. */
PurempFMatrix *puremp_fmatrix_log_softmax_vjp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_entropy(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_kl_divergence(const PurempFMatrix *x, const PurempFMatrix *y, uint64_t precision, int rounding);
/* The first column holds entropy or KL divergence. The remaining
 * columns hold the gradient with respect to x, then y if present. */
PurempFMatrix *puremp_fmatrix_softmax_entropy_with_gradient(const PurempFMatrix *x,
    uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_kl_divergence_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
/* Symmetric comparisons of softmax distributions. Each result row
 * holds the value, optionally followed by all dx and then all dy.
 * Jensen-Shannon divergence and Bhattacharyya distance use nats.
 * Squared Hellinger distance equals one minus the coefficient.
 * Total variation chooses zero for the derivative of abs at zero. */
PurempFMatrix *puremp_fmatrix_softmax_jensen_shannon_divergence(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_jensen_shannon_divergence_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_squared_hellinger_distance(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_squared_hellinger_distance_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_bhattacharyya_distance(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_bhattacharyya_distance_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_bhattacharyya_coefficient(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_bhattacharyya_coefficient_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_triangular_discrimination(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_triangular_discrimination_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_total_variation_distance(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_total_variation_distance_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);
/* Supply one zero-based target per row. The gradient variant returns
 * [loss, dloss/dx_0, ..., dloss/dx_(n-1)] for each row. */
PurempFMatrix *puremp_fmatrix_softmax_cross_entropy(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_cross_entropy_with_gradient(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
/* Sparse probability transforms and their Fenchel-Young losses.
 * Each loss uses the same target and gradient layout as cross-entropy.
 * At a support boundary sparsemax_jvp returns NULL. The directional
 * derivative from the right remains defined. */
PurempFMatrix *puremp_fmatrix_sparsemax(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_sparsemax_jvp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_sparsemax_directional_derivative(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_entmax15(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_entmax15_jvp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_sparsemax_loss(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_sparsemax_loss_with_gradient(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_entmax15_loss(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_entmax15_loss_with_gradient(const PurempFMatrix *x,
    const size_t *targets, size_t count, uint64_t precision, int rounding);
/* Soft labels. Nonnegative weights must match the logits in shape
 * and have positive row sums. The gradient form appends one column
 * per class after the loss column. */
PurempFMatrix *puremp_fmatrix_softmax_weighted_cross_entropy(const PurempFMatrix *x,
    const PurempFMatrix *weights, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_softmax_weighted_cross_entropy_with_gradient(const PurempFMatrix *x,
    const PurempFMatrix *weights, uint64_t precision, int rounding);
/* Nonnegative epsilon goes inside the square root. Every denominator must be positive. */
PurempFMatrix *puremp_fmatrix_layer_norm(const PurempFMatrix *x, const PurempFloat *epsilon, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_layer_norm_jvp(const PurempFMatrix *x, const PurempFMatrix *v,
    const PurempFloat *epsilon, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_rms_norm(const PurempFMatrix *x, const PurempFloat *epsilon, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_rms_norm_jvp(const PurempFMatrix *x, const PurempFMatrix *v,
    const PurempFloat *epsilon, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_l2_normalize(const PurempFMatrix *x, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_l2_normalize_jvp(const PurempFMatrix *x, const PurempFMatrix *v, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_cosine_similarity(const PurempFMatrix *x, const PurempFMatrix *y, uint64_t precision, int rounding);
/* Each result row contains similarity followed by the x and y gradients. */
PurempFMatrix *puremp_fmatrix_cosine_similarity_with_gradients(const PurempFMatrix *x,
    const PurempFMatrix *y, uint64_t precision, int rounding);

/* Rows are queries, keys and values. With mask=NULL and count=0 use
 * SIZE_MAX for full attention, or a prefix length for causal attention
 * (query i sees keys j <= i + causal_offset). An explicit mask requires
 * causal_offset=SIZE_MAX and one byte per (query,key) in row-major order,
 * 1 for visible or 0 for hidden. Each query must see at least one key.
 * Fused attention rounds the final output once per entry. Use threads=0
 * for automatic scheduling or 1 for serial. Larger values need parallel. */
PurempFMatrix *puremp_fmatrix_attention_weights(const PurempFMatrix *queries, const PurempFMatrix *keys,
    const uint8_t *mask, size_t count, size_t causal_offset, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_scaled_dot_product_attention(const PurempFMatrix *queries,
    const PurempFMatrix *keys, const PurempFMatrix *values, const uint8_t *mask, size_t count,
    size_t causal_offset, uint64_t precision, int rounding, size_t threads);

/* Reusable, immutable keys and values. The inputs can be released
 * after construction. Mask and thread arguments follow the same rules
 * as above. A causal window includes the current position and at most
 * width-1 previous positions. Zero width is invalid. */
typedef struct PurempAttentionPlan PurempAttentionPlan;
PurempAttentionPlan *puremp_attention_plan_new(const PurempFMatrix *keys, const PurempFMatrix *values);
void puremp_attention_plan_free(PurempAttentionPlan *plan);
/* Both operations return a separate owned plan. Extension appends rows
 * of matching widths. A slice starts at a zero-based index, contains
 * count > 0 rows and numbers those positions from zero. */
PurempAttentionPlan *puremp_attention_plan_extended(const PurempAttentionPlan *plan,
    const PurempFMatrix *keys, const PurempFMatrix *values);
PurempAttentionPlan *puremp_attention_plan_slice(const PurempAttentionPlan *plan,
    size_t start, size_t count);
PurempFMatrix *puremp_attention_plan_weights(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const uint8_t *mask, size_t count, size_t causal_offset,
    uint64_t precision, int rounding);
PurempFMatrix *puremp_attention_plan_weights_parallel(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const uint8_t *mask, size_t count, size_t causal_offset,
    uint64_t precision, int rounding, size_t threads);
PurempFMatrix *puremp_attention_plan_apply(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const uint8_t *mask, size_t count, size_t causal_offset,
    uint64_t precision, int rounding, size_t threads);
PurempFMatrix *puremp_attention_plan_apply_window(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, size_t offset, size_t width, uint64_t precision, int rounding);
PurempFMatrix *puremp_attention_plan_apply_window_parallel(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, size_t offset, size_t width, uint64_t precision, int rounding,
    size_t threads);
/* One row of min(width, key_count) probabilities per query, starting at
 * its oldest visible key and padded on the right with zeros. */
PurempFMatrix *puremp_attention_plan_weights_window(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, size_t offset, size_t width, uint64_t precision, int rounding,
    size_t threads);

/* Directional derivative at fixed mask. Each direction matches its input. */
PurempFMatrix *puremp_fmatrix_scaled_dot_product_attention_jvp(const PurempFMatrix *queries,
    const PurempFMatrix *keys, const PurempFMatrix *values, const PurempFMatrix *dq,
    const PurempFMatrix *dk, const PurempFMatrix *dv, const uint8_t *mask, size_t count,
    size_t causal_offset, uint64_t precision, int rounding);
/* Reverse mode. upstream has the shape of the output. Returns dQ and writes
 * dK and dV to two distinct, required output locations. All three results
 * are owned. A NULL return leaves both output locations untouched. */
PurempFMatrix *puremp_fmatrix_scaled_dot_product_attention_vjp(const PurempFMatrix *queries,
    const PurempFMatrix *keys, const PurempFMatrix *values, const PurempFMatrix *upstream,
    const uint8_t *mask, size_t count, size_t causal_offset, uint64_t precision, int rounding,
    PurempFMatrix **dk, PurempFMatrix **dv);

/* Cached derivatives use the same direction, output and ownership rules
 * as the uncached calls. Key and value directions and gradients always
 * have their full shapes, even for windows. */
PurempFMatrix *puremp_attention_plan_jvp(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const PurempFMatrix *dq, const PurempFMatrix *dk,
    const PurempFMatrix *dv, const uint8_t *mask, size_t count, size_t causal_offset,
    uint64_t precision, int rounding, size_t threads);
PurempFMatrix *puremp_attention_plan_jvp_window(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const PurempFMatrix *dq, const PurempFMatrix *dk,
    const PurempFMatrix *dv, size_t offset, size_t width, uint64_t precision,
    int rounding, size_t threads);
PurempFMatrix *puremp_attention_plan_vjp(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const PurempFMatrix *upstream, const uint8_t *mask,
    size_t count, size_t causal_offset, uint64_t precision, int rounding, size_t threads,
    PurempFMatrix **dk, PurempFMatrix **dv);
PurempFMatrix *puremp_attention_plan_vjp_window(const PurempAttentionPlan *plan,
    const PurempFMatrix *queries, const PurempFMatrix *upstream, size_t offset, size_t width,
    uint64_t precision, int rounding, size_t threads, PurempFMatrix **dk, PurempFMatrix **dv);

/* Matrix functions require square input. The principal real logarithm
 * excludes eigenvalues on the nonpositive real axis. max_steps limits
 * QR steps and square roots separately. A failed evaluation returns NULL. */
PurempFMatrix *puremp_fmatrix_exp(const PurempFMatrix *a, uint64_t precision);
PurempFMatrix *puremp_fmatrix_log(const PurempFMatrix *a, uint64_t precision, size_t max_steps);
/* Principal square root and real powers follow the logarithm branch.
 * Nonnegative diagonal matrices may have zeros for positive powers.
 * Integral exponents must fit int64_t. Negative powers need an inverse. */
PurempFMatrix *puremp_fmatrix_sqrt(const PurempFMatrix *a, uint64_t precision, size_t max_steps);
PurempFMatrix *puremp_fmatrix_powi(const PurempFMatrix *a, int64_t exponent, uint64_t precision);
PurempFMatrix *puremp_fmatrix_pow(const PurempFMatrix *a, const PurempFloat *exponent, uint64_t precision, size_t max_steps);
/* Solve A X + X B = C with square A and B and matching rectangular C. */
PurempFMatrix *puremp_fmatrix_solve_sylvester(const PurempFMatrix *a, const PurempFMatrix *b,
                                            const PurempFMatrix *c, uint64_t precision, size_t max_steps);
PurempFMatrix *puremp_fmatrix_cholesky(const PurempFMatrix *a, uint64_t precision);
PurempFMatrix *puremp_fmatrix_solve(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision);
/* Owned numerical decompositions. A failed calculation or invalid index
 * returns NULL. Accessors allocate independent handles which the caller
 * must free, in any order relative to the decomposition. For m x n input
 * let k = min(m, n). Real QR and SVD are thin. */
typedef struct PurempQr PurempQr;
PurempQr *puremp_fmatrix_qr(const PurempFMatrix *a, uint64_t precision);
void puremp_qr_free(PurempQr *qr);
PurempFMatrix *puremp_qr_q(const PurempQr *qr); /* m x k */
PurempFMatrix *puremp_qr_r(const PurempQr *qr); /* k x n */

typedef struct PurempSvd PurempSvd;
PurempSvd *puremp_fmatrix_svd(const PurempFMatrix *a, uint64_t precision, size_t sweeps);
/* Descending k x 1 values without constructing the singular vectors. */
PurempFMatrix *puremp_fmatrix_singular_values(const PurempFMatrix *a, uint64_t precision, size_t sweeps);
void puremp_svd_free(PurempSvd *svd);
PurempFMatrix *puremp_svd_u(const PurempSvd *svd);  /* m x k */
PurempFMatrix *puremp_svd_singular_values(const PurempSvd *svd); /* k x 1, descending */
PurempFMatrix *puremp_svd_vt(const PurempSvd *svd); /* k x n */

/* For square input, column j holds a right eigenvector for eigenvalue j.
 * Indices are zero-based. Eigenvectors and eigenvalues can be complex. */
typedef struct PurempEigen PurempEigen;
PurempEigen *puremp_fmatrix_eigen(const PurempFMatrix *a, uint64_t precision, size_t max_steps);
void puremp_eigen_free(PurempEigen *eigen);
PurempComplex *puremp_eigen_value(const PurempEigen *eigen, size_t j);
PurempComplex *puremp_eigen_vector(const PurempEigen *eigen, size_t i, size_t j);

/* Verified upper bounds on the residual and solution error in the infinity
 * norm for the stored binary inputs. b must have a single column. */
typedef struct PurempRefined PurempRefined;
PurempRefined *puremp_fmatrix_solve_refined(const PurempFMatrix *a, const PurempFMatrix *b,
                                            uint64_t precision, size_t max_iterations);
void puremp_refined_free(PurempRefined *result);
PurempFMatrix *puremp_refined_solution(const PurempRefined *result);
PurempFloat *puremp_refined_residual_bound(const PurempRefined *result);
PurempFloat *puremp_refined_error_bound(const PurempRefined *result);
size_t puremp_refined_iterations(const PurempRefined *result); /* SIZE_MAX on NULL */

/* Given m x n a and m x s b, fit all s columns with one SVD and return
 * an n x s matrix. Ridge minimizes ||a x - b_j||^2 + lambda^2 ||x||^2.
 * lambda must be finite and nonnegative. Zero selects the minimum-norm fit. */
PurempFMatrix *puremp_fmatrix_least_squares(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision, size_t sweeps);
PurempFMatrix *puremp_fmatrix_ridge_least_squares(const PurempFMatrix *a, const PurempFMatrix *b,
                                                const PurempFloat *lambda, uint64_t precision, size_t sweeps);
PurempFMatrix *puremp_fmatrix_pseudoinverse(const PurempFMatrix *a, uint64_t precision, size_t sweeps);
PurempFloat *puremp_fmatrix_condition_number(const PurempFMatrix *a, uint64_t precision, size_t sweeps);
PurempFloat *puremp_fmatrix_mean(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_mean_square(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_root_mean_square(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_median(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_variance(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_sample_variance(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_std_dev(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_sample_std_dev(const PurempFMatrix *a, uint64_t precision);
PurempFloat *puremp_fmatrix_quantile(const PurempFMatrix *a, const PurempFloat *q, uint64_t precision);

/* Order statistics treat all entries as one row-major sample. Ranks
 * are one-based. Quantile positions q(n-1) are zero-based with nearest
 * ties going to the even index. Inverted CDF chooses the first observation
 * whose cumulative fraction reaches q. Results are independently owned.
 * Invalid handles, method codes, precision or rounding return NULL. */
enum PurempQuantileMethod {
    PUREMP_QUANTILE_LINEAR = 0, PUREMP_QUANTILE_LOWER = 1,
    PUREMP_QUANTILE_HIGHER = 2, PUREMP_QUANTILE_NEAREST = 3,
    PUREMP_QUANTILE_MIDPOINT = 4, PUREMP_QUANTILE_INVERTED_CDF = 5
};
enum PurempTieMethod {
    PUREMP_TIES_AVERAGE = 0, PUREMP_TIES_MINIMUM = 1, PUREMP_TIES_MAXIMUM = 2,
    PUREMP_TIES_DENSE = 3, PUREMP_TIES_ORDINAL = 4
};
/* Batch quantiles have the shape of qs. Ranks have the shape of a. */
PurempFMatrix *puremp_fmatrix_quantiles(const PurempFMatrix *a, const PurempFMatrix *qs, int method, uint64_t precision, int rounding);
PurempFMatrix *puremp_fmatrix_rank_data(const PurempFMatrix *a, int method, uint64_t precision);
PurempFloat *puremp_fmatrix_spearman_correlation(const PurempFMatrix *a, const PurempFMatrix *b, uint64_t precision);

/* Equal-length paired samples. The five counts are mutually exclusive.
 * Each count is an owned integer. Release it with puremp_int_free. */
typedef struct PurempKendall PurempKendall;
PurempKendall *puremp_fmatrix_kendall_counts(const PurempFMatrix *a, const PurempFMatrix *b);
void puremp_kendall_free(PurempKendall *a);
PurempInt *puremp_kendall_concordant(const PurempKendall *a);
PurempInt *puremp_kendall_discordant(const PurempKendall *a);
PurempInt *puremp_kendall_tied_x(const PurempKendall *a);
PurempInt *puremp_kendall_tied_y(const PurempKendall *a);
PurempInt *puremp_kendall_tied_both(const PurempKendall *a);
PurempFloat *puremp_kendall_tau_a(const PurempKendall *a, uint64_t precision);
PurempFloat *puremp_kendall_tau_b(const PurempKendall *a, uint64_t precision);
PurempFloat *puremp_kendall_gamma(const PurempKendall *a, uint64_t precision);

/* Immutable sorted copy. Quantile and isf invert the empirical step
 * probabilities. Median and the five-number summary interpolate linearly.
 * Values and summaries are columns. Quantiles preserve the shape of qs. */
typedef struct PurempEmpirical PurempEmpirical;
PurempEmpirical *puremp_empirical_new(const PurempFMatrix *a);
void puremp_empirical_free(PurempEmpirical *a);
PurempFMatrix *puremp_empirical_values(const PurempEmpirical *a);
PurempFloat *puremp_empirical_cdf(const PurempEmpirical *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_empirical_sf(const PurempEmpirical *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_empirical_pmf(const PurempEmpirical *a, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_empirical_quantile(const PurempEmpirical *a, const PurempFloat *q, uint64_t precision, int rounding);
PurempFloat *puremp_empirical_isf(const PurempEmpirical *a, const PurempFloat *q, uint64_t precision, int rounding);
PurempFMatrix *puremp_empirical_quantiles(const PurempEmpirical *a, const PurempFMatrix *qs, int method, uint64_t precision, int rounding);
PurempFMatrix *puremp_empirical_five_number_summary(const PurempEmpirical *a, uint64_t precision);
PurempFloat *puremp_empirical_median(const PurempEmpirical *a, uint64_t precision);
PurempFloat *puremp_empirical_interquartile_range(const PurempEmpirical *a, uint64_t precision);
PurempFloat *puremp_empirical_median_absolute_deviation(const PurempEmpirical *a, uint64_t precision);
PurempFloat *puremp_empirical_trimmed_mean(const PurempEmpirical *a, size_t count, uint64_t precision);

/* Continuous distributions own copies of their finite parameters.
 * Supply a positive standard deviation or positive degrees of freedom.
 * Evaluations return a fresh approximate result at the requested bit
 * precision. Inputs must be finite, with probabilities in [0,1]. Direct
 * survival and inverse survival preserve small upper tails. Errors return
 * NULL. Release results with puremp_float_free. */
typedef struct PurempDistribution PurempDistribution;
PurempDistribution *puremp_distribution_normal(const PurempFloat *mean, const PurempFloat *std_dev);
PurempDistribution *puremp_distribution_student_t(const PurempFloat *df);
PurempDistribution *puremp_distribution_chi_squared(const PurempFloat *df);
PurempDistribution *puremp_distribution_fisher_f(const PurempFloat *numerator, const PurempFloat *denominator);
void puremp_distribution_free(PurempDistribution *d);
PurempFloat *puremp_distribution_pdf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_cdf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_sf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_quantile(const PurempDistribution *d, const PurempFloat *q, uint64_t precision);
PurempFloat *puremp_distribution_isf(const PurempDistribution *d, const PurempFloat *q, uint64_t precision);

/* Uniform endpoints must satisfy lower < upper. The exponential rate
 * must be positive. The same distribution evaluation methods apply. */
PurempDistribution *puremp_distribution_uniform(const PurempFloat *lower, const PurempFloat *upper);
PurempDistribution *puremp_distribution_exponential(const PurempFloat *rate);

/* Correctly rounded variants. Return NULL for an invalid rounding mode or
 * argument, or if the requested rounding cannot be certified. */
PurempFloat *puremp_distribution_pdf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_cdf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_sf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_quantile_rounded(const PurempDistribution *d, const PurempFloat *q, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_isf_rounded(const PurempDistribution *d, const PurempFloat *q, uint64_t precision, int rounding);

/* Shape, scale, alpha, beta and sigma must be positive. */
PurempDistribution *puremp_distribution_gamma(const PurempFloat *shape, const PurempFloat *scale);
PurempDistribution *puremp_distribution_beta(const PurempFloat *alpha, const PurempFloat *beta);
PurempDistribution *puremp_distribution_weibull(const PurempFloat *shape, const PurempFloat *scale);
PurempDistribution *puremp_distribution_log_normal(const PurempFloat *mu, const PurempFloat *sigma);
PurempDistribution *puremp_distribution_cauchy(const PurempFloat *location, const PurempFloat *scale);
PurempDistribution *puremp_distribution_logistic(const PurempFloat *location, const PurempFloat *scale);

/* Type I Pareto with positive minimum and shape. */
PurempDistribution *puremp_distribution_pareto(const PurempFloat *minimum, const PurempFloat *shape);

/* Natural logarithms of densities and tails. Zero gives minus infinity. */
PurempFloat *puremp_distribution_logpdf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_logpdf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_logcdf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_logcdf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);
PurempFloat *puremp_distribution_logsf(const PurempDistribution *d, const PurempFloat *x, uint64_t precision);
PurempFloat *puremp_distribution_logsf_rounded(const PurempDistribution *d, const PurempFloat *x, uint64_t precision, int rounding);

/* Discrete laws own copies of their parameters. Binomial counts successes,
 * negative binomial counts failures before r successes. All probabilities
 * round in the specified mode. Quantiles are support points and return an
 * owned integer (puremp_int_free) or NULL if unbounded or beyond uint64_t. */
typedef struct PurempDiscrete PurempDiscrete;
void puremp_discrete_free(PurempDiscrete *d);
PurempDiscrete *puremp_discrete_binomial(const PurempFloat *p, uint64_t n);
PurempDiscrete *puremp_discrete_poisson(const PurempFloat *rate);
PurempDiscrete *puremp_discrete_negative_binomial(const PurempFloat *r, const PurempFloat *p);
/* Geometric counts failures before the first success. Hypergeometric
 * counts successes in draws without replacement. */
PurempDiscrete *puremp_discrete_geometric(const PurempFloat *p);
PurempDiscrete *puremp_discrete_hypergeometric(uint64_t population, uint64_t successes, uint64_t draws);
PurempFloat *puremp_discrete_pmf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempFloat *puremp_discrete_logpmf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempFloat *puremp_discrete_cdf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempFloat *puremp_discrete_sf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempFloat *puremp_discrete_logcdf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempFloat *puremp_discrete_logsf(const PurempDiscrete *d, uint64_t k, uint64_t precision, int rounding);
PurempInt *puremp_discrete_quantile(const PurempDiscrete *d, const PurempFloat *q);
PurempInt *puremp_discrete_isf(const PurempDiscrete *d, const PurempFloat *q);

/* Maximum likelihood fits borrow len independent observations. A successful
 * fit owns copies of its parameters. Invalid samples, missing finite optima,
 * work limits and convergence failures return NULL. Use the usual distribution
 * or discrete free function for results. Parameter access returns an owned
 * float by zero-based position in the C constructor (binomial uses p then n).
 * Integer parameters are represented exactly with 64 bits. */
PurempFloat *puremp_distribution_parameter(const PurempDistribution *d, size_t index);
PurempFloat *puremp_discrete_parameter(const PurempDiscrete *d, size_t index);
PurempDistribution *puremp_distribution_fit_normal(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_uniform(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_exponential(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_student_t(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_chi_squared(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_fisher_f(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_gamma(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_beta(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_weibull(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_log_normal(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_cauchy(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_logistic(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDistribution *puremp_distribution_fit_pareto(const PurempFloat *const *data, size_t len, uint64_t precision);
PurempDiscrete *puremp_discrete_fit_poisson(const uint64_t *data, size_t len, uint64_t precision);
PurempDiscrete *puremp_discrete_fit_geometric(const uint64_t *data, size_t len, uint64_t precision);
PurempDiscrete *puremp_discrete_fit_binomial(const uint64_t *data, size_t len, uint64_t trials, uint64_t precision);
PurempDiscrete *puremp_discrete_fit_negative_binomial(const uint64_t *data, size_t len, const PurempFloat *shape, uint64_t precision);
PurempDiscrete *puremp_discrete_fit_hypergeometric(const uint64_t *data, size_t len, uint64_t population, uint64_t draws);

/* Joint category counts. Use new for probabilities summing to one exactly,
 * from_weights to normalize nonnegative weights, or fit for a single vector
 * of observed counts. The category index starts at zero. All inputs are
 * borrowed. Returned probabilities are owned, as are the distributions. */
typedef struct PurempMultinomial PurempMultinomial;
void puremp_multinomial_free(PurempMultinomial *d);
PurempMultinomial *puremp_multinomial_new(uint64_t trials, const PurempFloat *const *probabilities, size_t len);
PurempMultinomial *puremp_multinomial_from_weights(uint64_t trials, const PurempFloat *const *weights, size_t len);
PurempMultinomial *puremp_multinomial_fit(const uint64_t *counts, size_t len);
PurempFloat *puremp_multinomial_probability(const PurempMultinomial *d, size_t index, uint64_t precision);
PurempFloat *puremp_multinomial_pmf(const PurempMultinomial *d, const uint64_t *counts, size_t len, uint64_t precision, int rounding);
PurempFloat *puremp_multinomial_logpmf(const PurempMultinomial *d, const uint64_t *counts, size_t len, uint64_t precision, int rounding);

/* Seeded streams advance on each draw. Clone to resume at the same
 * position independently. Calls sharing a stream are serialized.
 * For simulation only. All returned handles are owned by the caller. */
typedef struct PurempSeedRng PurempSeedRng;
PurempSeedRng *puremp_rng_new(uint64_t seed);
PurempSeedRng *puremp_rng_clone(const PurempSeedRng *rng);
void puremp_rng_free(PurempSeedRng *rng);
PurempFloat *puremp_distribution_sample(const PurempDistribution *d, const PurempSeedRng *rng, uint64_t precision);
PurempInt *puremp_discrete_sample(const PurempDiscrete *d, const PurempSeedRng *rng, uint64_t precision);
/* Supply one writable slot per category. Returns one on success or zero
 * on error, leaving out unchanged on failure. */
int puremp_multinomial_sample(const PurempMultinomial *d, const PurempSeedRng *rng, uint64_t precision, uint64_t *out, size_t len);

/* Percentile bootstrap of the mean. Confidence must lie strictly between
 * zero and one. Set threads to 1 for serial execution or 0 for automatic
 * selection. Larger values require a build with the parallel feature. */
typedef struct PurempConfidence PurempConfidence;
PurempConfidence *puremp_bootstrap_mean_interval(const PurempFloat *const *data, size_t len, const PurempFloat *confidence, size_t resamples, uint64_t precision, const PurempSeedRng *rng, size_t threads);
void puremp_confidence_free(PurempConfidence *ci);
PurempFloat *puremp_confidence_lower(const PurempConfidence *ci);
PurempFloat *puremp_confidence_upper(const PurempConfidence *ci);

/* Least squares line with intercept for len pairs. */
typedef struct PurempRegression PurempRegression;
PurempRegression *puremp_regression_fit(const PurempFloat *const *xs, const PurempFloat *const *ys, size_t len, uint64_t precision);
void puremp_regression_free(PurempRegression *fit);
PurempFloat *puremp_regression_slope(const PurempRegression *fit);
PurempFloat *puremp_regression_intercept(const PurempRegression *fit);
PurempFloat *puremp_regression_r_squared(const PurempRegression *fit);
PurempFloat *puremp_regression_residual_sum_squares(const PurempRegression *fit);
PurempFloat *puremp_regression_predict(const PurempRegression *fit, const PurempFloat *x, uint64_t precision);

/* Streaming summaries. Push and merge each return a new owned handle.
 * Merge requires matching precisions. Counts return zero for NULL.
 * Undefined statistics return NULL. */
typedef struct PurempStream PurempStream;
PurempStream *puremp_stream_new(uint64_t precision);
void puremp_stream_free(PurempStream *h);
uint64_t puremp_stream_count(const PurempStream *h);
PurempStream *puremp_stream_push(const PurempStream *h, const PurempFloat *x);
PurempStream *puremp_stream_merge(const PurempStream *h, const PurempStream *other);
PurempFloat *puremp_stream_mean(const PurempStream *h);
PurempFloat *puremp_stream_variance(const PurempStream *h);
PurempFloat *puremp_stream_sample_variance(const PurempStream *h);
PurempFloat *puremp_stream_std_dev(const PurempStream *h);
PurempFloat *puremp_stream_sample_std_dev(const PurempStream *h);
PurempFloat *puremp_stream_min(const PurempStream *h);
PurempFloat *puremp_stream_max(const PurempStream *h);
typedef struct PurempPairStream PurempPairStream;
PurempPairStream *puremp_pair_stream_new(uint64_t precision);
void puremp_pair_stream_free(PurempPairStream *h);
uint64_t puremp_pair_stream_count(const PurempPairStream *h);
PurempPairStream *puremp_pair_stream_push(const PurempPairStream *h, const PurempFloat *x, const PurempFloat *y);
PurempPairStream *puremp_pair_stream_merge(const PurempPairStream *h, const PurempPairStream *other);
PurempFloat *puremp_pair_stream_covariance(const PurempPairStream *h);
PurempFloat *puremp_pair_stream_sample_covariance(const PurempPairStream *h);
PurempFloat *puremp_pair_stream_correlation(const PurempPairStream *h);
PurempStream *puremp_pair_stream_x(const PurempPairStream *h);
PurempStream *puremp_pair_stream_y(const PurempPairStream *h);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PUREMP_H */
