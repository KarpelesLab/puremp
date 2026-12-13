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
 * Handles are immutable. Never free a borrowed handle or a static string.
 * The caller must bound input lengths, output digits, precision, scale and
 * exponents to fit available memory. Allocation failure can abort the process.
 *
 * This library is MIT-licensed. See LICENSE.
 */
#ifndef PUREMP_H
#define PUREMP_H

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

/* Parse "3", "-3/4", or a decimal like "1.5". NULL on error. */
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

/* Compare: -1, 0, 1; returns -2 if either argument is NULL. */
int puremp_rat_cmp(const PurempRat *a, const PurempRat *b);

/* "n" or "n/d" string (caller frees with puremp_string_free). NULL on error. */
char *puremp_rat_to_string(const PurempRat *r);

/* --- Float: opaque arbitrary-precision binary float --- */

typedef struct PurempFloat PurempFloat;

/*
 * The ABI accepts precision up to UINT32_MAX bits. Larger requests return NULL.
 * Rounding modes for the float operations:
 *   0 = to nearest (ties to even), 1 = toward zero, 2 = toward +inf,
 *   3 = toward -inf, 4 = away from zero. Other values are treated as nearest.
 */

/* Construct from a C double / from an integer handle (rounded to `precision`). */
PurempFloat *puremp_float_from_double(double x, uint64_t precision);
PurempFloat *puremp_float_from_int(const PurempInt *n, uint64_t precision, int rounding);

PurempFloat *puremp_float_from_rat(const PurempRat *a, uint64_t precision, int rounding);
/* Precision in bits, or zero for NULL. */
uint64_t puremp_float_precision(const PurempFloat *a);
/* -1, 0, 1 or -2 for unordered (NaN) or NULL. */
int puremp_float_cmp(const PurempFloat *a, const PurempFloat *b);

/* Pi rounded to `precision` bits. */
PurempFloat *puremp_float_pi(uint64_t precision, int rounding);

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
/* Trigonometric arguments in radians. */
PurempFloat *puremp_float_sin(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_cos(const PurempFloat *a, uint64_t precision, int rounding);
PurempFloat *puremp_float_tan(const PurempFloat *a, uint64_t precision, int rounding);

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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PUREMP_H */
