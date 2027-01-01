# puremp calculator

Run `cargo run --release --bin puremp` to open the calculator in a checkout.
The `cli` feature builds the exact calculator. The default features also
enable `float` and the optional real functions.

## One expression or a session

```console
$ puremp -e '1/3 + 1/6'
1/2
$ puremp -e 'modpow(3,-1,7)'
5
$ puremp --base 16 --eval '2**64 - 1'
ffffffffffffffff
$ puremp --approx 20 -e 'sqrt(2)'
1.41421356237309504880
$ printf 'x = 1/3\nx + 1/6\nx**2\n' | puremp
1/2
1/9
```

Quote expressions in the shell so it leaves operators and parentheses
intact. `--eval` or `-e` accepts a single expression. An invalid expression or
option writes an error to standard error and exits unsuccessfully. Use
`--help` for the available functions and `--version` for the library version.

With no one-shot command, the calculator reads one line at a time from standard input.
Prompts appear only on a terminal. Assignments are silent. A failed line
prints an error on standard output, retains the previous bindings and
continues reading.

```text
puremp> 2 ** 100
1267650600228229401496703205376
puremp> x = 1000
puremp> x * x - 1
999999
puremp> (2**64) * (2**64)
340282366920938463463374607431768211456
puremp> x = 355/113
puremp> :cf x
[3, 7, 16]
puremp> approx(x, 10)
22/7
puremp> :factor -360
-1 * 2^3 * 3^2 * 5
puremp> :approx 12
puremp> sin(pi()/6)
0.500000000000
puremp> :exact
puremp> x
355/113
puremp> :quit
```

| Command | Effect |
| --- | --- |
| `name = expression` | Save a value under an ASCII identifier. |
| `:vars`, `:clear` | List the bindings or remove them all. |
| `:base n` | Set the exact integer output radix from 2 through 62, as with `--base n`. |
| `:factor expression` | Display the prime factorization of a nonzero integer in decimal. |
| `:cf expression` | Display the simple continued fraction in decimal. |
| `:pi-digits N`, `:pi-hex N` | Print π truncated to N fractional decimal or hexadecimal digits. |
| `:pi-hex-block OFFSET COUNT` | Print COUNT hexadecimal digits from fractional offset OFFSET, starting at zero. |
| `:approx [places]` | Enable real functions and fixed decimal output, defaulting to 20 places. |
| `:exact` | Restore exact evaluation and the saved integer output radix. |
| `:help`, `:quit` | Show help or leave the session. |

Run `puremp --functions` to print the signatures in your build. Within a
session, `:functions` lists all signatures and `:functions hurwitz` shows
only those beginning with `hurwitz`. Calculator constants take empty
parentheses, as in `pi()`. Rust's `Float::eval` uses bare constant names.

## Certified digits of π

With the `float` feature, these commands print one line and exit.
Each digit is certified, including the last. Prefixes include the
integer part and exactly the requested number of fractional digits.
The hexadecimal block command prints only the requested digits,
preserving leading zeros. Offsets start at the first digit after
the hexadecimal point.

```console
$ puremp --pi-digits 6
3.141592
$ puremp --pi-hex 13
3.243f6a8885a30
$ puremp --pi-hex-block 47 12
0082efa98ec4
$ puremp --approx 6 -e 'pi()'
3.141593
```

The digit commands truncate. Approximate mode rounds the displayed
value of `pi()`. Use `:pi-digits`, `:pi-hex` and `:pi-hex-block` with
the same arguments inside a session. The current base and decimal
precision have no effect on digit commands and remain unchanged.

Supply nonnegative decimal integers. Prefix lengths range from zero
through 16,777,216. A zero-length prefix gives `3`. For a nonempty block,
the offset is at most 67,108,864 and the length at most 4096. A zero
count gives an empty line for any unsigned 64-bit offset. The time
to extract a block grows with its offset, so
`--pi-hex` is faster for a long prefix.

## Certified constant fractions and Machin identities

The `float` feature provides the following exact functions in both
calculator modes. Use `:exact` to see reduced fractions. Each named
constant has a `best_<constant>(max_den)` function that returns a
closest fraction under a positive denominator bound. The result is
independent of display precision. Bounds may have up to 4096 bits.
The calculator reports an error if the working budget runs out
before certification. Type `:functions best_` to list the names.

```console
$ puremp -e 'best_pi(7)'
22/7
$ puremp -e 'best_pi(314)'
355/113
$ puremp -e 'best_golden_ratio(314)'
377/233
$ puremp -e 'verify_machin(1, 5, -4, 239, 1)'
1
$ puremp -e 'verify_machin(9, 5, -4, 239, 1)'
0
```

`verify_machin(a0, n1, a1, ..., nk, ak)` returns 1 exactly when
a₀ π/4 + Σ aᵢ atan(1/nᵢ) = 0, and 0 for a false identity. Adding
eight to a₀ adds a full turn, as in the last two examples. Supply
integer coefficients and up to 4096 denominators in [2, 2⁶³−1].
A zero a₀ allows a relation among arctangents alone. Invalid inputs
and excessive work give errors. The [verification guide](machin.md)
explains the exact winding check and product size limit.

## Exact arithmetic

Decimal and scientific literals such as `1.25`, `.125` and `2e-7` denote
exact rationals. Integer literals also support `0x`, `0o` and `0b`. The
output radix does not change how input is read. Fractions always display
as reduced decimal integers separated by `/` in exact mode.

The operators are `+`, `-`, `*`, `/`, `%` and `**`. Division is exact.
Remainder requires integers and uses division toward zero, so `-7 % 3`
gives `-1` and `mod(-7,3)` gives `2`. Exponentiation accepts signed
32-bit integer exponents, associates to the right and binds more tightly
than unary minus. For example, `-2**2` gives `-4`.

| Functions | Meaning |
| --- | --- |
| `abs(x)`, `sign(x)`, `min(...)`, `max(...)` | Magnitude, sign or extrema of one or more values. |
| `floor(x)`, `ceil(x)`, `trunc(x)`, `round(x)` | Integer rounding down, up, toward zero or to nearest with ties to even. |
| `frac(x)`, `recip(x)`, `num(x)`, `den(x)` | Signed fractional part, reciprocal, numerator or denominator. |
| `sqrt(x)` | Exact square root if rational. Otherwise requires approximate mode. |
| `approx(x, bound)` | Closest rational with denominator at most the positive integer bound. |
| `cf(a, b, ...)` | Reconstruct a continued fraction. Terms after the first must be positive integers. |
| `isqrt(n)`, `iroot(n, k)` | Integer roots truncated toward zero. Negative inputs require an odd degree. |
| `fact(n)`, `binom(n, k)`, `fib(n)`, `lucas(n)` | Factorial, generalized binomial coefficient and Fibonacci or Lucas numbers. Only the first argument of `binom` can be negative. |

## Number theory

The following functions require integers. Primality and prime searches
use the Baillie–PSW probable-prime test. Factoring large integers can take
considerable time.

| Functions | Meaning |
| --- | --- |
| `gcd(a,b)`, `lcm(a,b)` | Nonnegative greatest common divisor or least common multiple. |
| `isprime(n)`, `nextprime(n)`, `prevprime(n)` | A 1 or 0 primality result, or the strictly next or previous probable prime. |
| `phi(n)`, `lambda(n)`, `mu(n)` | Euler totient, Carmichael function and Möbius function. |
| `tau(n)`, `sigma(n,k)` | Count positive divisors or sum their nonnegative integer powers. |
| `mod(a,m)`, `modinv(a,m)` | Euclidean remainder or multiplicative inverse for a nonzero modulus. |
| `modpow(a,e,m)` | Modular power. A negative exponent requires an invertible base. |
| `sqrtmod(a,p)` | One square root modulo a prime, if it exists. |
| `crt(a,m,b,n,...)` | Smallest nonnegative simultaneous residue for pairs with pairwise coprime nonzero moduli. |
| `order(a,m)`, `primitive_root(m)` | Multiplicative order or least primitive root, if defined. |
| `jacobi(a,n)`, `kronecker(a,n)` | Jacobi symbol for positive odd `n`, or the Kronecker extension. |

## Exact sums and special values

The calculator keeps integer and rational arguments exact in both
modes. The following functions can run without the `float` feature.

| Function | Exact value |
|---|---|
| `bernoulli(n)`, `bernoulli_polynomial(n, x)` | Bₙ and Bₙ(x), with B₁ = −1/2 |
| `euler_number(n)`, `euler_polynomial(n, x)` | Signed Euler numbers 1, 0, −1, 0, 5, … and Euler polynomials |
| `power_sum(end, k)` | Sum of the kth powers from 1 through a nonnegative integer endpoint |
| `gamma(x)` | (x−1)! for positive integers |
| `zeta(s)`, `hurwitz_zeta(s, a)` | Riemann and Hurwitz zeta for nonpositive integers s and positive rational a |
| `dirichlet_eta(s)`, `dirichlet_beta(s)` | Alternating zeta and Dirichlet beta for nonpositive integers s |

Bernoulli numbers and polynomials support degrees through 2,048. Euler
values, zeta values and power sums need one additional degree. The
product of the working degree and the larger input component bit length
is limited to 262,144. The Euler polynomial bound includes one extra
bit and the power sum bound uses the endpoint plus one.

With `poly`, pass polynomial coefficients in ascending degree order.
`real_root_count(c0, ...)` counts distinct real roots.
`count_real_roots_in(lo, hi, c0, ...)` counts roots in (lo, hi].
Use `count_real_roots_at_most(x, c0, ...)` for roots ≤ x and
`count_real_roots_greater_than(x, c0, ...)` for roots > x.
`has_all_roots_in(lo, hi, c0, ...)` returns 1 if every complex root
is real and in [lo, hi], and 0 otherwise. The zero polynomial has
count zero and fails the all-roots test. In approximate mode with
`float`, `real_root(index, c0, ...)` selects a distinct root by
zero-based index in ascending order. The limit is 1,012 decimal
places and 129 coefficients subject to the height budget of
`SturmSequence::checked_from_coefficients`.

To determine signs exactly, supply the number of coefficients of P
before the coefficients of P and Q. The number includes the constant.
`tarski_query(lo, hi, len_p, p0, ..., q0, ...)` sums sign(Q(r)) at
the distinct roots r of P in (lo, hi]. To select one root in ascending
order, use `real_root_sign(index, len_p, p0, ..., q0, ...)`. Both
queries apply the [combined height limit](sturm_bindings.md).
Here the positive root of X² − 2 exceeds 7/5, while the two signs
cancel across the full interval.

```text
$ puremp -e 'count_real_roots_in(-2,1/2,1,-7/2,2,2)'
1
$ puremp -e 'real_root_sign(1,3,-2,0,1,-7/5,1)'
1
$ puremp -e 'tarski_query(-2,2,3,-2,0,1,-7/5,1)'
0
$ puremp --approx 12 -e 'real_root(1,-2,0,1)'
1.414213562373
```

The default `lfunctions` feature also provides these operations.

| Function | Result |
|---|---|
| `quadratic_l(d, s)` | Dirichlet L-value of the Kronecker character for discriminant d, exact for nonpositive integral s |
| `quadratic_character_sum(d, n)` | Sum of (d/j) for 1 ≤ j ≤ n, including arbitrary-size endpoints |
| `quadratic_power_sum(d, n, k)` | Sum of jᵏ (d/j) for 1 ≤ j ≤ n and 0 ≤ k ≤ 512, subject to the [work limits](dirichlet_l.md) |
| `quadratic_ideal_count(d, n)` | Number of nonzero integral ideals of norm at most n ≤ 2⁴⁸ |
| `quadratic_zeta(d, s)` | Dedekind zeta for fundamental discriminant d, exact for nonpositive integral s |
| `divisor_count_summatory(n)` | Number of pairs of positive integers with product at most n |
| `divisor_sigma_summatory(k, n)` | Sum of `sigma(j,k)` for 1 ≤ j ≤ n |
| `squarefree_count(n)`, `power_free_count(k, n)` | Number of positive integers through n free of nontrivial squares or kth powers, k ≥ 2 and n ≤ 2⁶⁴−1 |
| `character_count(q [, conductor])` | Number of Dirichlet characters modulo q, optionally restricted to one conductor |
| `character_orthogonality(q, a, b [, conductor])` | Sum of χ(a) times the conjugate of χ(b) on the same family |
| `primitive_character_count(q)`, `primitive_character_orthogonality(q, a, b)` | Restrict to primitive characters of modulus q |
| `euler_coefficient(n, c0, ...)` | Coefficient of Xⁿ in 1/P(X), with integer coefficients starting at c₀ = 1 |
| `euler_power_sum(n, c0, ...)` | nth power sum of the local parameters of 1/P(X) |
| `euler_is_pure(q, c0, ...)` | 1 if all parameters have squared modulus q, otherwise 0 |
| `periodic_l(s, a1, ...)` | Continued L-value for a rational period, exact at nonpositive integers |
| `periodic_l_residue(a1, ...)` | Exact mean of the period |
| `cusp_hecke_product_trace(weight, m, n)` | Trace of Tₘ Tₙ on level-one cusp forms |
| `cusp_hecke_power_trace(weight, m, j)` | Trace of Tₘʲ, including the dimension at j = 0 |
| `cusp_eigenvalue(weight, index)` | T₂ eigenvalue in approximate mode, ordered from index 0 |
| `cusp_eigenform_coefficient(weight, index, n)` | Coefficient of qⁿ for the same [real embedding](hecke_embeddings.md) in approximate mode |
| `mertens(n)` | Sum of the Möbius function for 1 ≤ j ≤ n |
| `euler_phi_summatory(n)` | Sum of Euler’s totient for 1 ≤ j ≤ n |
| `cusp_hecke_trace(weight, m)` | Exact trace of Tₘ on level-one cusp forms of the specified weight |
| `ramanujan_tau(n)` | nth Fourier coefficient of Δ. The existing `tau(n)` counts divisors. |
| `delta_period_ratio(s, t)` | Exact quotient Λ(Δ,s)/Λ(Δ,t) of completed critical values |
| `delta_scaled_l_ratio(s, t)` | Exact L(Δ,s)/((2π)^(s−t) L(Δ,t)) |
| `eisenstein_coefficient(weight, n)` | Coefficient of qⁿ in the normalized Eisenstein series |
| `character_eisenstein_coefficient(k, d1, d2, n)` | Coefficient of qⁿ in the [Eisenstein series](eisenstein_series.md) for the two primitive quadratic characters, with a(1) = 1 |
| `j_coefficient(n)` | Coefficient of qⁿ in the modular j-invariant, starting at n = −1 |
| `partitions(n)` | Number of unrestricted integer partitions |
| `sums_of_squares(dimension, n)` | Ordered signed representations of n as a sum of squares |

For the character Eisenstein series use discriminant 1 for the trivial
character. In weight one, four times
`character_eisenstein_coefficient(1, 1, -4, n)` counts the ordered
signed representations of n as a sum of two squares. At n = 0 the
constant coefficient is 1/4.

See the [summatory functions](dirichlet_series.md) and the
[modular form guide](modular_forms.md) for conventions and limits.

```console
$ puremp -e 'power_sum(100, 3)'
25502500
$ puremp -e 'hurwitz_zeta(-1, 1/3)'
1/36
$ puremp -e 'j_coefficient(1)'
196884
$ puremp -e 'quadratic_zeta(5, -1)'
1/30
$ puremp -e 'quadratic_ideal_count(-4, 10)'
9
$ puremp --approx 10 -e 'quadratic_l(-4, 1)'
0.7853981634
```

## Approximate results

With the `float` feature, `--approx places` or `:approx [places]` enables
the following real functions, among others.

| Group | Functions |
| --- | --- |
| π and related constants | `pi()`, `pi_machin()`, `pi_chudnovsky()`, `tau()` (2π), `sqrt_pi()`, `inv_pi()` |
| Other constants | `e()`, `ln2()`, `euler_gamma()`, `catalan()`, `golden_ratio()`, `apery()`, `glaisher()`, `khinchin()` |
| Roots and lengths | `sqrt(x)`, `hypot(x,y)` |
| Powers and roots | `pow(x,y)`, `powi(x,n)`, `pow_ratio(x,n,d)`, `rootn(x,n)`, `cbrt(x)` |
| Exponentials | `exp`, `exp2`, `exp10`, `expm1`, `expm1mx`, `exp2m1`, `exp10m1`, `exprel` |
| Logarithms | `ln`, `log2`, `log10`, `log1p`, `log2p1`, `log10p1`, `log1pmx` |
| Radians | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y,x)`, `sinc`, `cosm1` |
| Half turns | `sinpi`, `cospi`, `sincpi`, `cospi_m1` |
| Hyperbolic functions | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Hyperbolic differences and ratios | `coshm1`, `sinhc`, `tanhc`, `asinhc` |
| Sine and cosine integrals | `si`, `ci`, `cin`, `shi`, `chi` |
| Exponential and Fresnel integrals | `ei`, `e1`, `fresnel_c`, `fresnel_s` |
| Probability transforms | `sigmoid`, `sigmoid_derivative`, `softplus`, `log_sigmoid`, `logit` |
| Binary loss | `binary_cross_entropy_with_logits(x, target)` |
| Neural network activations | `silu`, `silu_derivative`, `gelu`, `gelu_derivative` |
| Gamma and derivatives | `gamma(x)`, `ln_gamma(x)`, `digamma(x)`, `polygamma(n, x)` |
| Zeta and polylogarithms | `zeta(s)`, `hurwitz_zeta(s, a)`, `polylog(n, x)` |
| Stieltjes constants | `stieltjes(n)`, `generalized_stieltjes(n, a)` with order 0 through 256 and a positive rational shift |
| Gaussian integrals | `erf`, `erfc`, `erfcx`, `erfi`, `erf_inv`, `erfc_inv`, `dawson` |
| Bessel functions | `bessel_j(n, x)`, `bessel_y(n, x)`, `bessel_i(n, x)`, `bessel_k(n, x)` and their `spherical_` variants |
| Classical polynomials | `legendre(n, x)`, `hermite(n, x)`, `laguerre(n, x)`, `chebyshev_t(n, x)`, `chebyshev_u(n, x)` |
| Hypergeometric functions | `hypergeometric_0f1(b, x)`, `hypergeometric_1f1(a, b, x)`, `hypergeometric_2f1(a, b, c, x)` |

With one integer argument, `tau(n)` counts positive divisors in either mode.
With no arguments, `tau()` gives the real constant 2π.

Use `pow_ratio(x,n,d)` for the real branch of a rational power. A
negative x requires an odd denominator after reducing n/d. For example,
`pow_ratio(-8,4,6)` returns 4 because 4/6 reduces to 2/3.

With `complex` enabled, the real calculator also accepts
`riemann_xi(s)`, `riemann_xi_derivative(s)`, `riemann_siegel_theta(t)`,
`riemann_siegel_theta_derivative(t)`,
`gram_point(n)`, `hardy_z(t)`, `hardy_z_derivative(t)` and
the `_derivative`, `_regularized` and `_regularized_derivative`
variants of both `zeta` and `hurwitz_zeta`. Regularization subtracts
1/(s−1) before evaluation, giving a finite value at s = 1.
Derivatives are taken in s. These Hurwitz functions preserve the exact
rational shift. See the [analytic conventions](complex_zeta.md).
With `lfunctions`, `dirichlet_eta`, `dirichlet_beta`, `quadratic_l` and
their `_derivative` variants accept real s within the library's work limits.

Use `gamma_r(s)` and `gamma_c(s)` for the archimedean factors Γℝ and Γℂ.
`completed_zeta(s)` includes the real gamma factor.
`quadratic_completed_l(d, s)` retains the extra Euler factors of an induced character.
Each has a `_derivative` variant, for example `completed_zeta_derivative(s)`.
Use `zeta_log_derivative(s)` for ζ′(s)/ζ(s) and
`quadratic_l_log_derivative(d, s)` for L′(s,χ_d)/L(s,χ_d).
Poles and known zeros give a domain error. These quotients have
the opposite sign from the [prime-power series](log_derivative.md).
These names are also available to Rust's `Float::eval` and other
bindings of the real expression evaluator.

Use `delta_l(n)` and `delta_completed_l(n)` for critical integers 1 through
11. The two exact ratio functions require indices of the same parity.
See [critical L-values](cusp_l.md) and [period ratios](periods.md).

For a [periodic series](periodic_dirichlet.md), supply the argument s
followed by a(1) through a(q), with 1 ≤ q ≤ 65,536. The functions
`periodic_l_derivative`, `periodic_l_regularized` and
`periodic_l_regularized_derivative` take the same arguments as
`periodic_l`. Regularization subtracts the period mean divided by s−1.
For example, `periodic_l(1, 1, -1)` evaluates ln 2 and
`periodic_l_regularized(1, 1)` evaluates Euler's constant.

For a [quadratic field](quadratic_zeta.md) with fundamental discriminant
d, use `quadratic_zeta(d, s)`, `quadratic_zeta_derivative(d, s)`,
`quadratic_completed_zeta(d, s)` and `quadratic_xi(d, s)` at real s.
The latter two also have `_derivative` variants.
The first two Laurent coefficients at s = 1 are
`quadratic_zeta_residue(d)` and `quadratic_zeta_finite_part(d)`.
`quadratic_euler_kronecker(d)` returns the finite part divided by the
residue.

Use `si(x)` to integrate sin(t)/t from zero to x or `shi(x)` for sinh(t)/t.
The cosine integrals `ci(x)` and `chi(x)` require x > 0. The even integral
`cin(x)` of (1 − cos(t))/t retains the leading x²/4 term near zero.
`ei(x)` takes nonzero x and `e1(x)` takes positive x. The Fresnel
integrals use the phase πt²/2.

For small arguments use `exp2m1(x)` for 2ˣ − 1 and `log2p1(x)` for log₂(1 + x).
The natural and base-ten variants work the same way. The cardinal sines
`sinc(x)` and `sincpi(x)` return sin(x)/x and sin(πx)/(πx), with value 1 at zero.

`exprel(x)` returns (exp(x) − 1)/x with value 1 at zero.
`expm1mx(x)` returns exp(x) − 1 − x. Use `log1pmx(x)`
for ln(1 + x) − x when x > −1, `cosm1(x)` for cos(x) − 1 and `cospi_m1(x)`
for cos(πx) − 1. Each function preserves the small difference before
rounding. For example, scaling the result makes its leading term visible.

```console
$ puremp --approx 6 --eval 'log1pmx(1e-200) * 1e400'
-0.500000
```

`coshm1(x)` returns cosh(x) − 1, retaining its quadratic term near zero.
The ratios `sinhc(x)`, `tanhc(x)` and `asinhc(x)` divide the corresponding
hyperbolic function by x and return 1 at zero. The calculator forms the
distance to 1 or −1 with exact arithmetic for `acosh(x)` near 1 and
`atanh(x)` near either endpoint. Their real domains are x ≥ 1 and −1 < x < 1.

```console
$ puremp --approx 6 --eval 'coshm1(1e-200) * 1e400'
0.500000
$ puremp --approx 6 --eval 'atanh(1 - 1e-200)'
230.605083
```

`sigmoid(x)` returns the probability 1/(1 + exp(−x)). Its inverse
`logit(p)` returns ln(p/(1 − p)) for 0 < p < 1. The calculator uses
exact rational differences near 1/2 and 1 before rounding. For a log
probability use `log_sigmoid(x)`, which retains the tail even if
`sigmoid(x)` rounds to 1. The related function `softplus(x)` returns
ln(1 + exp(x)). Use `binary_cross_entropy_with_logits(x, target)` for
the loss at logit x with a target probability between zero and one.
The first and second derivatives in x are `sigmoid(x) - target` and
`sigmoid_derivative(x)`.

```console
$ puremp --approx 6 --eval 'binary_cross_entropy_with_logits(2, 3/4)'
0.626928
$ puremp --approx 6 --eval 'logit(1 - 1e-200)'
460.517019
$ puremp --approx 6 --eval 'log_sigmoid(1000) * exp(1000)'
-1.000000
```

The requested count ranges from 0 to 100,000. It controls the number
of digits after the decimal point. Formatting rounds ties away from zero.
Functions without an exact rational result use nearest-even arithmetic
at `4 × places + 48` binary bits. The calculator stores the resulting
dyadic fraction, so subsequent rational arithmetic operates exactly on that
approximation. Switching modes retains bindings. Returning to exact mode
can reveal a long fraction for a previously approximated value. For
sensitive calculations, increase the precision and recompute the expression.

Expressions have a nesting limit of 128. Compact inputs such as powers,
factorials, binomial coefficients, Fibonacci and Lucas indices, divisor
powers and conversions of approximate results have conservative growth
checks at 2²⁶ bits. These checks do not bound all memory use, factorization
time or output length. Use bounded inputs in unattended sessions.
