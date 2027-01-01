# Differential arithmetic tests

Run the test driver with Python 3.10 or newer and the project's Rust toolchain.
It uses the Python standard library, builds the Rust example in release mode,
then passes a batch of cases through one subprocess.

```sh
python3 tools/differential.py
python3 tools/differential.py --seed 42 --cases 5000
```

The fixed cases run every time. They include 704- to 4097-bit arithmetic
across division algorithm boundaries, testing exact multiples and their
neighbors as well as all five binary rounding modes. Each integer case
also checks that `div_trunc` agrees with the quotient from `div_rem_trunc`.
`--cases` controls the number of additional
random cases **per family**, with 250 by default. Use `--cases 0` for just the
fixed cases. Pass `--runner /path/to/differential` to test a prebuilt adapter.
The workflow runs the default corpus for pull requests and pushes to master.
Weekly and manual runs also use the workflow run ID as a seed for a larger
corpus.

## What the driver checks

| Family | Rust results | Independent reference |
| --- | --- | --- |
| `int` | Sum, difference, product, truncated quotient, remainder and GCD | Python integers and `math.gcd`, with the quotient sign applied after dividing the magnitudes |
| `rational` | Arithmetic, native float bits and conversion to `Float` | `fractions.Fraction` and exact binary rounding |
| `native` | Import of finite binary64 into `Int`, `Rational`, `Decimal` and `Float` | `Fraction.from_float`, truncation and the original bit pattern |
| `binary` | Mixed-precision `Float` arithmetic, square roots of magnitudes and ratios, ternary results and directed conversion to binary32 and binary64 | Rational arithmetic, `math.isqrt` and exact midpoint comparisons |
| `decimal` | Context sum, product, quotient, inexact flag, division at a fixed exponent, square root of the magnitude and binary64 conversion | Python `decimal.Context` and `Fraction` |
| `trans` | Binary `exp(x)` and `ln(abs(x))` of nonzero dyadic inputs | High-precision `decimal.Context.exp` and `decimal.Context.ln` |

The corpus exercises all five binary and seven decimal rounding modes. Each
binary rounding check determines the step between representable values with
integer arithmetic. For square roots it compares the radicand to the square of
the midpoint. Native conversions also check the subnormal step, overflow and
the sign of underflow to zero.

For decimal square roots and transcendental functions, the driver starts
with a 100-digit reference. When it is inexact, both neighboring decimal
values must round to the same target result. Otherwise the driver retries
at 200 and 400 digits, then reports an unresolved reference. Fixed-exponent
division uses a 512-digit working quotient and the same neighbor check.
These checks cover the sampled inputs. They do not establish correct
rounding for every input or cover NaN payloads.

## Reproduce a mismatch

The driver prints its seed and case count first. Reuse both with the same
Python version to regenerate a run. For an individual mismatch, pipe the
printed input line into the example. For instance, the following line asks
for the sum, difference, product, truncated quotient, remainder and GCD.

```sh
printf 'int -17 5\n' | cargo run --quiet --release --no-default-features \
    --features std,decimal,float --example differential
# -12 -22 -85 -3 -2 1
```

Each request and reply occupies one line. The adapter accepts generated
test data and expects valid fields. The ordering of the named fields in
`tools/differential.py` defines the result columns. Add the failing example
to a focused Rust test when correcting a bug, so the regression is checked
by `cargo test` as well.

## Binary reference results from MPFR

The separate MPFR job compares both the checked and ordinary Rust methods for
`exp`, `exp2`, `expm1`, `ln`, `log1p`, `log2`, `sqrt`, `sin`, `cos`, `tan`,
`sin_cos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `sinh_cosh`, `tanh`, `asinh`, `acosh`,
`atanh`, `pow`, `erf`, `erfc`, `gamma`, `ln_gamma`, `zeta`, `fma` and `hypot` against
MPFR. It checks `fmod` and `remainder` and compares the five constants in
the MPFR corpus (`pi`, `ln2`, `e`, `euler_gamma`, `catalan`) in every rounding mode
through 32,768 bits. With MPFR 4.2 or newer it checks `sinpi`, `cospi`,
`sin_cospi`, `tanpi`, `asinpi`, `acospi`, `atanpi` and `atan2pi`, including
arguments near multiples of a half turn. It also compares `exp2m1`,
`exp10m1`, `log2p1` and `log10p1` directly with MPFR 4.2 or newer.
For `sigmoid`, `softplus`, `log_sigmoid`, `logit`, `sinc`, `sincpi`,
`coshm1`, `sinhc`, `tanhc`, `asinhc`, `exprel`, `expm1mx`, `log1pmx`, `cosm1` and `cospi_m1` the
reference program computes directed MPFR bounds on the full expression.
It increases precision until both endpoints round identically in all
five modes. A reference still undecided after 65,536 extra bits fails
the test. The half-turn cases require MPFR 4.2 or newer.

Inputs with aligned exponents exercise addition, multiplication, division
and square root at 53, 128, 256, 1024, 2048 and 4096 bits. They include
products near rounding boundaries and both signs of same-sign sums.
The reference program
exports the exact input and result as signed binary significands, exponents
and precisions. This catches a one-bit error, a lost zero sign or a changed
output precision without using decimal approximations.

Install a C compiler and the GMP and MPFR development headers (on Debian,
`libgmp-dev` and `libmpfr-dev`). Only the test executable links these libraries.
Run from the repository root with a temporary output directory.

```sh
dir=$(mktemp -d)
cc -std=c11 -Wall -Wextra -Werror tools/mpfr_reference.c -lmpfr -lgmp -o "$dir/mpfr_reference"
PUREMP_MPFR_REFERENCE="$dir/mpfr_reference" MPFR_SEED=1729 MPFR_CASES=1024 \
  cargo test --release --no-default-features --features float --test mpfr -- --ignored --nocapture
```

A separate seeded stream stresses fused multiply-add cancellation, midpoints,
interpolation and extrapolation via an exact dot product, norms of operands with different exponents, adjacent numbers and units in the last
place. Neighbors of zero depend on the exponent range and are tested
directly in Rust instead of using MPFR's exponent limits.

Every run covers signed zeros, points near 1 and π/2, tiny inputs and arguments
as large as 2^1024. The seeded cases include output precisions from 1 to 1024
bits and six larger samples through 32768 bits. `MPFR_CASES` controls the number
of additional random inputs. All five rounding modes are exercised for each
applicable function. Replay a scheduled run with its GitHub run ID as the
seed and 10000 cases. Ordinary Cargo tests skip this external comparison.

The reference executable streams one result at a time, so larger seeded
runs do not require loading the entire corpus into memory. Random error
and gamma function checks go through 1024 bits. Fixed cases include
4096-bit results, `erfc(2^14)` and `ln_gamma(2^1024)`. Zeta
uses random samples through 256 bits and fixed inputs through 2048 bits.
Each run also checks integer powers of negative bases, exact dyadic roots,
integer zeta values and points within 2⁻²⁰⁰ of 1 and −1. A separate sample
compares ordinary `digamma` with MPFR as a regression test for its
heuristic rounding.

## Constants, rational approximations and π digits

Run the fixed [π comparison](../tools/pi_differential.py) with Python
3.10 or newer. The following commands use a Linux shared library.

```sh
python3 -m pip install mpmath==1.4.1
cargo rustc --target-dir target --lib --release --features ffi --crate-type cdylib
PYTHONPATH=python PUREMP_LIBRARY="$PWD/target/release/libpuremp.so" \
  python3 tools/pi_differential.py
```

The driver checks all 14 constant names, including the two explicit π
series, in five rounding modes at nine precisions from 1 through 1,024
bits. It requires agreement at two mpmath working precisions. The two
directed reference endpoints must give the same rounded value and the
same closest fraction under each tested bound. Python's
`Fraction.limit_denominator` supplies the independent fractions.
The signed error interval must cover both reference endpoints minus the
fraction and resolve the sign for these cases. Truncating a longer
mpmath π expansion checks decimal and hexadecimal strings and individual
BBP blocks at offsets through 4,096. These comparisons are empirical.

## Check and regenerate the prime logarithm tables

The [comparison suite](comparison.md#what-is-measured) checks `exp` and
`ln` against MPFR on both sides of the table cutoffs. The Rust unit test
`certify_prime_log_tables` independently checks each stored integer for
the primes 3 through 37. It computes a logarithm enclosure with the
arithmetic–geometric mean at 48 extra bits, beyond the table's range.
The entire enclosure must lie within half a unit of the stored value
when scaled by 2^32832.

Run the following commands to check the constants and print Rust arrays
for [the table source](../src/float_mp_consts.rs).

```sh
cargo test --release --lib certify_prime_log_tables
cargo test --release --lib regenerate_prime_log_tables -- --ignored --nocapture
```

The generator computes upper and lower bounds with 64 extra bits and
requires both to round to the same integer. Neither command needs MPFR.

## Rebuild the reciprocal used for angle reduction

The sine and cosine kernels read windows of a 65,536-bit approximation
to 2/π. Reproduce its little-endian limbs using the library's own π table
and integer division, then compare them with
`src/float/certified/two_over_pi.rs`.

```sh
cargo test --release --lib regenerate_reciprocal -- --ignored --nocapture
cargo test --release --lib certify_reciprocal
```

The second test verifies the quotient and independently bounds its error
using a binary-split arctangent series with 16 extra bits.

## Complex reference results from MPC

The independent MPC executable streams exact pairs of real and imaginary
parts. The test compares both signed significands, exponents and precisions
in all five rounding modes. Fixed cases cover signed zeros, branch cuts,
values near the unit circle and precision changes. Seeded cases vary both
input and output precision. Exact poles are omitted from the finite
reference corpus and checked separately by Rust tests.

Install the MPC, MPFR and GMP development packages and a C compiler.
The optional reference executable is the only part linked with MPC.

```sh
cc -std=c11 -Wall -Wextra -Werror tools/mpc_reference.c \
    -lmpc -lmpfr -lgmp -o /tmp/mpc_reference
PUREMP_MPC_REFERENCE=/tmp/mpc_reference MPC_SEED=3187 MPC_CASES=1024 \
    cargo test --release --no-default-features --features float,complex \
        --test mpc -- --ignored --nocapture
```

Use `MPC_CASES=0` to run the fixed cases alone. Scheduled and manual CI
runs use the workflow run ID as the seed.

## Special functions and distributions with mpmath

`tools/special_differential.py` compares the Python bindings with mpmath
in all five rounding modes. Run the check locally on Linux with an
explicit target directory and mpmath in your development environment.

```sh
python3 -m pip install mpmath==1.4.1
cargo rustc --target-dir target --lib --release --features ffi --crate-type cdylib
PYTHONPATH=python PUREMP_LIBRARY="$PWD/target/release/libpuremp.so" \
  python3 tools/special_differential.py --seed 42 --precision 128 --cases 16 \
    --report special-accuracy.md
```

Use `--cases 0` for the fixed examples alone. These include large Airy,
Bessel, Fresnel and exponential integral arguments, a Lambert W input
near the branch point and cases for twelve continuous and three
discrete distributions. The fixed checks include direct and inverse tails,
logarithmic probabilities, `erfcx`, log-domain arithmetic, Dawson's integral,
`erfi`, ₀F₁, ₁F₁, ₂F₁, ₃F₂ and five families of orthogonal polynomials.
The ₂F₁ checks include real continuation to −31, a point 2⁻³⁰ below
one and a convergent value at one.
The default run adds 12 seeded inputs per sampled function at 96 bits.

The seeded corpus covers incomplete gamma and beta integrals and their
regularized tails, inverse tails, inverse error functions, Riemann and
Hurwitz zeta, digamma, polygamma, Bessel J, I, Y and K, both Airy functions,
integral-order polylogarithms, exponential and Fresnel integrals, Si, Ci,
Cin, Shi, Chi, both
real Lambert W branches, complete and incomplete elliptic integrals and
Jacobi sn, cn and dn. The inverse checks use independent bisection of
the elementary gamma CDF with shape 2 and beta CDF with shapes 2 and 3.

The integral checks include large arguments of magnitude 4096. At
x = −2⁻⁸⁰ the reference for Cin uses a hypergeometric series to avoid
subtracting nearly equal values of γ + ln(|x|) and Ci(|x|).

Additional seeded cases compare `erfi`, integer-order Struve H and L,
₂F₁ at negative arguments and generalized pFq with two upper and two
lower parameters. Spherical j, y, i and k use independent references
from cylindrical functions of order n + ½ multiplied by √(π/(2x)).
This convention gives k₀(x) = π exp(−x)/(2x). The fixed cases also
check spherical j near the origin and spherical y at a negative input.

Inputs have exact binary representations. The driver recomputes each
reference at increasing working precisions and requires the rounded
results to agree in every mode. Python integer and fraction arithmetic
perform the rounding. Each comparison checks the complete binary result
and precision through `Float.to_exact_string()`. Reuse the printed mpmath
version, seed, precision and case count to replay a mismatch.

The optional `--report` file shows the largest observed absolute error
per function for nearest rounding and for all directed modes combined.
One unit in the last place (ULP) is 2^(e − p), where p is the output
precision and the absolute reference lies in [2^(e − 1), 2^e). Errors
use the higher precision mpmath approximation. The measurements are
empirical and cannot prove a global error bound.

The report has a separate section for numerical matrix operations. It
checks QR and SVD reconstruction, orthogonality of Q, singular values,
eigenpairs, matrix functions and the Sylvester equation. At p bits the
driver scales each absolute error by 2ᵖ / max(1, |reference|). It allows
up to 256 on these small, well-conditioned cases, using at least 32 bits.
For each refined solve, exact rational arithmetic independently checks
the reported residual and forward error bounds.

CI publishes the Markdown tables in the job summary and the
`special-accuracy-<commit>` artifact. Pushes and pull requests run the
default corpus. Scheduled and manual runs use 24 sampled inputs per
function at 128 bits and the workflow run ID as seed.

## Numerical solvers, complex matrices and L-functions

The [numerical driver](../tools/numerics_differential.py)
builds a [Rust adapter](../tools/numerics_differential.rs) in a temporary
Cargo package with offline resolution. It needs mpmath and a Rust
toolchain. The differential workflow runs the default sample and saves
the JSON report as the `numerical-accuracy-<commit>` artifact. To reproduce
it locally, run this command from the repository root.

```sh
python3 tools/numerics_differential.py --bits 53 113 256 --cases 3 --seed 76081 \
  --json solver-accuracy.json
```

Use `--bits` to select one or more precisions from 32 through 1024.
The driver reuses the same 1 to 100 seeded matrices at each precision.
The JSON includes the inputs, mpmath version, seed, error and limit for
each comparison. Match a failing case number to the zero-based index in
`requests`. Run the command with the same seed, precisions and case
count to reproduce it.

### L-functions and gamma factors

At every requested precision the driver checks Dirichlet L-values,
completed Dirichlet L-values, completed zeta, Γℝ and Γℂ. It passes a full
character period to `mpmath.dirichlet` and computes the completion directly
from the modulus, parity and `mpmath.gamma`. The samples include real
quadratic characters of moduli 4 and 8, a quartic character modulo 5 and
its induction to modulus 10, and a cubic character modulo 7. The induced
case at −¾ − ½i exercises the Rust functional equation and the missing
Euler factor at 2. The complex samples cover the critical line and real
parts ½ ± 2⁻²⁰.

The Rust adapter checks the precision of each output component. The
Python driver rounds each mpmath component at p + 80 and p + 160 working
bits using the integer-based binary reference. Both runs must agree
in all five rounding modes. Rows marked `exact` require each Rust fraction
to equal its rounded reference. Their reported errors measure differences
from these rounded targets. The JSON records any failing directions in
`mismatched_modes`. The comparisons do not distinguish signs of zero.

### Analytic functions and character sums

The [analytic companion](../tools/analytic_differential.py) uses
mpmath, Python 3.10 or later and a temporary offline Cargo package.
Run the default sample or select a larger reproducible workload.

```sh
python3 tools/analytic_differential.py
python3 tools/analytic_differential.py --seed 925 --cases 60000 --jobs 10
python3 tools/analytic_differential.py --seed 925 --family stieltjes --cases 512 --jobs 6
python3 tools/analytic_differential.py --seed 731208 --family quadratic --cases 256 --jobs 6
python3 tools/analytic_differential.py --seed 928386 --family alternating --cases 1200 --jobs 5
python3 tools/analytic_differential.py --seed 82375 --family periodic --cases 256 --jobs 5
python3 tools/analytic_differential.py --seed 103127 --family finite --cases 1536 --jobs 8
python3 tools/analytic_differential.py --seed 298403 --family sparse --cases 4096 --jobs 4
python3 tools/analytic_differential.py --seed 103128 --family high_gamma --cases 3500 --jobs 8
python3 tools/analytic_differential.py --seed 103129 --family heights --cases 1024 --jobs 10
python3 tools/analytic_differential.py --seed 103133 --family gram --cases 4096 --jobs 8
```

This checks Riemann and Hurwitz zeta, their pole-subtracted forms
and first derivatives, gamma, log gamma, digamma, polygamma, xi,
Riemann–Siegel theta, Gram points, Hardy Z, Dirichlet eta and beta,
and ordinary and completed Dirichlet L-functions. The checks include
first derivatives of xi, theta, Z, eta, beta and both forms of L.
Fixed cases include pairs of dyadics spaced 2⁻¹⁴⁴
apart on opposite sides of g₀, the 127th zeta zero ordinate and
a zero of Z′ near −282.81408. These exercise cancellation in
theta, Z, Z′ and xi. The fixed cases also include a generalized
Stieltjes constant. Use `--family stieltjes` to sample more offsets
and orders through 256, checking scalar and batched evaluation
against one another and against `mpmath.stieltjes`.
Use `--family gamma` to stress gamma and log gamma near the real
axis, with heights down to 2⁻⁵¹². This also checks the archimedean
factors and their first derivatives.
The `--family high_gamma` sample checks gamma, log gamma and
Riemann–Siegel theta through |Im(s)| = 2³⁰. Scaling both gamma
values by the same exact power of two keeps their printed
fractions small even when the binary exponent exceeds 2³¹ in magnitude.
Use `--family heights` to test Riemann and Hurwitz zeta, Dirichlet L
and their first derivatives, completions, gamma factors and Hardy Z
at 64 ≤ |Im(s)| ≤ 1024. The sample includes both signs of the
endpoint and dyadics approaching it from inside the supported range.
Use `--family high_hurwitz` to sample rational shifts on both sides
of the switch to integer progressions, including improper fractions,
denominators through 7 and heights just below 64.
The zeta and character checks also compare the logarithmic derivatives
ζ′/ζ and L′/L against independent high-precision quotients. Exact
Bernoulli sums identify zeros to exclude from division.
Use `--family log_derivatives` to concentrate on dyadic neighbors
of poles, primitive trivial zeros and zeros from missing Euler factors.
Use `--family poles` to test principal characters near 0 and 1.
The `--family origin` sample probes the Taylor terms of zeta near 0,
including arguments where |Re(s)| is as small as Im(s)².
Finite character tests evaluate the full period for Gauss and Jacobi
sums and root numbers.

Each `--family gram` request checks a Gram point against
`mpmath.grampoint(n)` and the theta derivative at an independently
sampled dyadic height t against `mpmath.siegeltheta(t, derivative=1)`.
The index sample spans −1 through 3,068,616,521 and favors the
endpoints. The reference point must lie on the increasing branch
between 9 and 2³⁰. Heights include both signs, tiny displacements
down to 2⁻⁶⁵⁰⁰⁰ and consecutive dyadics around the stationary
point at t ≈ 6.28984. The reference uses extra bits based on the
height numerator to resolve cancellation near that point.

The `--family quadratic` sample covers real and imaginary quadratic
fields. The reference builds each Kronecker character from prime
factors and direct square tests. It checks the Dedekind zeta function
and its derivative at both real and complex arguments. Independent
digamma and generalized Stieltjes sums give the residue, finite part
and Euler–Kronecker constant at 1. The reference evaluates the
completion, entire function and their derivatives using two real gamma
factors for both signatures. At zero it computes the derivative of the
entire function from the Taylor coefficients of the Dedekind zeta
function. The sample includes trivial zeros, endpoints, the critical
line and points close to the pole.

Use `--family periodic` to test periodic Dirichlet series with complex
rational coefficients. The reference combines Hurwitz zeta values
and derivatives at rational offsets. It also checks the pole-subtracted
value and derivative, using digamma and generalized Stieltjes constants
at 1. Samples include repeated periods, zero-mean periods and points
close to 1. Exact Bernoulli polynomials give the values at nonpositive
integers.

The `--family finite` sample checks finite Dirichlet polynomials and first derivatives
with signed integer coefficients, including sparse and empty tables.
The reference sums the complex terms directly. At integer arguments
it compares the exact rational with Python fractions as well as
checking both rounded APIs. The `exact_integer` counter records these
additional exact comparisons. For real s = k/d, removing dth powers
from each populated index exposes exact cancellations, including
irrational summands at d = 2, 4, 8 and 16. For derivatives the
reference also groups the rational weights of each prime logarithm.

Use `--family sparse` to exercise the pruned evaluation tree. These
polynomials have a last index between 256 and 65,536 with at most 16
active indices above one. The reference sums the populated terms
directly, including cases with a vanishing constant at s = 0 evaluated
at tiny complex displacements.

Every component uses all five rounding modes. The adapter verifies
the requested precision and passes exact fractions to Python. The
reference uses two working precisions with extra bits near poles
and for small components. Disagreement triggers a third evaluation.
If the last two still disagree, the program reports
`uncertain_reference` separately from a Rust `mismatch`. Either
causes a nonzero exit status. Exact Bernoulli polynomials and
reduction modulo cyclotomic polynomials resolve special values and
cancellation in character sums, including exact zeros. The fraction
comparison does not distinguish signs of zero.

Random inputs depend only on the seed, family selection and index.
Repeat the `--family` option when replaying a restricted sample.
To replay mixed case 14244 independently of the worker count, run

```sh
python3 tools/analytic_differential.py --seed 925 --random-only --start 14244 --cases 1
```

Negative indices identify the fixed regression cases. To run only
those, pass `--cases 0`. The progress lines count component and
rounding-mode comparisons. Worker CPU time includes the Rust adapter
on systems where Python reports child-process CPU time.

### Solver and matrix tolerances

The Rust adapter returns exact fractions. The driver checks reference
stability at p + 80 and p + 160 bits. The scaled error is the largest
absolute difference between corresponding entries divided by the
larger of one and the largest reference magnitude. For unordered complex
spectra, it chooses the permutation with the smallest maximum difference.

| Check | Reference | Maximum scaled error at p bits |
| --- | --- | --- |
| BDF2 and SDIRK2 | Analytic solution of y′ = 128(t² − y), y(0) = 0 at t = 1 | 2⁻¹⁵ for an absolute tolerance of 2⁻¹⁸ |
| Dense ODE output | Crossing time √2 for y(t) = t² at level 2 | 2^(4−p) |
| Brent root and minimization | Root of cos(x) − x and minimizer √2 | 2^(10−p) |
| Gauss–Kronrod and tanh–sinh | Integral of abs(x)¹³ over [−1, 1] and beta integral B(½, ½) | 2^(10−p) |
| Piecewise quadrature | Integral of (1 + abs(x))⁻² over the whole real line with a breakpoint at zero | 2^(10−p) |
| Ten-node Gaussian rules | Degree 18 or 19 moments of the Legendre, normal, beta, gamma, Jacobi and generalized Laguerre weights | 2^(4−p) |
| Automatic and central difference Jacobians | Analytic derivatives of exp(xy) and sin(x + y) | 2^(4−p) |
| Lanczos | Three leading eigenvalues of a tridiagonal matrix from a cosine formula | 2^(4−p) |
| Tridiagonal LU | Dense determinant and solves for a nonsymmetric matrix and its transpose | 2^(4−p) |
| Pivoted QR | Quadratic least-squares coefficients and residual norm from mpmath QR on nine irregular nodes | 2^(4−p) |
| Real singular values and SVD fits | mpmath SVD and independent QR fits, with λI appended to the design for ridge regression | 2^(4−p) |
| Poisson, screened Poisson and heat equations | Dense LU and matrix exponential of the 9×9 difference operator for a 3×3 grid with spacings 2 and ½ | 2^(4−p) |
| Finite differences on irregular nodes | Order 0 through 8 at a node and between nodes, by differentiating a Vandermonde interpolant | 2^(4−p) |
| Barycentric interpolation | Blend local polynomials of degrees 0, 2, 5 and 8 and differentiate their quotient at and between nodes | 2^(4−p) |
| Natural, clamped, periodic and not-a-knot splines | Dense system in knot curvatures, polynomial values, first two derivatives and definite integral | 2^(4−p) |
| Akima and modified Akima splines | Exact rational secants and cubic Hermite basis for values, first two derivatives and definite integral | 2^(4−p) |
| Real FFT and inverse | Direct sums for 46- and 210-point signals and independent half spectra | 2^(4−p) |
| Two-dimensional complex and real FFTs and inverses | Direct sums for 6×10, 5×11 and 13×3 matrices, with independent Hermitian spectra for real inverses | 2^(4−p) |
| Two-dimensional DCT-II and inverse | Direct cosine products and normalized transposed weights | 2^(4−p) |
| DST-I, DST-II and inverses | Direct sine sums on interior and midpoint grids in one and two dimensions | 2^(4−p) |
| Chebyshev interpolation, derivative and integrals | Ordinary polynomial coefficients from a Vandermonde solve on interior and endpoint grids | 2^(4−p) |
| Fejér I and Clenshaw–Curtis quadrature | Transposed Vandermonde system with analytic polynomial moments | 2^(4−p) |
| Trust-region minimization and constrained least squares | Quartic minimum at ∛2 and projection of (2, 3) onto the unit disk | 2^(10−p) |
| Complex row and column Gram matrices | Products AAᴴ and AᴴA in mpmath | 2^(4−p) |
| Complex singular values and spectral condition number | mpmath SVD and ratio of largest to smallest singular value | 2^(4−p) |
| Complex least squares, ridge fit and wide pseudoinverse | High-precision normal equations on well-conditioned 3×2 designs and their adjoints | 2^(4−p) |
| Complex 3×3 matrix exponential, square root and logarithm | mpmath matrix functions | 2^(4−p) |
| Hermitian and generalized eigenvalues, including QZ | mpmath Hermitian eigensolver and ordinary eigenvalues of B⁻¹A | 2^(4−p) |
| Sparse iterative refinement | Dense LU solution | 2^(4−p) |

These thresholds apply to the selected test problems. See the
[numerical guide](numerics.md#independent-accuracy-checks) for solver
diagnostics and the [fuzzing guide](../fuzz/README.md) for complementary
checks of exact identities, probability counts and matrix derivatives.

## Checking the optimized C interface under Valgrind

On Linux with a C compiler and Valgrind installed, run these commands
from the repository root. They build the shared library in release mode
and check every C fixture, including the matrix functions and smoke tests.

```sh
tools/check_ffi_memory.sh
tools/check_ffi_memory.sh --no-default-features
```

The checks use Memcheck with origin tracking and fail on definite
or indirect leaks. Optimization matters for floating-point workspaces.
In a repeated clone of a Rust enum, LLVM can move the normal number's
significand length test ahead of the variant check. A zero has no
significand. `Float::zeros` and `Matrix::zeros_with_precision` construct
positive zeros directly, which avoids testing inactive storage.
