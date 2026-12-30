# Taylor series and Padé approximants

The `series` feature includes exact rational coefficients and works
with `no_std` and an allocator. Enable `float` as well to use
`Taylor<Float>`. The coefficient of degree *k* is the derivative of
order *k* divided by `k!`. All operations retain the specified order,
including any trailing zeros, unless differentiation, integration or
solving a differential equation changes the number of known coefficients.

## First-order linear differential equations

Given *a* and *b* through degree *n*, `a.solve_linear_ode(&b, y0)`
solves *y′* = *a y* + *b* with *y*(0) = *y₀* through degree *n* + 1.
For example, the solution of *y′* = 2*t y*, *y*(0) = 1 is exp(*t*²).

```rust
use puremp::{Rational, Taylor};

let t = Taylor::variable(Rational::ZERO, 7);
let b = Taylor::constant(Rational::ZERO, 7);
let y = (&t + &t).solve_linear_ode(&b, Rational::ONE)?;
assert_eq!(y.order(), 8);
assert_eq!(y.derivative(8), Some(Rational::from(1680)));
# Ok::<(), puremp::Error>(())
```

The two inputs must have equal orders. Each new coefficient divides
by its degree, so in characteristic *p* the solution order must be
less than *p*. This restriction also applies to homogeneous equations.

## Second-order linear differential equations

Use `a.solve_second_order_ode(&b, &f, value, slope)` for
*y″* = *a y′* + *b y* + *f*. All three inputs must have the same
order *n*. Given the initial value and slope, the solution has order
*n* + 2. For example, the equation *y″* = −*y* with initial value 0
and slope 1 gives the sine series.

```rust
use puremp::{Rational, Taylor};

let zero = Taylor::constant(Rational::ZERO, 8);
let minus_one = Taylor::constant(-Rational::ONE, 8);
let y = zero.solve_second_order_ode(&minus_one, &zero, Rational::ZERO, Rational::ONE)?;
let t = Taylor::variable(Rational::ZERO, 10);
assert_eq!(y, t.sin()?);
# Ok::<(), puremp::Error>(())
```

The solver integrates *y* and its derivative together. As with the
first-order solver, every degree through the solution order must be
invertible. For an equation with a nonconstant coefficient multiplying
*y″*, first divide through by that series using `checked_div`. This
requires a nonzero invertible constant term.

## Rational powers and real roots

`pow_ratio(p, q)` first reduces the exponent. If the reduced denominator
is odd, the input may have a negative center. For example, the real
cube root of −8 + *t* starts at −2 and has slope 1/12.

```rust
use puremp::{Rational, Taylor};

let x = Taylor::variable(Rational::from(-8), 6);
let y = x.cbrt()?;
assert_eq!(y, x.rootn(3)?);
assert_eq!(y, x.pow_ratio(2, 6)?);
assert_eq!(y.derivative(1), Some("1/12".parse()?));
assert_eq!(y.pow(3), x);
assert_eq!(x.pow_ratio(-2, 3)?, y.pow(2).checked_recip()?);
# Ok::<(), puremp::Error>(())
```

At zero only nonnegative integer powers are supported. A nonintegral
power there can require fractional powers of the offset or additional
input coefficients. For exact rational expansions, the numerator and
denominator of the center must both admit the reduced root. Floating-point
constants use `checked_rootn` or `checked_pow_ratio` to round the
real power once. Later coefficients use the differential identity
*q x y′* = *p x′ y* with roundoff at the working precision.
Power and square-root recurrences track binary scales separately so an
intermediate product can exceed the floating-point exponent range when
the coefficient still fits. An out-of-range coefficient returns
`Error::Overflow`. At a zero center, positive integer powers use checked
truncated products in the same order as `pow`.
When the reduced numerator has magnitude greater than one, the exact
rational constant power has a limit of 2²⁴ bits each for its numerator
and denominator. Exceeding the limit returns `Error::ResourceLimit`.

## Implicit equations

Use `x.solve_implicit(initial, equation)` to expand a branch of
*F*(*x*, *y*) = 0. The callback returns both the residual and its
partial derivative with respect to *y*, holding *x* fixed. For example,
the solution of *y* = 1 + *t y*² with *y*(0) = 1 generates the
Catalan numbers.

```rust
use puremp::{Rational, Ring, Taylor};

let t = Taylor::variable(Rational::ZERO, 6);
let y = t.solve_implicit(Rational::ONE, |t, y| {
    let ty = t * y;
    let residual = y - &y.one() - &ty * y;
    let partial = y.one() - (&ty + &ty);
    Ok((residual, partial))
})?;
assert_eq!(y.coefficients(), [1, 1, 2, 5, 14, 42, 132].map(Rational::from));
# Ok::<(), puremp::Error>(())
```

Newton iteration calls the equation at increasing orders. Construct
constants at the order of the supplied arguments. The value of *F* at
the initial point must be exactly zero, even for floating-point inputs,
and the partial derivative there must be invertible. No division by
the degree is needed, so the solver also works in finite characteristic.

## Lambert W

The equation *w* exp(*w*) = *x* defines two real branches. Use
`lambert_w` for the branch through zero. Its derivatives at zero
are (−*k*) raised to the power *k* − 1 for *k* ≥ 1.

```rust
use puremp::{Rational, Taylor};

let t = Taylor::variable(Rational::ZERO, 8);
let w = t.lambert_w()?;
assert_eq!(w.derivative(4), Some(Rational::from(-64)));
assert_eq!(&w * &w.exp()?, t);
# Ok::<(), puremp::Error>(())
```

Rational coefficients require the principal branch at zero. For
`Float`, the principal branch accepts centers greater than −1/e.
Use `lambert_wm1` for the lower branch between −1/e and 0. Both
branches become ill-conditioned near −1/e. Increase the precision
if the scalar result rounds to the singular value −1.

## Substitution

Use `compose` when the argument of a known series is itself a series.
For example, substituting *t*² in the geometric series produces the
expansion of 1/(1 − *t*²).

```rust
use puremp::{Rational, Ring, Taylor};

let t = Taylor::variable(Rational::ZERO, 6);
let geom = (&t.one() - &t).checked_recip()?;
let evens = geom.compose(&t.pow(2))?;
assert_eq!(evens.coefficients(), [1, 0, 1, 0, 1, 0, 1].map(Rational::from));
# Ok::<(), puremp::Error>(())
```

Both orders must match. The inner constant must be zero because otherwise
an unknown high coefficient could affect even the constant of the result.
Use `eval` to evaluate the stored polynomial at an offset.

## Reversion

Use `revert` to recover the input offset from an output offset. Solving
*y* = *t* − *t*² near zero gives the Catalan coefficients.

```rust
use puremp::{Rational, Taylor};

let t = Taylor::variable(Rational::ZERO, 6);
let f = &t - &t.pow(2);
let g = f.revert()?;
assert_eq!(g.coefficients(), [0, 1, 1, 2, 5, 14, 42].map(Rational::from));
assert_eq!(f.compose(&g)?, t);
assert_eq!(g.compose(&f)?, t);
# Ok::<(), puremp::Error>(())
```

The constant must vanish and the linear coefficient must be known and
invertible. For a series about another point, first subtract its value
at that point. Newton iteration works in positive characteristic
because it only needs the inverse of the linear coefficient. For long
rational expansions of *a t* + *b tᵐ* with small *m*, reversion uses
the coefficient formula from Lagrange inversion. For the multiplicative
inverse 1/*f*, use `checked_recip` on a series with invertible constant.

## Padé approximation

Use `pade(m, n)` to match a series by a numerator of degree at most *m*
divided by a denominator of degree at most *n*. The denominator starts
with one. Here the `[2/2]` approximation to exp(*t*) matches all five
coefficients through degree four.

```rust
use puremp::{Rational, Taylor};

let exp = Taylor::variable(Rational::ZERO, 4).exp()?;
let ratio = exp.pade(2, 2)?;
assert_eq!(ratio.to_taylor(4)?, exp);
assert_eq!(ratio.checked_eval(&Rational::ONE)?, "19/7".parse()?);
# Ok::<(), puremp::Error>(())
```

Only coefficients through degree *m* + *n* are used. Missing input or
the absence of a normalized solution returns `Error::Domain`. A simpler
ratio may already match every requested coefficient. Evaluating at a
pole returns `Error::DivisionByZero`. Further terms from `to_taylor`
describe the ratio. Matching a series alone gives no bound on the
approximation error away from the expansion point.

## Circular and hyperbolic functions

For rational coefficients at the origin, `tan`, `asin`, `atan`, `sinh`,
`cosh`, `tanh`, `asinh` and `atanh` give exact series. Use `sin_cos` or
`sinh_cosh` to compute both members of a pair together. For example,
the fifth derivative of tan at zero is 16.

```rust
use puremp::{Rational, Taylor};

let t = Taylor::variable(Rational::ZERO, 9);
assert_eq!(t.tan()?.derivative(5), Some(Rational::from(16)));
let (s, c) = t.sinh_cosh()?;
assert_eq!(s.checked_div(&c)?.atanh()?, t);
# Ok::<(), puremp::Error>(())
```

For `Float`, `asin`, `acos` and `atanh` require a center strictly between
−1 and 1. The real branch of `acosh` requires a center greater than 1.
The constants for `acos` and `acosh` at nonsingular rational points
require a floating-point expansion. Angles are in radians.

## Precision and cost

Rational elementary expansions require representable constants. For
example, exp can start at zero, ln at one and sqrt at a positive rational
square. For real expansion points outside those sets, use `Float` within
the analytic domain. Roundoff affects intermediate terms, especially for
inverse series and nearly singular Padé problems. Use extra precision and
check the result at higher precision. Intermediate binary exponents must
fit in `i64`.

Composition skips terms that cannot contribute to the requested order.
Exact composition uses wider blocks for low-degree inner polynomials
and stores only the coefficients their powers can reach. Products skip
long gaps between nonzero terms, including for rounded coefficients.
Enabling `poly` permits packed multiplication for dense rational
coefficients. With `poly`,
division by a long dense exact series solves first for the low terms,
then uses a product to find the residual. For a reciprocal, Newton's
method reuses the low terms to solve for the rest. Dense exact exponentials
and first-order linear differential equations use the same block splitting,
with each row scaled by its degree. Floating-point division and composition keep the
original evaluation order. Exact division skips long gaps between
nonzero denominator terms. Exact recurrences for exp, ln and paired
trigonometric functions skip trailing zero terms.
For sparse exact square roots, the identity 2*x y′* = *x′ y* lets each
new coefficient depend only on the nonzero terms of *x*. Padé
approximation uses polynomial Euclidean division and linear coefficient
storage.
