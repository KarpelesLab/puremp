
## Exact Bernoulli and Euler numbers

Enable `rational` to compute individual values, all Bernoulli numbers up
to an index, polynomial values at rational arguments and integer power
sums. These operations use integer arithmetic throughout, including in
`no_std` builds with an allocator.

```rust
use puremp::{Int, Rational};

let b = Rational::bernoulli_numbers(12)?;
assert_eq!(b[1], "-1/2".parse()?);
assert_eq!(b[12], "-691/2730".parse()?);
assert_eq!(Int::euler_number(6)?, Int::from(-61));
let half: Rational = "1/2".parse()?;
assert_eq!(half.euler_polynomial(6)?, "-61/64".parse()?);
assert_eq!(Int::from(10).power_sum(3)?, Int::from(3025));
# Ok::<(), puremp::Error>(())
```

Use `bernoulli_numbers(n)` when you need the whole row. Each step
applies the derivative operator `(1+t²) d/dt` with `t = tan(x)` to
update the coefficients. The odd derivatives at zero give the tangent
numbers and hence the even Bernoulli numbers. Rows of 64 to 1024 tangent
numbers apply four derivatives per step. After an even number of
derivatives, the linear coefficient gives the next tangent number.
Twice the linear coefficient plus six times the cubic coefficient gives
the one after that.

The signed Euler numbers satisfy `Eₙ = 2ⁿ Eₙ(1/2)`. Their absolute
values at even indices are the derivatives of secant at zero.

### Reusing a polynomial

With both `rational` and `poly`, construct a `Poly<Rational>` once to
inspect coefficients, differentiate, or evaluate at several arguments.
The coefficients are in ascending powers of X. Both families satisfy
`Pₙ′ = n Pₙ₋₁`.

```rust
# #[cfg(feature = "poly")]
# {
use puremp::{Poly, Rational};

let b = Poly::<Rational>::bernoulli(3)?;
let e = Poly::<Rational>::euler(3)?;
assert_eq!(b.coeff(1), "1/2".parse()?);
assert_eq!(e.coeff(0), "1/4".parse()?);
for x in ["-2/3", "0", "5/4"] {
    let x: Rational = x.parse()?;
    assert_eq!(b.eval(&x), x.bernoulli_polynomial(3)?);
    assert_eq!(e.eval(&x), x.euler_polynomial(3)?);
}
# }
# Ok::<(), puremp::Error>(())
```

The coefficient of `X^(n−k)` is `binomial(n,k) Pₖ(0)`. Construction
uses one row of tangent numbers. For Bernoulli polynomials, odd k above
one give zero. For Euler polynomials, positive even k give zero and
`E₂ⱼ₋₁(0) = (−1)^j Tⱼ / 2^(2j−1)` for tangent number Tⱼ.

### Power sums

`N.power_sum(k)` returns the integer sum of the kth powers of 1 through
N. For exponents through 5 it uses closed forms based on the triangular
number `N(N+1)/2`. For a small endpoint relative to the exponent, it
factors out common powers of primes. Each integer occurs once by
choosing its prime factors in descending order. Primes p above √N
with the same `floor(N/p)` share the sum over all possible remaining
factors. This path processes at most 14,336 indices.

For larger endpoints the formula is
`(Bₖ₊₁(N+1) − Bₖ₊₁(0)) / (k+1)` for k > 0. The constant cancels
before evaluation. With a wide endpoint, the algorithm sums adjacent
terms in powers of `(N+1)²` and squares the base at each level. This
balances the sizes of the operands in the largest multiplications.

### Limits

The maximum Bernoulli index or degree is 2048. The maximum Euler index,
Euler degree, power sum exponent or n in ζ(−n,x) is 2047. The following
products must be at most 262,144, with `b` the larger bit length of the
reduced numerator and denominator of x.

| Operation | Product |
| --- | --- |
| Bₙ(x) | n × b |
| Eₙ(x) | (n+1) × (b+1) |
| ζ(−n,x) | (n+1) × b |
| Sum of kth powers from 1 to N | (k+1) × bit length of N+1 |

Exceeding a limit gives `Error::ResourceLimit`. A negative N or a
nonpositive argument x for Hurwitz zeta gives `Error::Domain`.

### Recovering an isolated value

For an even n ≥ 32 the von Staudt–Clausen theorem gives the reduced
denominator D of Bₙ as the product of the primes p for which p−1
divides n. Both targets below are integers. Their signs follow from
n modulo 4.

```text
D |Bₙ| = 2 n! D (2/π)ⁿ ζ(n) / 2^(2n)
  |Eₙ| = 2 n! (2/π)^(n+1) β(n+1)
```

Write either expression as `A (2/π)^s L(s) / 2^h`. The implementation
retains 24 fractional bits through the Euler product for L and then
rounds to the nearest integer. The following error estimates are in
units of 2⁻²⁴.

1. For the power, choose w at least `bit_length(A) − h + 24 + 16`,
   rounded up to a whole limb. The crate's 65,536-bit reciprocal table
   differs from 2/π by less than two units at its own precision. Taking
   its first w bits adds less than one unit at precision w. All factors
   are in `[0,1]`, so multiplication adds at most the two input errors and
   one truncation unit. Induction gives less than `(4s−1) / 2^w` absolute
   error in the power. After scaling by `A 2^(24−h)` and truncating, the
   integer y differs from the scaled leading term by less than two.
2. Let q be two raised to the ceiling of `bit_length(y)/s`. Then
   `q^s > y`. Since `n! ≤ 2^(11n)` and `D ≤ 2^(12(n/2+1))` by counting
   odd candidates and 2, `bit_length(y) ≤ 17s` and w fits the table.
   Thus q ≤ 131,072. Omitting primes above q removes only terms indexed
   by integers at least q. The integral test bounds the resulting error by
   `(y+2) q^(−s) (1+q/(s−1)) < 13,000`.
3. For each prime use `y + floor(y/(p^s−1))` when its character is 1,
   `y − floor(y/(p^s+1))` when it is −1 and leave y unchanged at zero.
   Each step costs less than one unit, and any subsequent product of
   factors is bounded by ζ(s) < 2. The total error is below
   `13,000 + 2(q+2) < 2^23`, less than half a unit in the final integer.

To compare all supported even indices with the derivative recurrences
and check the reciprocal against an independent arctangent calculation,
run

```sh
cargo test --release --no-default-features --features rational --lib all_products_match_derivatives -- --ignored
cargo test --no-default-features --features float --lib certify_reciprocal
```

### Benchmarks and cross-checks

The timing test prints medians of five calibrated batches. It covers
isolated values, whole rows, short sums, billion-term sums and endpoints
at the bit budget. The other commands compare the batched recurrence
with individual derivatives and test both polynomial families and power
sums at their maximum degrees.

```sh
cargo test --release --no-default-features --features rational --test bernoulli bernoulli_timings -- --ignored --nocapture
cargo test --release --no-default-features --features rational --lib largest_batched_rows -- --ignored
cargo test --release --no-default-features --features rational,poly --test bernoulli limits -- --include-ignored
```
