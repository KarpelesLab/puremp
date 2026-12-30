# Rational Euler factors

At a prime p, set X = p^(−s). An `EulerRatio` stores F(X) = A(X)/B(X)
with integer coefficients and A(0) = B(0) = 1. This includes generating
functions with zeros, such as a local factor of the Möbius series or
of a quotient of two L-functions. Pass the numerator first and write
each polynomial in ascending degree order. Trailing zeros are discarded.

The method `f.quotient(&g)` divides the local functions represented by
two [Euler factors](euler_factors.md). For f = 1/B and g = 1/A the
result is A/B. `ratio.to_euler_factor()` converts back when B/A is
an integer polynomial. `ratio.reduced()` cancels the polynomial GCD.
Products, division and equality otherwise retain the supplied factors.
For example, (1−X²)/(1−X) and (1+X)/1 become equal after reduction.

## Building a multiplicative table

The ratio ζ(s)/ζ(2s) gives the indicator of squarefree integers.
Another example is ζ(s−1)/ζ(s), whose coefficient at n is Euler's
totient φ(n). At p the numerator is 1−X and the denominator is 1−pX.

```rust
use puremp::{Int, lfunctions::{DirichletSeries, EulerProductPlan, EulerRatio}};
let plan = EulerProductPlan::new(1000)?;
let phi = plan.expand_ratios(|p| {
    EulerRatio::new(vec![Int::ONE, Int::MINUS_ONE], vec![Int::ONE, -Int::from(p)])
})?;
assert_eq!(phi.coefficient(60), Some(&Int::from(16)));
assert_eq!(phi.summatory(1000)?, DirichletSeries::euler_phi_summatory(1000)?);
# Ok::<(), puremp::Error>(())
```

For a single table use `DirichletSeries::from_euler_ratios(through, callback)`.
Both calls visit the primes in increasing order. They read only the
first coefficient A₁−B₁ when p² exceeds the table bound. Smaller primes
use the recurrence from B·F = A through the last required prime power.

## Local calculations

`coefficients(n)` includes the constant term. For a single distant
index, `coefficient(j)` computes only the required parity at each
Bostan–Mori step. The recurrence also works when deg A ≥ deg B.
Common substitutions X ↦ Xʳ first reduce the index or give zero if r
does not divide j. A polynomial with denominator one uses direct indexing.

Write B = ∏(1−αX) and A = ∏(1−βX). For j > 0 the coefficient
of Xʲ in X·F′/F is ∑αʲ − ∑βʲ. The methods `power_sum(j)` and
`power_sums(n)` use this sign convention, with deg B − deg A at
index zero. The signed sums add on multiplication, change sign on
inversion, and multiply termwise on `tensor`. The same formulas apply
to `base_change`, `scale_parameters` and `substitute_power` on each side.

Each polynomial has the existing local limits of degree 4,096 and
2²² magnitude limbs. Large intermediate factors can reach those limits
even when a simplified result would fit. For nontrivial unequal inputs
the optional GCD checks maximum degree d ≤ 128, maximum coefficient bit
length h ≤ 16,384, and d³(h+16) ≤ 2²⁷. Tables have inclusive endpoint
at most 2²⁰ and the existing work and storage limits. Isolated indices
can range through 2⁶⁴−1 subject to integer growth limits.

## Reconstructing a ratio

`EulerRatio::from_coefficients(prefix, m, n)` requires the constant one
and at least m+n further coefficients. It finds the exact Padé approximant
with numerator degree at most m and denominator degree at most n. A
nonintegral polynomial or inconsistent extra coefficient is rejected.
The series determines at most one such function, since the difference
of two candidates has numerator of degree at most m+n and vanishes
through that degree. A finite prefix by itself gives no guarantee
about an unknown infinite series.

`EulerRatio::from_power_sums(traces, m, n)` accepts the signed rank
followed by at least m+n signed power sums. It first applies Newton's
identities to obtain the Taylor coefficients, requiring exact division
at each step. It checks both the rank and any additional supplied traces.

```rust
use puremp::{Int, lfunctions::EulerRatio};
let c = [1, 2, 2, 2].map(Int::from);
let f = EulerRatio::from_coefficients(&c, 1, 1)?;
assert_eq!(f.numerator().coeffs(), &[Int::ONE, Int::ONE]);
assert_eq!(f.denominator().coeffs(), &[Int::ONE, Int::MINUS_ONE]);
assert_eq!(f.coefficient(u64::MAX)?, Int::from(2));
assert_eq!(EulerRatio::from_power_sums(&f.power_sums(6)?, 1, 1)?, f);
# Ok::<(), puremp::Error>(())
```

Reconstruction uses the same degree and height checks as reduction,
with d = m+n and h taken over the first d+1 entries. These checks
also apply to the coefficients recovered from power sums. The usual
table limits apply when verifying extra terms.
