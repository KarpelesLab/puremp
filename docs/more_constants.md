## Additional correctly rounded constants

With the `float` feature these methods support all five rounding modes,
including in a `no_std` build with an allocator.

| Method on `Float` | Value |
| --- | --- |
| `tau` | Full turn in radians, τ = 2π |
| `sqrt_pi` | √π |
| `inv_pi` | 1/π |
| `golden_ratio` | φ = (1 + √5)/2 |
| `apery` | Apéry’s constant ζ(3) |
| `glaisher` | Glaisher–Kinkelin constant A |
| `khinchin` | Khinchin’s constant K for continued fractions |

```rust
use puremp::{Error, Float, RoundingMode::*};

let lo = Float::checked_khinchin(113, TowardNegative)?;
let hi = Float::checked_khinchin(113, TowardPositive)?;
assert_eq!(lo.next_up(), hi);
assert_eq!(Float::checked_apery_with_limit(128, Nearest, 64),
           Err(Error::ResourceLimit));
assert_eq!(Float::tau(128, Nearest),
           Float::pi(128, Nearest).checked_ldexp(1)?);
# Ok::<(), Error>(())
```

For each `name`, `checked_name(precision, mode)` allows 4,096 extra
working bits. Use `checked_name_with_limit(precision, mode, max_work_bits)`
to set the total budget in fractional bits. Zero precision requests one
significant bit. Both checked methods return `Error::ResourceLimit` if
the rounded enclosure endpoints still differ at the limit. The ordinary
`name(precision, mode)` allows 65,536 extra bits and panics on failure.

The working precision ceiling is 2³⁰ − 1 bits for the first five methods.
Glaisher and Khinchin use between 16 and 32,768 working bits, including
guard bits. They generate exact tangent numbers, whose table size in
bits grows roughly as the square of the term count times its logarithm.
Computing it by repeated differentiation takes roughly cubic work in the
term count, up to logarithmic factors. The bit budget controls precision.
Integer products and the tangent table can use more space.

### Elementary constants and ζ(3)

At working precision w, one unit means 1/S with S = 2ʷ. If P/S approximates
π with a known error, doubling doubles the error. Taking a square root
or reciprocal cannot enlarge the error on this interval between P/S
and π, since both arguments exceed one. Integer square root of P·S or
division of S² by P costs less than one additional unit. For φ, halving
the sum of S and the integer square root of 5S² gives the exact floor
after truncation.

Apéry’s constant uses the Amdeberhan–Zeilberger identity

```text
64 ζ(3) = Σ_{n≥0} (−1)^n (205n² + 250n + 77) (n!)^10 / ((2n+1)!)^5.
```

Binary splitting sums a rational prefix exactly. The factorial factor
decreases by a ratio below 1/1024 while the polynomial grows by a ratio
below seven. After k terms, the alternating remainder for ζ(3) is at
most `9(k+1)² · 2^(−10k)`. The choice of k makes this less than one
unit. The final division costs less than one more.

### Glaisher–Kinkelin

Write H for the product of jʲ over 1 ≤ j < N. Euler–Maclaurin summation
for x ln x gives

```text
ln A = ln H − (N(N−1)/2 + 1/12) ln N + N²/4
       + Σ_{j=2}^m B_{2j} / (2j(2j−1)(2j−2) N^(2j−2)) + R.
```

The magnitude of R is at most the magnitude of the last included term.
This follows by bounding the periodic Bernoulli polynomial by |B₂ₘ| and
integrating the derivative of order 2m over the remaining half-line.

N is the first power of two at least w/3 and m = ceil(w/9) + 2.
A product tree keeps the leading w bits of partial hyperfactorials.
A truncation changes their logarithm by at most two units. Counting
repeated squarings with multiplicity costs at most N units per tree
level. Scaling by a power of two removes the large N(N−1)/2 multiple
of ln N exactly before taking the logarithm.

### Khinchin

Summation by parts in the defining product gives
`ln K · ln 2 = Σ_{j≥2} ln(j/(j−1)) ln((j+1)/j)`.
Evaluate the terms through M, a power of two near √w, using prime
logarithms. For the rest, expand `−ln(1−x) ln(1+x)` at x = 1/j and
sum over j > M. With hₖ the alternating harmonic sum through k this
adds

```text
Σ_{n≥1} h_{2n−1} / n · (ζ(2n) − Σ_{j=1}^M j^(−2n)).
```

Since 0 < hₖ ≤ 1 and the parenthesis is at most `M^(1−2n)/(2n−1)`,
the tail after t terms is at most `M^(−2t−1)/(1−1/M²)`. Taking
t = ceil(w/(2 log₂ M)) makes this less than one unit. Exact tangent
numbers Tₙ give `ζ(2n) = π^(2n) Tₙ / (2 (2n−1)! (4^n−1))`.
If π has error at most r units, the error in the logarithm of the
computed power is at most 2n(r+1) units, including truncations.
The relative error is at most twice that bound when the log error is
at most 1/2. Both K and A use an exponential enclosure for the final
rounding decision.
