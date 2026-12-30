
### Rounding a finite polynomial near zero

For small nonzero t, the real part of 1 + 2^(−it) is strictly
below 2. Rounding the cosine to 2,000 bits before
adding 1 can lose this distinction. Both partial sum methods
keep the exact value at zero separate through final rounding.

```rust
use puremp::{Complex, Float, Int, RoundingMode::*, lfunctions::DirichletSeries};

let a = DirichletSeries::zeta(2)?;
let t = Float::from_int_exp(&Int::ONE, -6000, 1, Nearest);
let s = Complex::new(Float::zero(1), t);
let below = a.checked_complex_partial_sum(&s, 113, TowardNegative)?;
let above = a.checked_complex_partial_sum(&s, 113, TowardPositive)?;
let two = Float::from_f64(2., 113, Nearest);
assert_eq!(below.re, two.next_down());
assert_eq!(above.re, two);
# Ok::<(), puremp::Error>(())
```

Write A = ∑ a(n) and Mₖ = ∑ a(n) (ln n)ᵏ. The Taylor terms
after the integer A are Mₖ (−s)ᵏ/k! for k ≥ 1. The evaluator
bounds their sum and adds the exact integer A to each real endpoint,
rounding directly to the requested precision. Agreement certifies
the real result even when A has more bits than the working precision
or the correction is much smaller than one working ulp of A.

The first derivative uses −Mₖ₊₁ (−s)ᵏ/k! starting at k = 0. The
extra logarithm increases the bound on the absolute coefficient
sum by at most a factor of 16 because n ≤ 2²⁰.

For dense tables, the evaluator computes one logarithm per prime
and adds logarithms along the prime factorization of each index.
Only primes up to √N need a cached logarithm. For short or sparse
tables it computes one logarithm per active index above 1.

If an enclosure of Mₖ contains zero, the code can expand
ln n = ∑ eₚ(n) ln p using the prime exponents of n. It combines
the integer weights of each product of prime logarithms before
evaluation. For instance, (1−2^(−s))(1−3^(−s)) has A = M₁ = 0
because ln 6 = ln 2 + ln 3. The first nonzero term is quadratic.

For r = |Re s| + |Im s| the expansion uses an upper bound q
for 16r with q ≤ 2⁻¹⁶. All indices satisfy ln n < 16. With C
an upper bound for ∑ |a(n)| over n > 1, the absolute tail after
degree d is at most 2 C q^(d+1). Using
|Im(sᵏ)| ≤ k |Im s| r^(k−1) bounds the imaginary tail by
32 C |Im s| q^d. This retains accuracy close to the real axis.

The degree can grow to 32, with at most 2²³ products of active
coefficients and powers per pass. Exact grouping has a separate
budget of 2²¹ units covering trial divisions, recursion, integer
limbs, prime keys and logarithms. Exhausting that budget leaves
the numerical moment enclosure in place. An inconclusive Taylor
evaluation falls back to the ordinary prime factorization method.
