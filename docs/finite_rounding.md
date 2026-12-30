
### Rounding a finite polynomial near zero

For a tiny imaginary argument it, the real part of 1 + 2^(−it)
is strictly below 2. Rounding the cosine to 2,000 bits before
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
after the integer A are Mₖ (−s)ᵏ/k! for k ≥ 1. A correction
strictly on one side of an exactly represented A can resolve
directed rounding and ties even when smaller than a working ulp.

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
