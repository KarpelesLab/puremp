
### Logarithmic derivatives at prime powers

Write F(s) = ∑ a(n)n^(−s) with a(1) = 1 and a multiplicative.
The output stores integers b(1), …, b(N) under the convention

```text
−F′(s)/F(s) = ∑ₚ ∑_{j≥1} b(pʲ) log(p) p^(−js).
```

Entry n−1 is b(n). The missing weight is log(p) for **every**
positive power pʲ, including j > 1. Index 1 and indices divisible
by two distinct primes have value zero. All statements hold
coefficientwise through N, with no analytic convergence assumption.

For ζ all prime powers give 1. For ζ(s) ζ(s−1) the values are
1 + pʲ. In particular b(4) = 5, although a(4) = 7.

```rust
use puremp::{Int, lfunctions::DirichletSeries};

let f = DirichletSeries::divisor_sigma(1, 12)?;
let b = f.log_derivative_coefficients()?;
assert_eq!(b[3], Int::from(5));
assert_eq!(b[5], Int::ZERO);
assert_eq!(b[7], Int::from(9));
assert_eq!(DirichletSeries::from_log_derivative_coefficients(&b)?, f);
# Ok::<(), puremp::Error>(())
```

At p let A(X) = 1 + ∑ a(pʲ) Xʲ. The local generating function
B(X) = ∑ b(pʲ) Xʲ equals X A′(X)/A(X). For a denominator
∏ᵢ(1−αᵢX), this gives b(pʲ) = ∑ᵢ αᵢʲ, the positive-index
power sums. The identity X A′ = A B gives

```text
j a(pʲ) = b(pʲ) + ∑_{i=1}^{j−1} a(pⁱ) b(p^{j−i}).
```

The forward direction first checks multiplicativity on all known
indices. It then evaluates this recurrence by increasing exponent
at each prime. The inverse checks the support, solves for each
a(pʲ) by exact division by j, and fills all other coefficients by
multiplying over coprime factors. As the equations are triangular,
a failed division precludes an integral solution. For instance,
b(2) = 1 and b(4) = 0 would require a(4) = 1/2.

The index sieve takes O(N log log N) work and O(N) space. Once the
splits are known, a prime p needs at most ⌊logₚ N⌋ terms, with
one multiplication per pair of positive exponents whose sum fits.
Only primes up to √N need more than one term. Each direction
accepts 1 ≤ N ≤ 2²⁰. Each table has a budget of 2²² magnitude limbs
of 64 bits, including intermediate accumulators in the output.
Invalid data gives `Error::Domain`, and a size limit gives
`Error::ResourceLimit`.

An independent check uses Ω(n), the number of prime factors counted
with multiplicity. Additivity of Ω makes D(a)(n) = Ω(n) a(n) a
derivation under Dirichlet convolution. Thus D(a) = a * b, as can
also be seen by summing the local identities over the primes dividing
n. This yields a second algorithm in each direction via convolution
with the inverse of a, or by solving successively for a(n).

To compare both directions on σ₁ through 65,536, run

```sh
cargo test --release --no-default-features --features lfunctions \
  --test lfunctions_benchmark -- log_derivative --ignored --nocapture --test-threads 1
```

The benchmark checks equality before timing nine alternating pairs.
It precomputes Ω for the convolution algorithms and includes sieve
construction in the prime-power algorithms.
