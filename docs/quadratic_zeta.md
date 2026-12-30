
## Quadratic Dedekind zeta functions

For the quadratic field K of fundamental discriminant D, let χ be
the primitive Kronecker character (D/·). Then ζ_K(s) = ζ(s)L(s,χ).
For example, ℚ(i) has D = −4. Its ideals of norm n are counted by
one quarter of the representations of n as a sum of two squares.

```rust
use puremp::{Int, Rational, lfunctions::QuadraticZeta};

let k = QuadraticZeta::new(-4)?;
assert_eq!(k.coefficients(10)?.coefficient(5), Some(&Int::from(2)));
assert_eq!(k.summatory(10)?, Int::from(9));
assert_eq!(k.zeta_at_nonpositive(0)?, "-1/4".parse::<Rational>()?);
# Ok::<(), puremp::Error>(())
```

Pass the field discriminant. The field ℚ(√2) has D = 8, whereas
ℚ(√5) has D = 5. With the `numberfield` feature a quadratic maximal
order supplies D via `order.quadratic_zeta()`. The character table
limits |D| to 65,536. The existing `Order::dedekind_zeta_coefficients`
also accepts larger discriminants by evaluating Kronecker symbols
directly at primes.

### Counting ideals

The Euler denominator at p is (1−X)(1−χ(p)X). It is (1−X)² for a split
prime, 1−X² for an inert prime and 1−X for a ramified prime. The
coefficient table uses a sieve and the two-term prime-power recurrence
through N ≤ 2²⁰. Every coefficient is at most the number of divisors of n,
so small integers suffice during the sieve.

For a single count through N ≤ 2⁴⁸, set r = ⌊√N⌋ and S(x) = ∑_{d≤x} χ(d).
Summing χ(d) over md ≤ N gives

```text
A(N) = ∑_{j=1}^r (χ(j) ⌊N/j⌋ + S(⌊N/j⌋)) − r S(r).
```

The last term removes the double-counted square. Complete character
periods sum to zero, so S needs only |D| entries even for very large N.

A local release build at D = −163 and N = 65,536 took a median of
17.94 ms to expand individually checked Euler factors, 0.90 ms for the
sieve and 3.9 µs to compute only the total. These are nine interleaved
measurements on one machine. To verify equal results and rerun them, use

```sh
cargo test --release --no-default-features --features lfunctions --test quadratic_zeta -- --ignored --nocapture
```
