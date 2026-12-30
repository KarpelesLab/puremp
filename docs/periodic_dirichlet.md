
### Specifying a period

Each vector starts at index 1. The final entry applies to multiples
of the period. For example, `[1, 0, −1, 0]` gives the Dirichlet beta
function, and `[1, −1]` gives the alternating zeta function.

```rust
use puremp::{Complex, Int, Rational, lfunctions::PeriodicDirichletSeries};

let beta = PeriodicDirichletSeries::new(vec![Int::ONE, Int::ZERO, -Int::ONE, Int::ZERO])?;
assert_eq!(beta.coefficient(7), Some(&Complex::from_real(Rational::MINUS_ONE)));
assert!(beta.residue().is_zero());
assert_eq!(beta.value_at_nonpositive(0)?, Complex::from_real("1/2".parse()?));
# Ok::<(), puremp::Error>(())
```

Use `from_rationals` or `from_complex` for exact rational or complex
rational coefficients. The series converges absolutely for Re(s) > 1.
Grouping the terms by residue class gives the meromorphic continuation

```text
F(s) = q^(−s) ∑_{r=1}^q a(r) ζ(s,r/q).
```

Its only possible pole is at s=1, with residue equal to the average
of the coefficients. At s=−n use ζ(−n,x) = −B_{n+1}(x)/(n+1).
One scaled polynomial with integer coefficients evaluates all
nonzero classes. A balanced sum combines the rational terms.
