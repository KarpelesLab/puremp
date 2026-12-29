# Column-pivoted QR

For an *m* by *n* matrix, let *k* = min(*m*, *n*). The columns of
`q() * r()` approximate the original columns in the order given by
`permutation()`. The thin Q has *k* orthonormal columns, and R is an
upper trapezoid with *k* rows. Call `qr` to keep the original column
order when pivoting is unnecessary.

```rust
use puremp::{Float, Int, Matrix, RoundingMode::Nearest, linalg::pivoted_qr};

let f = |n: i64| Float::from_int(&Int::from(n), 112, Nearest);
let a = Matrix::new(3, 2, [1, 0, 0, 3, 0, 4].map(f).to_vec());
let factor = pivoted_qr(&a, 112)?;
assert_eq!(factor.permutation(), &[1, 0]);
assert_eq!(factor.rank(), 2);
let coordinates = factor.apply_q_transpose(&[f(0), f(3), f(4)])?;
assert_eq!(coordinates[0].abs(), f(5));
# Ok::<(), puremp::Error>(())
```

The factors store Householder vectors and R together in column order.
`apply_q` and `apply_q_transpose` use the full *m* by *m* orthogonal
transformation without constructing it. The last *m* − *k* coordinates
of the transpose application are orthogonal to the thin Q.

## Interpreting rank

Pivoting selects a column with largest remaining norm at each step.
When subtracting the eliminated component would lose too much precision,
the factorization measures the trailing norm again. The rank estimate
counts consecutive diagonal magnitudes in R above the cutoff, starting
at the first entry. The default cutoff is the first diagonal magnitude
times 2 raised to the negative output precision. Use
`rank_with_rcond` to specify the relative cutoff directly.

Rank near a threshold depends on precision and scaling. The diagonal
entries of R are not singular values. Use `svd` to inspect those values.
