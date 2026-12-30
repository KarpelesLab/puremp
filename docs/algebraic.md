# Working with real algebraic roots

Given a rational polynomial, you can count its roots, select an exact
value, round it, or request a certificate with a bound on the error.
Coefficients start with the constant term. Unless a multiplicity is
requested, a repeated root counts once.

| Goal | API | Cargo features |
|---|---|---|
| Count roots and determine polynomial signs | `SturmSequence` | `poly,rational` |
| Round a root or a whole list, including directed rounding | `SturmSequence::real_root`, `RealRootTable` | `poly,float` |
| Compare roots or calculate with them exactly | `Algebraic` | `algebraic` |
| Get closed intervals, midpoint errors and multiplicities | `roots::isolate_real_roots` | `roots` |

## Select and compare exact values

The polynomial X(X² − 2) has three distinct real roots. The root at zero
is excluded from (0, 2], which isolates √2. The sign of 5X − 7 there
certifies that √2 is greater than 7/5.

```rust
use puremp::{Algebraic, Int, Poly, Rational as Q, SturmSequence};

let p = Poly::new([0, -2, 0, 1].map(Q::from).to_vec());
let q = Poly::new([-7, 5].map(Q::from).to_vec());
let s = SturmSequence::new(&p);
assert_eq!(s.count_real_roots_at_most(&Q::ZERO), 2);
assert_eq!(s.count_real_roots_greater_than(&Q::ZERO), 1);
assert_eq!(s.tarski_query(&q, &Q::ZERO, &Q::from(2)), 1);

let x = s.algebraic_root(2).unwrap();
assert_eq!(x.sign_of(&q), 1);
assert_eq!(x.mul(&x).as_rational(), Some(&Q::from(2)));
let y = Algebraic::checked_new(p, Q::ZERO, Q::from(2))?;
assert_eq!(x, y);
assert!(x > Algebraic::from(Q::new(Int::from(7), Int::from(5))));
# Ok::<(), puremp::Error>(())
```

Indices start at zero and follow increasing exact values. For a single
query use `Algebraic::real_root_of(&p, index)`. For repeated queries
reuse a `SturmSequence`. The two interval conventions are important.

* `count_real_roots_in`, `isolate_real_root` and `tarski_query` use
  **(lo, hi]**. A Sturm–Tarski query sums the signs at all distinct
  real roots there. A shared root contributes zero.
* `has_all_roots_in` checks that **every complex root** is real and
  belongs to the closed interval **[lo, hi]**. It rejects the zero
  polynomial, whose root count is zero by convention.

A rational algebraic number is stored as a singleton [r, r].
`Algebraic::checked_new` accepts this representation if r is a root of
a nonconstant polynomial. Otherwise it checks that the interval isolates
one distinct root. The defining polynomial is squarefree and monic.
It may have factors unrelated to the selected root.

For an integer polynomial with leading coefficient L, every rational
root x has Lx integral. An upper bound y with |L|(y − x) < 1 leaves a
single candidate, floor(|L|y)/|L|. Exact substitution and membership
in the isolating interval decide the result even for large denominators.

## Round once or reuse intervals

```rust
use puremp::{Int, Poly, RealRootTable, RoundingMode::*};

let p = Poly::new([-2, 0, 1].map(Int::from).to_vec());
let roots = RealRootTable::from_real_rooted_integer(&p, 16)?;
let lower = roots.real_root(1, 128, TowardNegative).unwrap();
let upper = roots.real_root(1, 128, TowardPositive).unwrap();
assert_eq!(lower.next_up(), upper);
assert_eq!(roots.real_roots(512, Nearest).len(), 2);
# Ok::<(), puremp::Error>(())
```

For a general polynomial use `SturmSequence::real_root_table()`. This
retains only the squarefree polynomial and its dyadic intervals. The
specialized constructors `from_real_rooted` and `from_real_rooted_integer`
require all roots to be real and simple. They use derivative signs to
choose partitions, then verify one root per disjoint interval. The
number of intervals must equal the degree. The split budget is shared
across the tree. Exceeding it returns an error without a partial list.

Rounding first locates the root's binary exponent. Newton steps predict
nearby rounding boundaries. An exact polynomial sign can certify a
prediction, detect a tie or require further bisection. A scaled Horner
evaluation uses bounded truncation error and falls back to the full
integer calculation whenever the bound cannot decide a sign.

For a bound on **absolute** error, use
`roots::isolate_real_roots(&p, bits, max_bisections)` with rational
coefficients. Each returned `CertifiedRoot` records the exact midpoint,
the error bound, both closed endpoints and the original multiplicity.
The error is at most `2^(-bits)`. A successful jump to a finer dyadic grid
charges the number of ordinary splits it replaces. If an intermediate
midpoint is the exact root, the charge stops there.

Use `isolate_real_roots_in(&p, &lo, &hi, bits, max_bisections)`
to search a closed rational interval. Roots at either endpoint are
included with zero error. The budget applies only inside the interval.
For example, on [1, 2] the positive root of X² − 2 needs 79 splits
for an error of at most 2⁻⁸⁰. The negative root costs no splits.
`isolate_float_roots_in` takes the same bounds and treats each finite
binary coefficient as exact.

## Arithmetic and degree growth

`Poly::root_power_sums` gives the sums of powers of all complex roots,
including multiplicity. Entry zero is the degree. For example, the roots
of X² + 1 give 2, 0, −2, 0, 2 at exponents 0 through 4.

`composed_sum` and `composed_product` produce monic polynomials with
all pairwise sums or products as roots. The power sums for products
multiply term by term. Those for sums use binomial convolution. Scaling
the roots first allows Newton's identities to run over integers.
For degrees m and n the output has degree mn before repeated factors
are removed. Large degrees and coefficient sizes can still be costly.

For a polynomial in a **single** algebraic number, use
`eval_polynomial` or `pow`. Both keep the defining degree at most that
of the input, even for a large exponent. Coefficients can still grow.

```rust
use puremp::{Algebraic, Poly, Rational as Q};

let p = Poly::new([-1, -1, 0, 1].map(Q::from).to_vec());
let x = Algebraic::real_root_of(&p, 0).unwrap();
// x³ = x + 1, so x⁶ = x² + 2x + 1.
let q = Poly::new([1, 2, 1].map(Q::from).to_vec());
assert_eq!(x.pow(6), x.eval_polynomial(&q));
assert!(x.pow(100).defining_polynomial().degree().unwrap() <= 3);
```

For all conjugates, `p.root_images(&q)` gives the monic polynomial with
roots q(x) for each root x of p. Multiplicities add when images coincide.
The kth power sum of the images is the sum of the values of qᵏ modulo
p at those roots. This uses only the first degree(p) power sums of p,
starting at exponent zero. To select one exact real image, the library
compares q(x) with the upper endpoints of the new isolating intervals
using polynomial signs. This works even when q changes the order of the
roots or sends nonreal roots to real values.

`Algebraic::checked_rootn(n)` selects the real nth root, taking the
nonnegative branch for even n. An odd root of a negative value stays
negative. For n > 2 the substituted degree is limited to 512 unless
the value is a perfect rational nth power. The square-root operation
selects the right branch by counting how many distinct roots lie above
the input. This remains exact for arbitrarily close roots.

See the [binding examples and size limits](sturm_bindings.md) for C,
Python and WebAssembly, and the [calculator guide](cli.md) for
`real_root_sign`, `tarski_query` and indexed real roots.

## Reproduce the checks

The [MPFR comparison harness](comparison.md#replaying-high-precision-mpfr-checks)
checks rounded polynomial roots, including dense examples through
4096 bits. To time exact sums and products of the positive roots of
Xᵈ − X − 3 and Xᵈ − X − 5 at degrees 2 through 8, run

```sh
cargo test --release --no-default-features --features algebraic \
  --test algebraic algebraic_timings -- --ignored --nocapture
```
