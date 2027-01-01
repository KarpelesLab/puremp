## Finite inertia in a rational basis

Use `MatrixWeilDeligne` when Frobenius permutes inertia types, inertia
is nonabelian or the local denominator is rational. The input is a
finite quotient of inertia with its filtration and matrices on a
chosen rational basis. For large sums of scalar characters, the
[block model](weil_deligne.md) remains more economical.

### Frobenius exchanges two tame characters

Over the residue field of order 2, geometric Frobenius acts by
inversion on a cyclic tame quotient of order 3. Multiplication by
a cube root of unity and complex conjugation act on the rational
basis (1, ζ₃) by the following two matrices.

```rust
use puremp::{Matrix, Rational as Q, lfunctions::{InertiaGroup, MatrixWeilDeligne}};
let g = InertiaGroup::tame(2, 3)?;
assert_eq!(g.generators(), [1]);
let r = Matrix::new(2, 2, [0, -1, 1, -1].map(Q::from).to_vec());
let f = Matrix::new(2, 2, [1, -1, 0, -1].map(Q::from).to_vec());
let v = MatrixWeilDeligne::from_generators(g, f, Matrix::zeros(2, 2), &[r])?;
assert_eq!(v.frobenius_denominator(), [Q::ONE, Q::ZERO, Q::MINUS_ONE]);
assert_eq!(v.local_degree(), 0);
assert_eq!(v.conductor_exponent(), Q::from(2));
# Ok::<(), puremp::Error>(())
```

### Wild nonabelian example

Number the elements of S₃ as rⁱsʲ with label i + 3j, where r has
order 3 and s has order 2 and conjugates r to its inverse. At 3 take
G₁ = ⟨r⟩ and G₂ trivial. Give geometric Frobenius the identity action
on this group and choose the scalar 2 on the two-dimensional
representation.

```rust
use puremp::{Matrix, Rational as Q, lfunctions::{InertiaGroup, MatrixWeilDeligne}};
let table = Matrix::from_fn(6, 6, |x, y| {
    let k = if x < 3 { y % 3 } else { 3 - y % 3 };
    (x + k) % 3 + 3 * ((x / 3 + y / 3) % 2)
});
let g = InertiaGroup::new(3, table, (0..6).collect(), vec![(1, vec![0, 1, 2])])?;
assert_eq!(g.generators(), [1, 3]);
let mat = |a: [i64; 4]| Matrix::new(2, 2, a.map(Q::from).to_vec());
let r = mat([0, -1, 1, -1]);
let s = mat([1, -1, 0, -1]);
let v = MatrixWeilDeligne::from_generators(
    g, mat([2, 0, 0, 2]), Matrix::zeros(2, 2), &[r, s])?;
assert_eq!(v.fixed_dimension(1), 0);
assert_eq!(v.fixed_dimension(2), 2);
assert_eq!(v.swan_conductor(), Q::ONE);
assert_eq!(v.conductor_exponent(), Q::from(3));
let square = v.tensor(&v)?;
assert_eq!(v.local_degree(), 0);
assert_eq!(square.euler_denominator(), [Q::ONE, Q::from(-4)]);
assert_eq!(square.conductor_exponent(), Q::from(4));
# Ok::<(), puremp::Error>(())
```

The tensor square recovers a factor that is invisible in either
local denominator. `tensor` uses the diagonal inertia action and
N₁ ⊗ I + I ⊗ N₂. Both `tensor` and `direct_sum` require the same
prime, residue degree and labelled group, allowing a trivial
quotient on either side. If the actions use different groups, use
`pullback` with a common group and explicit homomorphisms. This
recomputes conductors from the specified common filtration.

`dual` uses inverse transposes and −Nᵀ. `unramified_twist` scales
F by a nonzero rational number. With `base_change(k)`, Frobenius
becomes Fᵏ and acts on inertia through the k-th power of its
previous permutation. The original group labels and φ are retained.

`symmetric_power(k)` and `exterior_power(k)` use nondecreasing and
strictly increasing tuples of basis indices, respectively, in
lexicographic order. Matrix entries come from multiplying monomials
or taking minors. Monodromy acts by the product rule in both bases.
`determinant()` gives the top exterior power, retaining the inertia
character even when the local degree is zero.

### Input and checks

Label the identity 0. Supply a multiplication table, a permutation φ
and pairs `(last_index, members)` for nontrivial wild groups, starting
with G₁. A pair gives a constant run through its last index inclusive.
The library checks associativity, identity, inverses and the
automorphism. The wild groups must be nested, normal and φ-stable.
G₁ is a p-group. Commutators satisfy `[Gᵢ,Gⱼ] ⊆ Gᵢ₊ⱼ` and taking p-th
powers descends at least one level for i ≥ 1. The tame quotient is
cyclic of order prime to p with φ(g)ᵖ = g in the quotient.

Supply one matrix per generator, in `generators()` order. Traversing
the multiplication table checks that different words for each element
give the same matrix. The other checks are invertibility of F and

```text
F ρ(g) = ρ(φ(g)) F,      N ρ(g) = ρ(g) N,      p F N = N F.
```

The last relation implies nilpotence. A nonzero eigenvalue of N would
give infinitely many distinct eigenvalues by repeated scaling.

### Recovering the denominator

`local_basis()` solves N v = 0 and (ρ(g) − I)v = 0 for all generators
simultaneously. If B is the matrix of basis columns and A is
`local_frobenius()`, then F B = B A. The free rows of B are an identity
matrix, so selecting those rows computes the coordinates exactly.
`euler_denominator()` returns det(I − T A) in ascending powers of T.
`euler_factor()` converts to an integral `EulerFactor` when possible.

For each subgroup H, the average trace of ρ(h) gives dim Vᴴ. With
d = dim V and r = dim (ker N)ᴵ the conductor formulas are

```text
Swan = Σ_{i≥1} |Gᵢ| (d − dim V^Gᵢ) / |G₀|
a    = d − r + Swan.
```

Both results are rational so abstract inputs never require rounding
to an integer. These checks concern the supplied linear and group
data. They do not prove that a local field extension realizes them,
or derive a filtration from an equation for an extension.
