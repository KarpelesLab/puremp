## Finite inertia in a rational basis

Use `MatrixWeilDeligne` when Frobenius permutes inertia types, inertia
is nonabelian or the local denominator is rational. The input is a
finite quotient of inertia with its filtration and matrices on a
chosen rational basis. For large sums of scalar characters, the
[block model](weil_deligne.md) remains more economical.

### Cyclotomic fields and permutation actions

`InertiaGroup::cyclotomic(p, k)` builds the group for adjoining the
pᵏ-th roots of unity to ℚₚ. Label the units in increasing order,
starting with label zero for 1. A lift of Frobenius fixes these roots.
For a unit u other than 1, its last lower ramification index is
p^vₚ(u−1) − 1. Indeed, the difference between the uniformizer ζ − 1
and its image is a unit times ζ^(u−1) − 1. Level zero is trivial.

The regular representation has one basis vector per group element.
For a Frobenius-stable subgroup H, `permutation` acts on the left
cosets of H in order of least label. The `augmentation` subspace has
basis eᵢ − e₀ for i > 0. These actions have zero monodromy.
For example, the conductor of the regular representation on the
eighth roots is the discriminant exponent 8.

```rust
use puremp::{Rational as Q, lfunctions::{InertiaGroup, MatrixWeilDeligne}};
let g = InertiaGroup::cyclotomic(2, 3)?;
assert_eq!(g.wild_groups(), [(1, vec![0, 1, 2, 3]), (3, vec![0, 2])]);
assert_eq!(g.regular()?.conductor_exponent(), Q::from(8));
// Quotient by {1, 5}, the subgroup fixing the fourth roots.
let chi = g.augmentation(&[0, 2])?;
assert_eq!(chi.dimension(), 1);
assert_eq!(chi.conductor_exponent(), Q::from(2));
let sp = MatrixWeilDeligne::special(2, 4)?;
assert_eq!(sp.monodromy_rank(), 3);
assert_eq!(sp.tensor(&chi)?.conductor_exponent(), Q::from(8));
# Ok::<(), puremp::Error>(())
```

`MatrixWeilDeligne::special(p, d)` gives a single length-d chain
with Frobenius diagonal 1, p, …, p^(d−1). Its local denominator
is 1 − T. Tensoring with a parameter with zero monodromy attaches a
length-d chain to each basis vector.

### Dirichlet characters and local square classes

For a primitive character χ of order m,
`chi.matrix_weil_deligne(p)` acts on the power basis of ℚ(ζₘ).
Write χ = χₚ χ′, separating the p-primary component. A unit u acts
by multiplication by χₚ(u). Frobenius multiplies by χ′(p).
The dimension is φ(m), and the denominator is the product over
the full Galois orbit, with multiplicities. Its conductor exponent
is φ(m) times the p-adic valuation of the conductor of χ. For an
induced character, call `primitive()` first to select the primitive
L-function. The scalar `weil_deligne` API retains a single character
and requires an integral Frobenius value.

```rust
use puremp::{Rational as Q, lfunctions::{DirichletCharacter, MatrixWeilDeligne}};
let c = DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
// The two conjugate Frobenius eigenvalues at 2 are i and −i.
let v = c.matrix_weil_deligne(2)?;
assert_eq!(v.euler_denominator(), [Q::ONE, Q::ZERO, Q::ONE]);
assert_eq!(c.matrix_weil_deligne(5)?.conductor_exponent(), Q::from(2));
let a = MatrixWeilDeligne::quadratic(2, -1)?;
let b = MatrixWeilDeligne::quadratic(2, 2)?;
assert_eq!(a.tensor(&b)?.conductor_exponent(), Q::from(3));
# Ok::<(), puremp::Error>(())
```

At an odd ramified prime the quotient is cyclic of order ord(χₚ).
Label 1 corresponds to the smallest positive unit whose image has
full order. If the tame part has order t, the lower breaks are t,
t + tp, … . At 2 use the cyclotomic group for the local conductor
with a minimum modulus of 8 for ramified characters. Thus all three
ramified quadratic inertia types share labels. At unramified primes
the group is trivial.

`MatrixWeilDeligne::quadratic(p, d)` works directly with the local
square class of any nonzero signed 64-bit radicand d. It needs only
the valuation parity and unit part at p. At 2 the square classes of
−1, 2 and 5 give the characters of conductor 4, conductor 8 and the
unramified sign, respectively. `QuadraticZeta::matrix_weil_deligne`
adds the trivial line to the discriminant character.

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

A parameter can have dimension up to 256. Symmetric powers allow
exponents up to 256, provided that the result fits. The two operators
and one action per group element together may contain up to 2²⁰
entries. A matrix with m entries has a combined numerator and
denominator budget of max(2¹⁶, 128m) bits. Each integer in the fraction has at
most 2¹⁶ bits. For a group of order g and
dimension n, check n²(g+2) ≤ 2²⁰ before constructing large powers.

For two variables, the columns of a symmetric power are the
coefficients of Lᵏ⁻ʲRʲ, where L and R are the original linear forms.
Dividing the previous column times R by L constructs the next one.
For the penultimate exterior power, the complementary minors are
entries of det(A) A⁻ᵀ up to basis signs and reversal. Both formulas
also apply to nonintegral rational matrices.

### Input and checks

Label the identity 0. Supply a multiplication table, a permutation φ
and pairs `(last_index, members)` for nontrivial wild groups, starting
with G₁. A pair gives a constant run through its last index inclusive.
The group may have up to 1024 elements. The library checks identity,
inverses, associativity and the automorphism. Every label is reached
from the identity by right multiplication by generators. To check
(xy)z = x(yz), it suffices to use each generator for z. Induction
on word length extends the identity to all z. Each new generator
at least doubles the generated subgroup, so the test requires at
most O(n² log n) table lookups for n labels.

The wild groups must be nested, normal and φ-stable.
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

### Upper numbering and break spaces

`upper_index(t)` integrates the step function |G⌈t⌉| / |G₀| from
0 to t. `lower_index(u)` is its inverse. Both accept nonnegative
rational numbers and include the trivial tail. At a jump,
`upper_order(u)` gives the group order just before the drop.
For the S₃ representation above, the sole wild break is 1/2.

`break_profile()` gives the upper breaks and multiplicities using
traces alone. The label −1 records Vᴵ, which may still have
nonzero monodromy. Label 0 records the remaining tame part.
Positive breaks weighted by their multiplicities give Swan.

`break_decomposition()` also supplies the rational basis B of
each summand, its coordinate map C and the restricted parameter.
For each normal subgroup H the average of its matrices projects
onto Vᴴ and commutes with F, N and inertia. Subtracting consecutive
averages gives pairwise annihilating idempotents P summing to I.
A rank factorization P = B C gives C B = I. The restricted action
of a matrix A is C A B. The projectors are canonical, even though
the basis chosen in each summand can depend on the input basis.

```rust
use puremp::{Matrix, Rational as Q, lfunctions::{InertiaGroup, MatrixWeilDeligne}};
let g = InertiaGroup::cyclic(2, 4, 1, &[(2, 4), (6, 2)])?;
assert_eq!(g.upper_index(&Q::from(6))?, Q::from(4));
assert_eq!(g.lower_index(&Q::from(3))?, Q::from(4));
let shift = Matrix::from_fn(4, 4, |i, j| {
    if i == (j + 1) % 4 { Q::ONE } else { Q::ZERO }
});
let v = MatrixWeilDeligne::from_generators(
    g, Matrix::<Q>::identity(4), Matrix::zeros(4, 4), &[shift])?;
assert_eq!(v.break_profile(), [(Q::MINUS_ONE, 1), (Q::from(2), 1), (Q::from(4), 2)]);
assert_eq!(v.swan_conductor(), Q::from(10));
let pieces = v.break_decomposition()?;
assert_eq!(pieces[2].parameter.swan_conductor(), Q::from(8));
assert_eq!(pieces[2].coordinates.mul(&pieces[2].basis), Matrix::<Q>::identity(2));
# Ok::<(), puremp::Error>(())
```

### Monodromy by Jordan length

For k ≥ 1 let Dₖ = ker N ∩ im Nᵏ⁻¹. The quotient Dₖ / Dₖ₊₁ has
one dimension per Jordan chain of length exactly k. The relations
with F and inertia make these subspaces stable. The method
`monodromy_primitives()` returns pairs (k, Wₖ) for the nonzero
quotients, retaining the action of both F and inertia and putting
N = 0 on Wₖ. These are the kernel ends of chains. A complement
stable under Frobenius need not exist.

For example, tensor two length-two chains. The resulting lengths
are one and three. The short chain has Frobenius eigenvalue p.

```rust
use puremp::{Matrix, Rational as Q, lfunctions::MatrixWeilDeligne};
let f = Matrix::new(2, 2, [1, 0, 0, 3].map(Q::from).to_vec());
let n = Matrix::new(2, 2, [0, 1, 0, 0].map(Q::from).to_vec());
let v = MatrixWeilDeligne::unramified(3, f, n)?;
let blocks = v.tensor(&v)?.monodromy_primitives()?;
assert_eq!((blocks[0].0, blocks[1].0), (1, 3));
assert_eq!(blocks[0].1.euler_denominator(), [Q::ONE, Q::from(-3)]);
assert_eq!(blocks[1].1.euler_denominator(), [Q::ONE, Q::MINUS_ONE]);
# Ok::<(), puremp::Error>(())
```

Multiply the local denominators of the Wₖ to recover the local
denominator of V. To recover the full Frobenius denominator, include
the full factor of Wₖ at qʲ T for every 0 ≤ j < k, where q = pᶠ.
Swan conductors add with weight k. For a joint description by
ramification and monodromy, run `break_profile()` on each Wₖ.
