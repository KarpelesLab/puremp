## Local factors at ramified primes

A local Euler denominator retains Frobenius only on the inertia-fixed
part of the kernel of monodromy. At a bad prime, tensoring two such
denominators can discard an entire factor.

For example, split multiplicative reduction at 5 has Euler denominator
1 − X. The full two-dimensional representation has Frobenius eigenvalues
1 and 5. Its tensor square has two monodromy strings, one of length three
starting at 1 and one of length one starting at 5. The denominator is
(1 − X)(1 − 5X).

### Conventions

Use `WeilDeligne::block(p, kernel, m, inertia)` for m ≥ 1. Each parameter
α of the supplied kernel factor starts a string with eigenvalues
α, qα, …, q^(m−1)α. The operator N maps each term to the preceding term
and kills the first, so F N F⁻¹ = q⁻¹ N. Initially q = p. After
`base_change(f)`, Frobenius becomes F^f, q becomes q^f and the strings
retain their lengths and inertia.

The supported inertia actions split into characters of the units of
the p-adic integers, also after restriction to an unramified extension.
Give each character as a `DirichletCharacter` of conductor p^c, including
1. This includes tame characters (c = 1) and wild characters (c > 1).
The kernel polynomial on each such summand must have integer coefficients.
For inertia types permuted by Frobenius or nonabelian inertia, use
[finite inertia matrices](finite_inertia.md) on a rational basis.

| Method | Space or quantity |
| --- | --- |
| `frobenius_factor()` | All of V |
| `kernel_factor()` | ker N |
| `euler_factor()` | (ker N)^I |
| `local_degree()` | Dimension of (ker N)^I |
| `monodromy_rank()` | Dimension of V minus dimension of ker N |
| `swan_conductor()` | Sum of dim(block) max(c−1,0) |
| `conductor_exponent()` | Dimension of V minus local degree plus Swan conductor |

### Cancellation in a tensor product

A tensor product combines inertia characters before taking invariants.
Strings of lengths m and n contribute one string for each
0 ≤ j < min(m,n), of length m+n−1−2j with starting parameter q^j αβ.
Here two ramified factors at 2 each have conductor 8. Their product has
conductor 4, and squaring either character restores a degree-one factor.

```rust
use puremp::{Int, lfunctions::{DirichletCharacter as Chi, EulerFactor, WeilDeligne}};

let f = EulerFactor::from_parameters(&[Int::ONE])?;
let a = WeilDeligne::block(2, f.clone(), 1, Chi::quadratic(8)?)?;
let b = WeilDeligne::block(2, f.clone(), 1, Chi::quadratic(-8)?)?;
assert_eq!(a.local_degree(), 0);
assert_eq!(a.conductor_exponent(), 3);
assert_eq!(a.tensor(&b)?.conductor_exponent(), 2);
assert_eq!(a.tensor(&a)?.euler_factor()?, f);
# Ok::<(), puremp::Error>(())
```

### Character twists and quadratic fields

For a primitive Dirichlet character, `chi.weil_deligne(p)` splits off
the character on the p-adic units. The value at p of the complementary
character supplies the Frobenius parameter. It must be ±1. To extract
just the character on the local units, use `chi.local_component(p)`.
For a quadratic number field, `field.weil_deligne(p)` takes the direct
sum of the trivial parameter and the discriminant character.

```rust
use puremp::lfunctions::QuadraticZeta;
let field = QuadraticZeta::new(12)?;
let v = field.weil_deligne(2)?;
assert_eq!(v.conductor_exponent(), 2);
assert_eq!(v.euler_factor()?, field.euler_factor(2)?);
let twist = v.twist(field.character())?;
assert_eq!(twist.euler_factor()?, v.euler_factor()?);
# Ok::<(), puremp::Error>(())
```

For only the factor or the conductor of a tensor product use
`a.tensor_euler_factor(&b)` or `a.tensor_conductor_exponent(&b)`.
The former skips pairs whose inertia characters do not cancel and
forms the surviving q-scaled factors by repeated doubling. The latter
needs no polynomial products. Both work even when the dimension of the
full tensor would exceed 4096, subject to the local degree and work limits.

### Determinants and duals

The determinant of a length-m string is α^m q^(m(m−1)/2) with inertia
character χ^m. Its scaled dual reverses the string, so its new kernel
starts at s/(q^(m−1) α) and has inverse inertia. Use a nonzero integer
scale s. An ordinary dual uses s = 1.

`a.scaled_tensor_dual(&b, &s)` only needs integral kernels in the
result. In particular, `scaled_adjoint` can succeed when the dual
alone has fractional parameters. The adjoint removes one scalar line
from the endomorphisms before taking local invariants.

```rust
use puremp::{Int, lfunctions::{EulerFactor, WeilDeligne}};

let v = WeilDeligne::multiplicative(5, false)?;
let p = Int::from(5);
assert_eq!(v.scaled_dual(&p)?, v);
let line = EulerFactor::from_parameters(&[p.clone()])?;
assert_eq!(v.determinant()?.euler_factor()?, line);
let ad = v.scaled_adjoint(&p)?;
assert_eq!(ad.dimension(), 3);
assert_eq!(ad.conductor_exponent(), 2);
assert_eq!(ad.kernel_dimension(), 1);
# Ok::<(), puremp::Error>(())
```

### Symmetric and exterior powers

`symmetric_power(k)` and `exterior_power(k)` act on the full parameter.
For instance, a quadratic inertia character suppresses the Euler factor
of a ramified string but disappears in both squares. For a length-two
string with kernel eigenvalue 1 the symmetric square is a length-three
string, and the exterior square is the determinant line.

```rust
use puremp::{Int, lfunctions::{DirichletCharacter, EulerFactor, WeilDeligne}};
let chi = DirichletCharacter::quadratic(8)?;
let v = WeilDeligne::block(2, EulerFactor::from_parameters(&[Int::ONE])?, 2, chi)?;
assert_eq!(v.local_degree(), 0);
let sym = v.symmetric_power(2)?;
assert_eq!(sym.dimension(), 3);
assert_eq!(sym.conductor_exponent(), 2);
assert_eq!(sym.local_degree(), 1);
let alt = v.exterior_power(2)?;
assert_eq!(alt, v.determinant()?);
assert_eq!(alt.euler_factor()?, EulerFactor::from_parameters(&[Int::from(2)])?);
# Ok::<(), puremp::Error>(())
```

For a block of length m, give each level j weight j and temporarily
remove qʲ from its eigenvalues. A choice of cⱼ entries at level j
contributes a tensor product of powers of the kernel at weight
r = Σ j cⱼ. Its inertia character is χᵏ. Up to the middle weight,
each string present at r − 1 persists at r. Exact division of the
successive weight polynomials isolates the new strings. They have
length k(m − 1) + 1 − 2r and kernel scaled by qʳ.

On a direct sum the degree k splits among summands, including all cross
terms. Exterior powers above the middle degree use the complementary
power and the determinant. Both zeroth powers are the trivial line.
An exterior power above the dimension has dimension zero. The dimension
and coefficient limits apply to intermediate calculations as well.
