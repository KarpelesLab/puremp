## Inputs and examples

Supply m denominators nᵢ ≥ 2 and exactly m + 1 integer coefficients.
The first coefficient multiplies π/4. Each remaining coefficient
multiplies the arctangent of the reciprocal of the corresponding
denominator. A zero first coefficient checks an identity among the
arctangents alone. The all-zero vector satisfies the equation.

```rust
use puremp::{Int, pi::verify_machin};

// Machin's formula π/4 = 4 atan(1/5) − atan(1/239).
let ns = [5, 239];
assert!(verify_machin(&ns, &[1, -4, 1].map(Int::from))?);
// Adding 8 to the first coefficient adds a full turn.
assert!(!verify_machin(&ns, &[9, -4, 1].map(Int::from))?);
# Ok::<(), puremp::Error>(())
```

With the `identify` feature, `puremp::identify::machin_like` searches
for a candidate using PSLQ and calls this verifier before returning it.
The verifier is also available as `puremp::identify::verify_machin`.
With just the `float` feature, `puremp::pi::verify_machin` needs no
search or floating-point evaluation.

## Exact winding

For n > 0, the Gaussian integer n + i has argument atan(1/n). Include
n₀ = 1 to represent π/4. A negative coefficient uses the conjugate
n − i = −i(1 + ni). Raising each direction to a power and multiplying
gives the direction of the angle sum. A positive real direction alone
allows any whole number of turns.

To distinguish them, store the angle as

```text
t π/2 + arg(x + iy),     x > 0, y ≥ 0, t integral.
```

The residual angles both lie in [0, π/2), so their sum lies in [0, π).
If the product has nonpositive real part, rotate it clockwise by π/2
and add one to t. This includes products on the positive imaginary
axis. All rotations, signs and products use integers. The equation
holds exactly when t and y are both zero.

## Work limits

An incorrect coefficient count or a denominator below 2 gives
`Error::Domain`. The verifier accepts at most 4096 denominators and
requires Σ |aᵢ| bit_length(nᵢ) ≤ 2²⁰ including n₀ = 1. Exceeding
either limit gives `Error::ResourceLimit` before exponentiation.
The modulus of n + i is less than 2 raised to the bit length of n,
so this estimate bounds the bit length of each product coordinate.
Binary exponentiation and a balanced product tree keep the number
of large multiplications small.
