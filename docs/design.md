# Design & provenance

Arithmetic starts with machine-word carry operations (`adc`, `sbb` and
`mac`). `Nat` implements unsigned arithmetic. `Int` adds a sign and stores
magnitudes of up to 64 bits inline, avoiding a heap allocation. These
integers support `Rational`, the optional `Float` layer and the other
[arithmetic types](features.md).

## Sources

puremp is a clean-room implementation. It draws algorithms from the
open literature and uses no GMP or MPFR source code.

- Knuth, *TAOCP* Vol. 2 §4.3 (schoolbook arithmetic and Algorithm D for division).
- Brent & Zimmermann, *Modern Computer Arithmetic* (sub-quadratic multiply/
  divide, GCD, base conversion).
- Menezes, van Oorschot & Vanstone, *Handbook of Applied Cryptography*.
- Karatsuba and Toom–Cook multiplication, Burnikel–Ziegler and
  Möller–Granlund division.
- Lenstra–Lenstra–Lovász (LLL) lattice reduction, Cantor–Zassenhaus
  and van Hoeij polynomial factorization.
- Newton identities for algebraic numbers, Sturm sequences for real-root
  isolation and Sturm–Tarski queries for polynomial signs.

## Verification and scope

[Tests](differential.md) compare results with published values and
independent reference implementations. GMP and MPFR are development
tools. The library has no runtime dependency on them.

The general API uses variable-time arithmetic and provides no
side-channel resistance guarantee. For constant-time cryptography, see
the sibling `purecrypto` crate. puremp has its own [C ABI](bindings.md)
and requires its own header in place of the GMP or MPFR headers.

[Documentation index](README.md)
