
### Exact shifts and removal of the pole

With the `complex` and `float` features, both `Float` and
`Complex<Float>` support exact positive rational shifts. Each
Euler–Maclaurin term encloses the offset before taking logarithms.
For example, the denominator 3 in 1/3 is retained at every refinement.

```rust
use puremp::{Complex, Float, Rational, RoundingMode::Nearest};

let a: Rational = "1/3".parse()?;
let s = Complex::new(Float::from_f64(2., 64, Nearest), Float::zero(64));
let value = s.checked_hurwitz_zeta_rational(&a, 120, Nearest)?;
assert_eq!(value.re, s.re.checked_hurwitz_zeta_rational(&a, 120, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The regularized functions return ζ(s,a) − 1/(s−1). Near s = 1
the integral term is evaluated using (exp(u) − 1)/u, with
u = (1−s) ln(t) at the Euler–Maclaurin endpoint t. At s = 1
its limit contributes −ln(t). This gives the finite part
−ψ(a), including Euler's constant at a = 1.

### Limits

The complex summation supports |Re(s)| ≤ 256, |Im(s)| ≤ 1024
and 8192 working bits including guards. Each rational component
can have up to 131,072 bits. At s = −n, the product of (n+1)
and the larger component bit length is limited to 262,144.
A floating offset is limited to 8192 bits and a stored exponent
of magnitude at most 65,536. The scalar Hurwitz zeta path for a
floating offset retains its own limits. Extreme exponents and
unresolved rounding decisions can return `Error::ResourceLimit`.
