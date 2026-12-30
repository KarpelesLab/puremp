
## Critical values of level-one cusp forms

For a holomorphic cusp form f of positive even weight k on SL₂(ℤ),
write f = ∑ a(n) qⁿ with q = exp(2πiτ). The classical normalization is

```text
L(f,s) = ∑ a(n) n^(−s)
Λ(f,s) = (2π)^(−s) Γ(s) L(f,s)
Λ(f,s) = ε Λ(f,k−s),    ε = (−1)^(k/2).
```

The Dirichlet series defines L in its half-plane of convergence.
These methods use the Mellin continuation at all critical integers
1 ≤ s < k. For Ramanujan's Δ the coefficients are τ(n), the weight is
12 and the sign is +1.

```rust
use puremp::{RoundingMode::Nearest, lfunctions::LevelOneCuspForm};

let delta = LevelOneCuspForm::discriminant();
let central = delta.checked_l(6, 128, Nearest)?;
assert_eq!(central.to_f64(), 0.7921228386460306);
let lambda = delta.checked_completed_critical_values(128, Nearest)?;
assert_eq!(lambda.len(), 11);
assert_eq!(lambda[0], lambda[10]); // Λ(Δ,1) = Λ(Δ,11)
# Ok::<(), puremp::Error>(())
```

Both batch methods return the value at s in slot s−1.
They share the Fourier coefficients, exponentials and upper
incomplete gamma recurrences. The requested rounding mode applies
to each final value independently.

### Recovering a form from exact coefficients

Use `ModularFormBasis::cusp_form` to recover a rational linear
combination of E₄ᵃ E₆ᵇ Δʲ with j ≥ 1 and 4a + 6b + 12j = k.
The basis decomposition checks the entire
supplied prefix, including the constant term and any principal part.
It needs enough terms to determine every coordinate. The returned
object represents this exact linear combination. It generates any
additional coefficients from the basis. Agreement on a finite prefix
alone cannot prove that an unknown series is modular.

```rust
use puremp::{RoundingMode::Nearest, lfunctions::{ModularFormBasis, QExpansion}};

let basis = ModularFormBasis::new(18, 12)?;
let delta = QExpansion::discriminant(12)?;
let e6_delta = QExpansion::eisenstein(6, 12)?.mul(&delta)?;
let f = basis.cusp_form(&e6_delta)?;
assert_eq!(f.root_number(), -1);
assert!(f.checked_l(9, 100, Nearest)?.is_zero());
let a = f.checked_completed_l(8, 100, Nearest)?;
let b = f.checked_completed_l(10, 100, Nearest)?;
assert_eq!(a, b.neg());
# Ok::<(), puremp::Error>(())
```

The construction allows arbitrary rational cusp forms in this space.
No Hecke eigenform or Euler product assumption is needed. For a
rational T₂ eigenform, `critical_periods()` can also recover exact
ratios of same-parity completed values and the two normalized
parts of the period polynomial. For arbitrary rational cusp forms,
`HeckePeriodRelations::new(k)` expresses each completed critical value
through the first odd or first even periods of T₂ translates. The
construction and its rank checks are described in [`crate::lfunctions::ManinRelations`].

### Mellin integral and error bound

Modularity gives f(i/y) = ε yᵏ f(iy). Splitting the Mellin integral
at one and substituting y ↦ 1/y in the lower half gives

```text
Λ(f,s) = Mₛ + ε M_{k−s}
Mⱼ = ∫₁^∞ f(iy) y^(j−1) dy = ∑ a(n) Iⱼ(2πn)
Iⱼ(x) = ∫₁^∞ exp(−xy) y^(j−1) dy = Γ(j,x) / xʲ.
```

Integration by parts gives I₁(x) = exp(−x)/x and
I_{j+1}(x) = (exp(−x) + j Iⱼ(x))/x. The implementation propagates
directed lower and upper bounds through this recurrence.

For a Fourier series g = ∑ b(n) qⁿ define its absolute coefficient
sum at ρ = 1/4 by ‖g‖ = ∑ |b(n)| ρⁿ. This norm is submultiplicative.
The bound σ_{r−1}(n) ≤ nʳ and the estimate

```text
∑_{n≥1} nʳ ρⁿ ≤ r! ∑_{n≥1} binom(n+r−1,r) ρⁿ = r! ρ / (1−ρ)^(r+1)
```

give ‖E₄‖ < 2¹³ and ‖E₆‖ < 2²⁰ using their Fourier coefficients
240 σ₃(n) and −504 σ₅(n). The product formula for Δ gives
‖Δ‖ ≤ ρ ∏(1+ρⁿ)²⁴ ≤ ρ exp(24ρ/(1−ρ)) = exp(8)/4 < 2¹¹.
Thus for coordinates cⱼ we can use the explicit majorant

```text
‖f‖ ≤ C = ∑ |cⱼ| 2^(13a + 20b + 11j).
```

The implementation bounds C above by a power of two using the
numerator and denominator bit lengths and the number of nonzero
coordinates. For n ≥ N with 6N ≥ k and 1 ≤ j < k, the inequality
log y ≤ y−1 gives

```text
Iⱼ(2πn) ≤ exp(−2πn) / (2πn−j+1) ≤ exp(−2πn).
```

Since exp(−2π)/ρ < 2⁻⁶, the combined absolute error from both
omitted tails is at most 2 C 2^(−6N). The code widens the completed
interval by this bound before applying the ordinary L-value scale.
A result is returned only when both endpoints round to the same
value with the same sign. The zero form and the forced central
zero for ε = −1 are handled exactly.

### Computing high-precision batches from central periods

For the smaller weights, exact Hecke relations can shorten the
incomplete gamma recurrence. If d is the dimension of the cusp space,
select the 2d consecutive critical indices ending at k/2 for positive
sign or k/2−1 for negative sign. This excludes the forced central zero
and supplies d indices of each parity. For example, in weight 24 the
indices are 9 through 12. The recurrence needs only orders through
15 to evaluate both halves of these integrals, compared with 23 for
the full batch.

For either parity let C be the corresponding rows of the
`HeckePeriodRelations` matrix. The vector of completed values has
the form v = Cx, with x the periods of the T₂ translates. Let M
consist of the selected rows of C. When M is invertible, the selected
values u satisfy u = Mx and hence v = C M⁻¹ u. The code computes
C M⁻¹ exactly over the rationals. It first applies the Fourier tail
bound to every component of u. Each rational multiplier is then
rounded in both directions and the interval products and sums
propagate those bounds to v. Ordinary L-values also use the usual
directed scale factors.

The implementation tries this method for batches starting at 256
bits through weight 22, 512 bits through weight 34 and 1024 bits
through weight 42. A single value needs twice the corresponding
precision and min(s,k−s) ≤ k/6. For other requests, a singular
matrix or any inconclusive rounding, it uses direct integration.
A large cancellation in a rational linear combination can make the
direct fallback important.

To compare both methods, including exact table construction, run

```sh
cargo test --release --no-default-features --features std,lfunctions --lib -- measure_central_periods --ignored --nocapture
```

The test checks equality before reporting medians from nine
alternating trials.

### Limits and verification

Invalid indices and zero precision give `Error::Domain`.
The requested precision is limited to 4096 bits. The working precision
w is at most 8192 bits. For a nontrivial numerical evaluation, nonzero
coordinates have at most 65,536 total numerator and denominator bits.
The product of w, the first omitted index and the largest integral
order is limited to 2³⁰. The exact basis and Fourier expansion limits
also apply. Exceeding a limit or failing to certify rounding under
severe cancellation gives `Error::ResourceLimit`.

Reference tests use direct high-precision quadrature of the Mellin
integral over y = exp(t), including both sides of y = 1. To compare
scalar and batched evaluations and exercise maximum weights and
precisions, run

```sh
cargo test --release --no-default-features --features lfunctions --test lfunctions_benchmark -- cusp_ --ignored --nocapture --test-threads 1
```
