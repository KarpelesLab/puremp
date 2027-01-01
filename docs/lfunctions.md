# Euler factors and Dirichlet L-functions

With the default `lfunctions` feature, you can work with [Euler factors
and exact Dirichlet coefficients](euler_factors.md), construct
[Dirichlet characters](dirichlet_l.md) and evaluate [complex
L-functions, gamma factors and completions](complex_l.md).
For example, the quadratic character of discriminant −4 gives the
Dirichlet beta function. Its value at 2 is Catalan's constant.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

fn main() -> puremp::Result<()> {
    let beta = DirichletCharacter::quadratic(-4)?;
    let s = Float::from_f64(2.0, 53, Nearest);
    assert_eq!(beta.checked_l(&s, 128, Nearest)?, Float::checked_catalan(128, Nearest)?);
    Ok(())
}
```

Run `cargo run --example lfunctions` to count Gaussian ideals in two ways,
check a Dedekind zeta enclosure, recover Ramanujan coefficients from
a local Hecke factor and certify a critical-line zero between Gram points.
The [example](../examples/lfunctions.rs) works with just `std,lfunctions,interval`.

## Choosing a calculation

| Task | Start with |
|---|---|
| Compute exact special values and power sums | [Bernoulli and Euler numbers and polynomials](bernoulli.md) with `rational`. Add `poly` for reusable polynomials. |
| Change local parameters or recover a denominator from traces | [`EulerFactor`](euler_factors.md) for tensor products, symmetric and exterior powers, [Schur functors](euler_factors.md#schur-functors) and unramified base change |
| Compute local factors at bad primes | [Weil–Deligne parameters](weil_deligne.md) for ramification, twists, conductors and powers |
| Expand around a pole | [Laurent coefficients](dirichlet_l.md#laurent-coefficients) or [periodic series](periodic_dirichlet.md#laurent-expansions) |
| Compare prime and spectral sums | [Certified zero tables, finite Landau sums and smoothed explicit formulas](explicit_formula.md) with `interval` |
| Compute one distant local coefficient or trace | [`EulerFactor::coefficient` and `power_sum`](euler_factors.md#one-coefficient-at-a-large-index) accept a 64-bit exponent and avoid constructing the whole table |
| Work with rational local factors | [`EulerRatio`](euler_ratios.md) for quotients, signed traces, tensors and exact reconstruction from a prefix |
| Test local purity | [Real Weil polynomials](euler_factors.md#exact-local-purity-and-real-weil-polynomials) and [duals and adjoints](euler_factors.md#removing-summands-duals-and-adjoints) |
| Compute with arithmetic functions | [`DirichletSeries` and `EulerProductPlan`](dirichlet_series.md) for convolution, inversion, [exact roots and rational powers](dirichlet_series.md#exact-convolution-roots-and-rational-powers) |
| Evaluate logarithmic derivatives | [ζ′/ζ](complex_zeta.md#logarithmic-derivative), [L′/L](dirichlet_l.md#logarithmic-derivatives-of-l-functions) and [exact coefficients of the negative logarithmic derivative](log_derivative.md) |
| Compute large divisor, Möbius and totient sums | [Grouped sums and reusable sieves](dirichlet_series.md) with `MertensPlan` for repeated endpoints |
| Count squarefree and higher-power-free integers | [`PowerFreePlan`](dirichlet_series.md#squarefree-and-higher-power-free-counts) supports the full `u64` endpoint range |
| Evaluate a periodic Dirichlet series | [`PeriodicDirichletSeries`](periodic_dirichlet.md) accepts rational or Gaussian rational coefficients |
| Sum a character or compute its root number | [`DirichletCharacter`](dirichlet_l.md) for exact periods, arbitrary integer endpoints, Gauss and Jacobi sums |
| Sum weighted characters or families | [Character power sums](dirichlet_l.md#power-sums), [orthogonality](dirichlet_l.md#character-families-and-orthogonality) and [second moments](dirichlet_l.md#exact-second-moments-of-twists) |
| Count ideals and compute residues | [`QuadraticZeta`](quadratic_zeta.md#counting-ideals) for individual factored norms and [`QuadraticIdealPlan`](quadratic_zeta.md#reusing-character-sums-for-ideal-counts) for counts through 2⁵⁶. With `numberfield`, `Order::dedekind_zeta_coefficients` counts ideals by norm in general number fields. |
| Compute Fourier coefficients | [`QExpansion` and `ModularFormBasis`](modular_forms.md) for Eisenstein series, Δ, j, eta quotients, theta series and Rankin–Cohen brackets |
| Construct Eisenstein series from two characters | [`EisensteinSeries`](eisenstein_series.md) for primitive real pairs in weights 1 through 512 |
| Compute Hecke traces, matrices and local factors | [Cusp spaces](modular_forms.md) with `ModularFormBasis`, including traces of products and powers |
| Choose a normalized Hecke eigenform | [Exact coefficients](hecke_eigenforms.md) and [certified real embeddings](hecke_embeddings.md) for level-one cusp forms through weight 512 |
| Evaluate critical values | [`LevelOneCuspForm`](cusp_l.md) for ordinary and completed values and [exact period relations](periods.md) for level-one cusp forms |

## Critical values of a cusp form

For example, this computes an exact quotient of completed values of
Ramanujan's discriminant Δ and checks its functional equation at
128-bit precision.

```rust
use puremp::{Rational, RoundingMode::Nearest, lfunctions::LevelOneCuspForm};

fn main() -> puremp::Result<()> {
    let delta = LevelOneCuspForm::discriminant();
    let periods = delta.critical_periods()?;
    assert_eq!(periods.quotient(3, 1)?, "691/1620".parse::<Rational>()?);
    let values = delta.checked_completed_critical_values(128, Nearest)?;
    assert_eq!(values[0], values[10]); // Λ(Δ,1) = Λ(Δ,11)
    Ok(())
}
```

## Enclosing infinite sums

For a [finite table](dirichlet_series.md#evaluating-a-finite-dirichlet-polynomial),
`checked_partial_sum` and `checked_partial_sum_derivative` use only
the supplied coefficients. To [enclose the infinite series and its
derivative](dirichlet_series.md#enclosing-an-infinite-series),
enable `interval` and supply a valid bound on every omitted coefficient.
For example, every coefficient of ζ equals one.

```rust
use puremp::{Float, Rational, RoundingMode::Nearest, lfunctions::DirichletSeries};

fn main() -> puremp::Result<()> {
    let z = DirichletSeries::zeta(100)?;
    let s = Float::from_f64(12., 53, Nearest);
    let range = z.enclose_sum(&s, &Rational::ONE, 0, 110)?;
    assert_eq!(range.unique_rounding(53, Nearest)?, Some(s.checked_riemann_zeta(53, Nearest)?));
    let slope = z.enclose_sum_derivative(&s, &Rational::ONE, 0, 110)?;
    assert_eq!(slope.unique_rounding(53, Nearest)?, Some(s.checked_zeta_derivative(53, Nearest)?));
    Ok(())
}
```

## Bindings and verification

See also the [C header](../include/puremp.h),
[Python examples](../python/README.md#dirichlet-characters-and-l-functions),
[optional WebAssembly build](../wasm/LFUNCTIONS.md) and [calculator](cli.md).
The [reference checks](differential.md#analytic-functions-and-character-sums)
and [timing comparisons](comparison.md) include commands for local runs.

[Documentation index](README.md)
