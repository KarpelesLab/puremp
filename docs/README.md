# puremp documentation

Start with the [quick starts](../README.md#quick-start-rust) or the
[numerical cookbook](cookbook.md). To look up a Rust method, use the
[API reference](https://docs.rs/puremp/). Run `cargo doc --no-deps --open`
for the API in your checkout.

## Install and use puremp

| Interface | Guides |
| --- | --- |
| Rust | [Installation and first calculation](../README.md#quick-start-rust) · [Cargo features and minimal builds](features.md) · [Examples](../examples/) |
| Calculator | [Expressions, scripts and interactive commands](cli.md) |
| C | [Build, link and free handles](bindings.md#quick-start-c) · [Header](../include/puremp.h) · [Examples](../tests/ffi_smoke.c) |
| Python | [Wheels and source builds](../python/README.md) · [NumPy arrays](../python/NUMPY.md) · [Numerical callbacks](../python/NUMERICS.md) |
| JavaScript | [Node and browser builds](../wasm/README.md) · [Optional L-functions](../wasm/LFUNCTIONS.md) |

## Numbers and precision

- [Choose a conversion](arithmetic.md#choosing-a-conversion) and control
  [decimal scale, rounding and input limits](arithmetic.md#precision-scale-and-input-limits).
- [Bound errors with intervals and balls](arithmetic.md#rounded-and-rigorous-arithmetic)
  or [update existing numerical code](arithmetic.md#updating-existing-numerical-code).
- Look up [elementary functions and interval bounds](functions.md),
  [real special functions](special.md) and [constants](more_constants.md).
- [Compute π digits and closest fractions](pi.md), [verify Machin identities](machin.md),
  [compare π algorithms](pi_algorithms.md) or [certify 3,141 places eight ways](almost_pi.md).
- Save values with [Serde](serialization.md) or the [portable binary format](wire.md).

## Algebra and numerical computing

Use the [method tables](methods.md) to find an operation by task and the
[solver guide](numerics.md) to choose a method and its required features.

| Task | Guides |
| --- | --- |
| Work with polynomials and roots | [Exact arithmetic and algebra](features.md#exact-arithmetic-and-algebra) · [Algebraic roots](algebraic.md) · [Root isolation](methods.md#roots-and-isolation) · [Sturm queries in other languages](sturm_bindings.md) |
| Calculate derivatives and series | [Automatic differentiation](methods.md#derivatives-and-series) · [Taylor expansions and Padé approximants](series.md) |
| Transform and interpolate data | [Fourier, sine and cosine transforms](fft.md) · [Chebyshev interpolation](fft.md#chebyshev-interpolation) · [Splines](numerics.md#cubic-splines) |
| Solve linear systems and fit models | [Dense](methods.md#dense-linear-algebra) and [sparse](methods.md#sparse-linear-algebra) matrices · [Pivoted QR](qr.md) · [Singular value decomposition](svd.md) |
| Work with exact matrices | [Rank, kernels and least squares](exact_linear_algebra.md) · [Jordan chains](exact_linear_algebra.md#rational-jordan-chains) · [Drazin inverses](exact_linear_algebra.md#spectral-projectors-and-singular-dynamics) |
| Integrate or optimize | [Quadrature and differential equations](methods.md#integration-and-differential-equations) · [Optimization and nonlinear systems](methods.md#optimization-and-nonlinear-systems) |
| Analyze data | [Probability, fitting and inference](stats.md) · [Statistics by task](methods.md#probability-and-statistics) |
| Check neural network calculations | [Machine learning](machine_learning.md) · [Check a backward pass in Python](../python/MACHINE_LEARNING.md#checking-a-backward-pass-with-finite-differences) · [JavaScript](../wasm/README.md#machine-learning) |

## Number theory and L-functions

[Start with Euler factors and Dirichlet L-functions](lfunctions.md)
for examples and a table of common calculations.

- **Exact coefficients** · [Bernoulli and Euler numbers](bernoulli.md) ·
  [Euler factors](euler_factors.md) · [Rational Euler factors](euler_ratios.md) ·
  [Dirichlet series](dirichlet_series.md) · [Logarithmic derivatives](log_derivative.md)
- **Local representations** · [Weil–Deligne parameters, inertia and monodromy](weil_deligne.md) ·
  [Finite inertia and ramification breaks](finite_inertia.md)
- **Zeros and prime powers** · [Hardy Z for characters](dirichlet_l.md#hardy-z-on-the-critical-line) ·
  [Zero counts, Landau sums and explicit formulas](explicit_formula.md) ·
  [Recover individual coefficients](coefficient_recovery.md)
- **Evaluation** · [Dirichlet characters](dirichlet_l.md) ·
  [Periodic Dirichlet series](periodic_dirichlet.md) ·
  [Rounding near zero](finite_rounding.md) · [Complex L-values](complex_l.md)
- **Zeta functions** · [Complex zeta, derivatives and zeros](complex_zeta.md) ·
  [Quadratic Dedekind zeta functions](quadratic_zeta.md)
- **Modular forms** · [Expansions and Hecke operators](modular_forms.md) ·
  [Eisenstein series](eisenstein_series.md) · [Normalized eigenforms](hecke_eigenforms.md) ·
  [Real embeddings](hecke_embeddings.md)
- **Cusp forms** · [Critical values](cusp_l.md) · [Exact period relations](periods.md)
- **C, Python and WebAssembly** · [Eisenstein series](eisenstein_bindings.md) ·
  [Hecke traces and eigenforms](hecke_bindings.md)

## Performance and project information

- [Reuse arithmetic buffers](performance.md) · [Parallel operations](parallel.md) ·
  [Calibrate algorithm thresholds](calibration.md)
- [Track benchmark changes](benchmarks.md) · [Compare libraries](comparison.md) ·
  [Check against independent implementations](differential.md) · [Fuzz tests](../fuzz/README.md)
- [Design and provenance](design.md) · [Roadmap](roadmap.md) ·
  [Changelog](../CHANGELOG.md) · [MIT license](../LICENSE)
