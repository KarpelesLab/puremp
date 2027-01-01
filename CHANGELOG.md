# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) from `1.0.0`
onward (pre-`1.0`, minor versions may contain breaking changes).

## [Unreleased]
## [0.3.17](https://github.com/KarpelesLab/puremp/compare/v0.3.16...v0.3.17) - 2027-01-01

### Added

- [Signed and weighted log-sum-exp](docs/functions.md), including
  cancellation of repeated terms, and `logsubexp` for two log inputs.
- [Symmetric softmax comparisons](docs/machine_learning.md#symmetric-comparisons)
  with gradients for both inputs. These include Jensen–Shannon divergence,
  squared Hellinger distance, the Bhattacharyya distance and coefficient,
  triangular discrimination and total variation.
- [Incremental attention](docs/machine_learning.md#incremental-decoding)
  with independent prefixes and slices, cached forward and reverse
  derivatives, and parallel window calculations.
- [Minimal polynomials and recurrences](docs/exact_linear_algebra.md#matrix-polynomials-and-recurrences),
  exact polynomial and rational matrix functions, and their forward
  and reverse derivatives over the rationals.
- [Exact Sylvester, Stein and Lyapunov equations](docs/exact_linear_algebra.md#sylvester-stein-and-lyapunov-equations).
  The new matrix and machine learning operations have C, Python and
  WebAssembly bindings.
- [Finite inertia constructors](docs/finite_inertia.md) for cyclotomic
  groups, permutation and augmentation actions, monodromy strings,
  local quadratic square classes and Galois orbits of Dirichlet characters.
- [Exact von Mangoldt coefficients](docs/coefficient_recovery.md#getting-an-exact-result)
  for positive 64-bit indices. Recovery from a finite zero table can
  report an inconclusive decision or return an exact result with its source.
- [Merge verified zero tables](docs/explicit_formula.md#combining-verified-ranges)
  without reevaluating Hardy functions. Rust, C, Python and WebAssembly
  retain existing completeness certificates when combining disjoint tables.
- The optional [WebAssembly L-function package](wasm/README.md)
  supports signed Hardy functions, critical-line zeros, strip counts,
  verified zero tables, Landau sums and coefficient recovery.

### Changed

- [Complex L-functions](docs/complex_l.md), critical-line searches
  and strip counts now support absolute heights through 65,536.
- Finite inertia groups support order 1,024. Rational Weil–Deligne
  parameters support dimension 256 and 2²⁰ total matrix entries.

### Fixed

- Directed rounding for `log1p` and `expm1` near quadratic rounding
  boundaries and for softmax, log-softmax and KL derivatives when
  leading contributions cancel in a long tail.

### Performance

- Reuse prime logarithms and amplitudes on the critical line. Tighter
  zero-tail bounds can certify more coefficients from the same table.
- Verify finite group multiplication on generators. Use structured
  products for local parameters and exact matrix invariants.
- Exact characteristic polynomials use triangular and weighted-cycle
  formulas or bounded modular reconstruction with optional parallelism.
  Matrix products can clear large shared rational denominators.
- Reuse exponentials across interleaved equal logits. Restrict sliding
  attention gradients to visible keys and combine parallel contributions
  in a deterministic order.

## [0.3.16](https://github.com/KarpelesLab/puremp/compare/v0.3.15...v0.3.16) - 2027-01-01

### Added

- [Dirichlet L-function residues and finite parts](docs/dirichlet_l.md#finite-parts-at-one),
  regularized values and derivatives, and Euler–Kronecker constants
  for principal characters.
- [Laurent expansions at one](docs/dirichlet_l.md#laurent-coefficients)
  for real and complex Dirichlet characters, periodic series and
  quadratic Dedekind zeta functions.
- [Weil–Deligne parameters](docs/weil_deligne.md) for scalar inertia
  characters and integral kernel factors, including ramified tensor
  products, conductors, twists, duals, symmetric and exterior powers.
- [Finite inertia in a rational basis](docs/finite_inertia.md) for
  Weil–Deligne parameters, including nonabelian actions, upper and
  lower ramification breaks and monodromy by Jordan length.
- [Hardy Z for primitive Dirichlet characters](docs/dirichlet_l.md#hardy-z-on-the-critical-line),
  derivatives, signed zero isolation and full-strip counts through
  height 4,096.
- [Verified zero tables](docs/explicit_formula.md) for zeta and Dirichlet
  L-functions, finite Landau sums and smoothed explicit formulas with
  bounds for both the prime and zero tails. These operations and the
  local and analytic calculations above also have C and Python interfaces.
- [Individual von Mangoldt coefficients](docs/coefficient_recovery.md)
  from finite zero tables, with rigorous truncation bounds and exact
  decisions for zero coefficients and prime-power character values.
- [Exact linear algebra](docs/exact_linear_algebra.md) with rank
  factorizations, pseudoinverses, weighted and ridge regression, rational
  Jordan chains, spectral projectors and Drazin inverses.
- [`expm1mx`](docs/functions.md#preserving-small-differences) evaluates
  `exp(x) - 1 - x` near zero, including interval bounds.
- [Machine learning calculations](docs/machine_learning.md) with directed
  rounding, including categorical and binary losses, soft labels, SiLU,
  GELU, normalization, cosine similarity and masked attention with
  forward and reverse derivatives.
- [Sparsemax and 1.5-entmax](docs/machine_learning.md#sparse-class-probabilities)
  with their losses and derivatives, plus gradients for log-softmax,
  entropy and KL divergence.
- [Attention plans](docs/machine_learning.md#reusing-keys-and-values)
  reuse fixed keys and values for new queries and sliding causal windows.
  Probability matrices for a sliding window use at most its width in columns.
- [Low-precision formats and microscaling](docs/machine_learning.md#low-precision-interchange-formats)
  from binary64 down to FP4, with mixed-format dot products and
  quantized linear layers. Machine learning and format operations are
  available in [Python](python/MACHINE_LEARNING.md), [C](include/puremp.h)
  and [WebAssembly](wasm/README.md#machine-learning).
- Separate element and scale tensors for padded microscaled rows,
  with optional [NumPy and ONNX adapters](python/MACHINE_LEARNING.md#exchange-with-numpy-and-onnx).
- [Paired benchmark suites](docs/benchmarks.md#exact-matrices)
  for exact matrices, machine learning and L-functions.

### Performance

- Periodic series for principal characters evaluate regularized values
  and derivatives with one zeta sum and the distinct primes dividing the
  period. The finite part at one needs only Euler’s constant and logarithms.
- Zero searches share function and derivative evaluations and adapt
  working precision to the distance from a zero. Consecutive explicit
  formula comparisons reuse prime logarithms and zero transforms.
- Parallel searches split zero brackets across workers. Loading a
  verified table shares Taylor expansions across nearby endpoints.
- Rational matrices use fraction-free elimination and compact integer
  products when the cleared denominators fit. Exact duplicate checks can
  certify ranks of designs with repeated observations or features.
- Softmax reuses exponentials for adjacent equal logits. Sparsemax and
  entmax discard provably inactive classes before sorting.
- Log-sum-exp and scalar softmax losses stream their exponential sums.
  Attention derivatives accumulate products directly, and microscaled
  matrix products operate on packed values with one rounding per output.
  Uniform attention rows use an exact mean. Dot products reuse aligned
  significands. FP4, FP6 and FP8 packing processes several elements at a time.
  Microscaled products use 64-bit block sums when either format permits it.

## [0.3.15](https://github.com/KarpelesLab/puremp/compare/v0.3.14...v0.3.15) - 2026-12-30

### Added

- [Single-rounding interpolation](docs/functions.md#linear-interpolation)
  for finite floats via `checked_lerp` and `checked_midpoint`, also
  available as `lerp` and `midpoint` in real expressions.
- [Batch quantiles](docs/stats.md#quantiles) with six rank rules,
  directed rounding, and shared selection for bootstrap interval bounds.
- [Empirical distributions](docs/stats.md#repeated-queries-and-robust-summaries)
  with inverse tails, trimmed means, five-number summaries and
  single-rounding interquartile range and median absolute deviation.
- [Square roots of ratios](docs/functions.md#square-roots-of-ratios)
  round directly from two finite floats or an exact rational number.
- [Rank statistics](docs/stats.md#ranks-and-association) with five tie
  rules, Spearman correlation, Kendall's tau-a and tau-b, Goodman–Kruskal
  gamma and exact pair counts in O(n log n) time.
- [C](docs/bindings.md), [Python](python/README.md#quantiles-ranks-and-empirical-distributions)
  and [WebAssembly](wasm/STATS.md#quantiles-and-ranks) interfaces for
  interpolation, square roots of ratios, batch quantiles, empirical
  distributions and rank statistics.
- [Certified polynomial roots in a closed interval](docs/algebraic.md)
  via `isolate_real_roots_in` and `isolate_float_roots_in`, including
  exact endpoint roots and multiplicities.
- [Complex arithmetic](docs/functions.md#complex-arithmetic-and-vector-norms)
  with single-rounding multiplication, fused multiply-add, vector sums,
  dot products, Hermitian inner products and Euclidean norms.
- [Conjugate transpose and complex matrix products](docs/numerics.md#complex-matrix-products),
  including direct row and column products for Gram matrices and parallel
  variants with identical rounding.
- [Complex singular values](docs/numerics.md#complex-factorizations)
  without computing singular vectors via `complex_singular_values`.
- [Complex least squares](docs/numerics.md#complex-least-squares),
  ridge fits, numerical rank, condition numbers and pseudoinverses.
  Reuse a `ComplexSvd` for multiple right-hand sides, including
  parallel solves with identical rounding.
- [Complex cross-correlation and autocorrelation](docs/fft.md#complex-signals)
  with serial and parallel execution.
- [Periodic signal processing](docs/fft.md#periodic-signals) with
  Fourier resampling, Hilbert transforms, analytic signals and
  reusable plans and workspaces.
- Fourier transforms in [C](tests/ffi_fourier.c), [Python](python/FFT.md)
  and [WebAssembly](wasm/README.md#fourier-transforms) with reusable
  plans, owned complex vectors, real and complex signal products,
  sine and cosine transforms, resampling and analytic signals.
- [Streaming real convolution and correlation](docs/fft.md#streaming-a-signal)
  with bounded history and reproducible results across chunk boundaries.
- [C](docs/bindings.md), [Python](python/README.md#complex-numbers)
  and [WebAssembly](wasm/README.md#complexvalue-and-complexvector) bindings
  for paired sums and differences, rounded complex arithmetic, dot
  products, inner products and norms.
- [Paired sums and differences](docs/performance.md) via
  `Float::checked_add_sub` and `FloatScratch::add_sub_into`.
- [Mean square and root mean square](docs/stats.md#batch-statistics)
  with one rounding, directed rounding modes and parallel reduction.
  Also available in C, Python, NumPy and WebAssembly.

### Performance

- Complex SVD skips Jacobi sweeps for columns with disjoint support.
  Exponent bounds avoid square roots when a pair is far from the
  convergence threshold. Wide matrices round and conjugate in one pass.
- Complex Gram matrices reuse one inner product per pair of rows or
  columns, with independent rounding for the two entries.
- FFT butterflies share operand alignment between the sum and
  difference for nearby exponents.
- Binary floating-point products at equal precisions from 65 through
  512 bits now use fixed-size buffers. Rounding a carry into the
  exponent reuses the significand storage.
- Short complex convolutions and correlations round each component
  directly from the exact sum of products, avoiding FFT setup.
- Complex QR, SVD, Schur, matrix functions and triangular solves
  accumulate products before rounding. SVD reuses squared lengths of
  unchanged columns. Matrix functions skip zeros in sparse columns.
- Exact dot products and norms skip low zero words and use stack
  buffers when the remaining factors each fit in two words or have
  the same length up to eight words (512 bits).
- Batch moments account for significant bits when selecting the
  exact algorithm.
- [Fourier plans](docs/fft.md) use direct prime stages through 31
  for complex, packed real, sine and cosine transforms. A 143-point
  transform needs 143 complex scratch entries, down from 512.
  Composite lengths can combine small radices with a shared Bluestein
  kernel. A 296-point transform uses 296 entries, down from 1,024.

### Fixed

- Real and complex SVD recognize repeated cancellation across Jacobi
  rotations. Some exactly dependent columns previously kept shrinking
  until the sweep budget ran out.
- Means retain contributions across large gaps in sample exponents.
  Resampling to one point directly computes this correctly rounded
  mean without setting up a Fourier transform.
- Dense ODE component events spend their root isolation budget only
  within the current step. Distant roots of a nearly quadratic cubic
  could exhaust the budget before an in-step crossing was found.
- Sample and uniform quantiles preserve tiny terms that decide rounding
  at a tie. Uniform inverse survival uses the same exact interpolation.
  Finite interval midpoints avoid overflow in the intermediate sum.
- Batch standard deviations and Pearson correlations round directly
  from the exact sums of products when the sample fits the
  [exact moment calculation](docs/stats.md#batch-statistics).

## [0.3.14](https://github.com/KarpelesLab/puremp/compare/v0.3.13...v0.3.14) - 2026-12-30

### Added

- [Almost π](docs/pi.md) includes certified decimal and hexadecimal
  digits, hexadecimal blocks at arbitrary supported offsets via BBP,
  and closest fractions of named constants with signed rational error
  bounds. Use these from Rust, C, Python, WebAssembly or the
  [calculator](docs/cli.md). The [eight-method example](docs/almost_pi.md)
  certifies 3,141 places independently with each method.
- [Seven correctly rounded constants](docs/more_constants.md) including
  τ, √π, 1/π, the golden ratio and the constants of Apéry,
  Glaisher–Kinkelin and Khinchin.
- [Exact verification of Machin identities](docs/machin.md) including
  whole turns. `identify::machin_like` now verifies its result before
  returning it.
- [Real algebraic numbers and polynomial roots](docs/algebraic.md) now
  support checked construction, indexed selection, exact polynomial
  signs, real nth roots, composed sums and products, root images and
  power sums. `Algebraic::pow` and `eval_polynomial` preserve a bound
  on the degree when evaluating expressions in a single root.
  Reuse a `SturmSequence` for counts or a `RealRootTable` for rounding.
  The [bindings](docs/sturm_bindings.md) include bounded Sturm–Tarski queries.
- [Rational Euler factors](docs/euler_ratios.md) with signed traces,
  exact reconstruction and local expansion over primes. Test
  [purity and real Weil polynomials](docs/euler_factors.md#exact-local-purity-and-real-weil-polynomials),
  remove summands and compute duals, adjoints and repeated direct sums.
- [Normalized Hecke eigenforms](docs/hecke_eigenforms.md) with exact
  coefficients and [certified real embeddings](docs/hecke_embeddings.md)
  in every nonempty level-one cusp space through weight 512. Compute
  trace forms, traces of products and powers, and isolated coefficients.
  Construct [Eisenstein series](docs/eisenstein_series.md) from pairs
  of primitive real characters.
- [Periodic Dirichlet series](docs/periodic_dirichlet.md) with real or
  Gaussian rational periods, regularized values and first derivatives.
  Evaluate derivatives of gamma factors, completed L-functions, zeta
  and xi functions, and logarithmic derivatives of ζ and Dirichlet L.
- [Convolution roots and rational powers](docs/dirichlet_series.md#exact-convolution-roots-and-rational-powers)
  with exact integrality checks. Count power-free integers through any
  `u64` endpoint, count quadratic ideals through 2⁵⁶ and evaluate
  [character power sums and family moments](docs/dirichlet_l.md).
- Dense matrix construction from a function, in-place and owned
  transposition, extraction of the row-major buffer and direct
  initialization of floating-point zeros.
- [Exact Dirichlet series](docs/dirichlet_series.md), reusable Euler product
  plans, twists, convolution, inversion, powers and
  [logarithmic derivative coefficients](docs/log_derivative.md).
  Evaluate finite sums at integer, real and complex arguments and
  [first derivatives](docs/dirichlet_series.md#evaluating-a-finite-dirichlet-polynomial)
  at real and complex arguments. With `interval`, supply a coefficient
  bound to enclose an infinite series or its derivative.
- [Summatory divisor functions](docs/dirichlet_series.md#summing-divisor-functions-at-large-endpoints)
  and a reusable [Mertens and totient sieve](docs/dirichlet_series.md#mertens-and-summatory-totient-functions)
  for computing totals beyond the coefficient table limit.
- [Local factor reconstruction](docs/euler_factors.md) from traces,
  unramified base change, power substitution and parameter scaling.
  Compute [Schur functors](docs/euler_factors.md#schur-functors) and
  [individual coefficients or traces](docs/euler_factors.md#one-coefficient-at-a-large-index)
  at 64-bit indices.
- [Dirichlet characters](docs/dirichlet_l.md) now support prefix sums
  through arbitrary integer endpoints, Gauss sums at any frequency,
  Jacobi sums, root numbers and L-function derivatives.
- [Quadratic Dedekind zeta functions](docs/quadratic_zeta.md) with
  ideal counts for individual factored norms and ranges, exact special
  values, derivatives, Laurent coefficients at one, Euler–Kronecker
  constants, completions and entire xi functions.
- [Modular forms](docs/modular_forms.md) with exact Laurent expansions,
  Eisenstein series, Δ, j, eta quotients, theta series, partitions,
  Hecke operators, Serre derivatives, Rankin–Cohen brackets and
  level-one decomposition. Compute [Hecke matrices, traces,
  characteristic polynomials and local factors](docs/modular_forms.md#hecke-action-on-cusp-forms)
  for a whole cusp space.
  Level-one cusp forms support [critical L-values](docs/cusp_l.md)
  and [exact relations between periods](docs/periods.md).
- [Analytic functions](docs/complex_zeta.md) including rational Hurwitz
  shifts, regularized zeta functions and derivatives, Stieltjes constants
  through order 256, complex digamma and polygamma, Riemann xi,
  Riemann–Siegel theta, Hardy Z and their first derivatives. Compute
  [Gram points](docs/complex_zeta.md#gram-points) and
  [isolate all simple zeros of Hardy Z](docs/complex_zeta.md#isolating-all-zeros)
  in a supplied interval on the critical line.
- [Exact Bernoulli and Euler numbers and polynomials](docs/bernoulli.md),
  power sums and rational zeta values at nonpositive integers.
  `Rational` accepts decimal scientific notation with exponent magnitude
  up to 65,536.
- Signed integer and exact rational exponents for `Float`, `Interval`,
  [Taylor series](docs/series.md#rational-powers-and-real-roots) and
  expressions, including real powers of negative arguments when the
  reduced denominator is odd.
- A shared `RealFunction` registry for real expressions and the
  [calculator](docs/cli.md), including function discovery, exact
  special values and modular coefficients.
- New [C](include/puremp.h), [Python](python/README.md) and
  [optional WebAssembly](wasm/LFUNCTIONS.md) interfaces, plus
  [seeded reference checks](docs/differential.md#analytic-functions-and-character-sums)
  for analytic functions and exact coefficients.

### Changed

- Use [Chudnovsky binary splitting](docs/pi_algorithms.md) above the
  embedded π table. Both Chudnovsky and Machin are available directly
  with serial and parallel evaluation. The `pi_bench` example compares
  them through one million decimal places.
- Stop `Rational::approximate` when the next continued fraction
  denominator exceeds the limit. Compare the two candidates using
  the Euclidean remainders.
- Use integer power sums in place of dense companion matrix operations
  for algebraic sums and products. Predict dyadic root enclosures with
  Newton steps and verify the boundaries by exact polynomial signs.
- Accelerate mixed-width rational arithmetic, tensor products, Hecke
  traces, divisor tables, Dirichlet series arithmetic, generalized
  Bernoulli sums and rational Hurwitz shifts at large imaginary parts.
- Reuse progression powers and Euler–Maclaurin corrections in zeta
  and L-functions. Store character periods in two bytes per residue,
  split primitive Gauss sums at prime powers and use a bounded sine
  recurrence for real quadratic L-values at one.
- Use [variable precision and argument reduction](docs/comparison.md#variable-precision-for-elementary-functions)
  in elementary functions. Shorten complex gamma shifts at high
  imaginary arguments and recover isolated large Bernoulli and Euler
  numbers via bounded Euler products.
- Balance large Euler products, accelerate packed polynomial and
  q-series products, and pass integer matrices and Euler factors
  directly across the C and Python interfaces.
- Accelerate degree-two symmetric powers and complementary exterior
  powers. Use blocks of Frobenius traces for large residue degrees
  and reduce sparse denominators of the form Q(Xʳ) before base change.
- Reduce small rational products with native integers and specialize
  common and power-of-two denominators. Speed up integer roots, real
  powers, power sums and exact Hecke period calculations.

### Fixed

- Correctly round isolated real roots even when their magnitudes differ
  by hundreds of binary orders. Distinguish algebraic values beyond
  4096 bisections, recognize rational roots with large denominators
  and take square roots without a fixed absolute isolation tolerance.
- `Algebraic::new` now panics on invalid isolating intervals. Use
  `Algebraic::checked_new` to handle invalid input as a domain error.
  `refine_below` now panics on a nonpositive width, which could
  previously cause an infinite loop.
- Initialize floating-point workspaces directly to prevent optimized
  repeated zero clones from reading inactive enum storage. The Linux
  [memory check](tools/check_ffi_memory.sh) runs all C fixtures under
  Valgrind in a release build.
- Resolve exact cancellation and directed rounding boundaries in
  complex character sums, gamma and zeta near zeros and poles.
  Retain small Euler factors in induced L-values close to zero.
- Preserve [tiny corrections to Dirichlet polynomials](docs/finite_rounding.md)
  and recognize exact cancellations among logarithms in derivatives.

## [0.3.13](https://github.com/KarpelesLab/puremp/compare/v0.3.12...v0.3.13) - 2026-12-30

### Added

- [Euler factors](docs/euler_factors.md) from integer polynomials,
  parameters or matrices, exact tensor, symmetric and exterior powers,
  multiplicative coefficient tables and Dedekind zeta coefficients.
- [Dirichlet characters](docs/dirichlet_l.md) with exact roots of unity,
  conductors, primitive and induced characters, exact values at nonpositive
  integers and correctly rounded real and complex L-values.
- [Completed Dirichlet L-functions and Riemann zeta](docs/complex_l.md)
  with real and complex archimedean gamma factors. The default
  `lfunctions` feature also works without `std`.

### Changed

- Certified `exp` and `ln` use [variable-precision series](docs/comparison.md#high-precision-exponentials-and-logarithms)
  and extended prime logarithms through 32,768 bits. The tables add
  22 KiB and logarithms near the upper cutoff can use more temporary memory.

### Fixed

- Publishing a GitHub release starts a single asset build. The manual
  workflow can retry just the universal macOS archive on an Intel runner.

## [0.3.12](https://github.com/KarpelesLab/puremp/compare/v0.3.11...v0.3.12) - 2026-12-29

### Added

- [Discrete sine transforms](docs/fft.md#sine-coefficients-on-an-interior-grid)
  on interior and midpoint grids, with normalized inverses, reusable
  plans and serial and parallel execution in one and two dimensions.
- [Poisson and heat solvers](docs/numerics.md#rectangular-grids) using
  a five-point stencil on a rectangular grid. `Dirichlet2Plan` supports
  prescribed Poisson boundary values, nonnegative shifts and heat flow.
- [Piecewise quadrature](docs/numerics.md#adaptive-quadrature-and-scalar-search)
  with breakpoints, infinite tails and one shared tolerance and budget.
- [Reusable real SVD solves](docs/svd.md), numerical rank and condition
  diagnostics, singular values without vectors and ridge regression.
  Rust, C, Python and WebAssembly can fit multiple columns with one SVD.
- Correctly rounded [Si, Ci, Cin](docs/special.md#sine-and-cosine-integrals),
  [Shi and Chi](docs/special.md#hyperbolic-and-exponential-integrals) and
  paired evaluations in Rust, C, Python, NumPy and WebAssembly. Expressions
  and the calculator also accept the five scalar functions, Ei, E₁ and
  both Fresnel integrals.
- [Column-pivoted QR](docs/qr.md) with reusable Householder factors,
  numerical rank estimates, full orthogonal transformations and
  full-column-rank least-squares fits for one or many right-hand sides.
- [Finite differences](docs/numerics.md#finite-differences) on arbitrary
  grids, including exact rational weights, and [barycentric interpolation](docs/numerics.md#barycentric-interpolation)
  with polynomial and Floater–Hormann fits, derivatives and batch queries.
- [Real convolution plans](docs/fft.md#repeated-filtering) that reuse
  a fixed kernel across signals, with serial and parallel convolution
  and correlation into caller-owned buffers.
- [Hyperbolic differences and ratios](docs/special.md#hyperbolic-differences-and-ratios)
  with correctly rounded `coshm1`, `sinhc`, `tanhc` and `asinhc`,
  interval bounds and calculator support. These methods and the paired
  `sinh_cosh` are available in Rust, C, Python, NumPy and WebAssembly.
- [Logistic functions](docs/special.md#logistic-functions) with correctly
  rounded `sigmoid`, `log_sigmoid`, `softplus` and `logit`, checked work
  limits and interval bounds. The scalar functions are available in
  expressions, the calculator, C, Python, NumPy and WebAssembly.
- [Logistic regression](docs/stats.md#multiple-predictors) predictions for
  log odds and both classes' probabilities and log probabilities.
- [Implicit Taylor solutions](docs/series.md#implicit-equations), both real
  Lambert W branches and second-order linear differential equations.
- [Two-dimensional real FFTs](docs/fft.md#real-matrices) with compact
  spectra, [cosine transforms](docs/fft.md#two-dimensional-cosine-transforms)
  and parallel execution with shared workspace types.
- [Chebyshev plans](docs/fft.md#reusing-a-grid), endpoint grids, adaptive
  interpolation, antiderivatives and subinterval integrals. Plans provide
  Fejér I and Clenshaw–Curtis weights and fast evaluation on a whole grid.
- [Gauss–Jacobi and generalized Gauss–Laguerre rules](docs/numerics.md#reusable-quadrature-rules)
  for real exponents greater than −1.
- [Cubic splines](docs/numerics.md#cubic-splines) on irregular grids with
  natural, clamped, periodic, not-a-knot, Hermite, Akima, modified Akima
  and shape-preserving PCHIP interpolation. `eval_with_derivatives` returns
  the value and first two derivatives together. Definite integrals and
  batch queries reuse knot data.
- [Tridiagonal LU](docs/numerics.md#tridiagonal-systems) with partial
  pivoting, determinants, transposed solves and parallel right-hand sides.
- [Two-dimensional Fourier transforms](docs/fft.md#two-dimensional-transforms)
  with reusable plans, in-place execution and parallel row and column passes.
- [Taylor series](docs/series.md) for rational powers, real roots and
  first-order linear differential equations.
- `Float::cmp_abs` compares magnitudes without copying significands.
- Correctly rounded `Float` methods `exp2m1`, `exp10m1`, `log2p1`, `log10p1`,
  `exprel`, `log1pmx`, `cosm1`, `cospi_m1`, `sinc` and `sincpi`, with
  checked work limits and outward-rounded
  `Interval` bounds. The scalar functions are also available in expressions,
  the [calculator](docs/cli.md), C, Python, NumPy and WebAssembly.
- [Taylor series](docs/series.md) reversion, normalized Padé approximation,
  tangent, inverse circular functions and direct and inverse hyperbolic
  functions. `Pade::to_taylor` expands a ratio to a requested order.
- [Real FFT plans, discrete cosine transforms and correlation](docs/fft.md)
  with parallel variants. `DctPlan` supports DCT-II and its normalized
  inverse. `FftPlan` supports real input and reusable output buffers.
- [Chebyshev interpolation](docs/fft.md#chebyshev-interpolation) with
  `numerics,fft`. Evaluate, differentiate and integrate the polynomial
  without further calls to the sampled function.
- [Symmetric tridiagonal eigensolvers](docs/numerics.md#tridiagonal-eigenpairs)
  with optional eigenvectors and linear storage for eigenvalues alone.
- [Reusable Gaussian quadrature](docs/numerics.md#reusable-quadrature-rules)
  with Legendre, Radau, Lobatto, Hermite, Laguerre and Chebyshev rules,
  standard normal, beta and gamma expectations, user-defined recurrences
  and parallel evaluation.
- [Paired numerical benchmarks](docs/benchmarks.md#numerical-workloads)
  and independent mpmath checks of spectra, moments and real transforms.
- `Rational::square` and `RationalScratch` for repeated exact arithmetic,
  multiply-accumulate, sums and dot products in lowest terms.
- `Limits::check_rational`, `mul_rational`, `div_rational` and `pow_rational`
  to bound numerator and denominator sizes. Products and quotients cancel
  common factors before checking result sizes.
- `FloatScratch::sum_into`, `dot_into` and `norm_into` reuse storage, round
  once at the output precision and report the rounding direction.
- [C](include/puremp.h) and [Python](python/README.md) access to reduced
  rational components, integer rounding, reciprocals and signed powers.
  Exact rational squaring is available in C, Python and [WebAssembly](wasm/README.md).
- [Comparison reports](docs/comparison.md) for rational arithmetic and
  floating-point reductions, including allocation budgets for reusable
  workspaces and MPFR checks across the `exp` and `ln` reduction cutoffs.

### Changed

- Every even-length real FFT packs pairs of samples, including lengths
  that require Bluestein convolution. Sine and cosine plans derive their
  phases from FFT roots. The last bits of transform results can change.
- Dense LU and Cholesky combine input checks in one pass and skip
  zero products in triangular solves when the sign cannot change.
- Real Jacobi SVD reuses squared norms and scratch storage, applies fused
  rotations and projects observations with exact dot products. Singular
  vectors and low result bits can differ from earlier versions.
- Tanh–sinh quadrature reuses normalized nodes and weights with `std`
  and accumulates products with one final rounding per mesh.
- Exponential integrals share fixed-point series and use scaled large-argument
  expansions that keep the final exponent separate.
- Real QR uses packed reflectors, exact dot products for projections and
  fused updates. Real convolution and correlation choose between direct
  sums, a full FFT and overlap-save blocks. Both changes can affect the
  last bits of the result.
- Small hyperbolic arguments use shorter series and share powers at high
  precision. Equally spaced barycentric grids take linear time to prepare.
- Symmetric classical Gaussian rules solve a smaller eigenproblem.
  Chebyshev grids advance by a guarded cosine recurrence. Rounding of
  stored nodes and weights can differ in the last bits.
- Exact Taylor reversion skips unnecessary Newton orders and uses a
  coefficient recurrence for eligible binomials. Composition stores
  shorter powers for low-degree inputs. Products skip sparse factors.
- Logistic regression reuses likelihood terms for repeated observations
  and scratch buffers for the Hessian.
- Matrix and cosine inverses reuse prepared spectra. Fourier inverses
  normalize by an exact small integer or a power-of-two shift.
- FFT lengths with prime factors up to seven use direct radix stages.
  Even lengths in this family pack real samples into a half-length FFT.
  Different arithmetic order can change the last bits and residuals near zero.
- With `poly`, long dense exact Taylor quotients, exponentials and
  linear ODEs use blocks of coefficients. Reciprocals reuse low terms
  through Newton iteration. Sparse denominators skip long runs of zeros.
- Dense LU and Cholesky reuse factorization scratch space and validate
  shared factors once per batch of right-hand sides.
- Sparse Lanczos uses implicit QL on the projected tridiagonal matrix
  and reuses buffers during reorthogonalization.
- Passing the same slice twice to `convolve_real` saves one forward transform.
- Taylor products omit terms beyond the requested order. Exact series
  use blocked composition and skip zero terms in elementary recurrences.
- Certified `exp` and `ln` can use prime logarithm tables through 16,384
  bits. Higher-precision logarithms reuse storage for geometric means
  and need fewer refinement attempts.
- Checked floating-point matrix products and iterative refinement reuse
  exact accumulators. LU and Cholesky solves reuse buffers across rows.
- Rational arithmetic skips redundant reductions and integer copies.
  Integer rounding uses one quotient and remainder, and GCDs reuse
  division buffers for schoolbook remainder steps.

### Fixed

- Adaptive Gauss–Kronrod quadrature preserves small panels when a
  much larger estimate disappears after subdivision.
- Fresnel integrals retain the direction of a tiny correction to the
  input or to ±½ when rounding at extreme exponents.
- Checked circular and hyperbolic functions can resolve rounding at
  exact two-term Taylor approximations even when the next term is
  thousands of bits below the requested precision.
- The calculator retains small rational offsets from the domain boundaries
  of `acosh` and `atanh` during approximate evaluation.
- Large integer square roots could set the hardware invalid-operation
  flag while converting a floating-point estimate. This caused spurious
  warnings or exceptions in NumPy for valid inputs to `sqrt` and other
  functions that use square roots.

## [0.3.11](https://github.com/KarpelesLab/puremp/compare/v0.3.10...v0.3.11) - 2026-12-14

### Added

- `BkzState` supports serial and parallel reduction one tour at a time,
  with adjustable block size and tour limit and cumulative statistics.
- C, Python and WebAssembly bindings for Babai nearest-plane approximation,
  lattice membership, coefficients on the original and reduced bases, and
  access to the reduced basis in a closest-vector plan.
- `FloatScratch::square_into` and `hypot_into` with reusable storage, plus
  `Float::square_assign_round` and `hypot_assign_round` for in-place updates.
- `lll_reduce_transform` and `lll_reduce_transform_delta` return the
  unimodular change of basis for exact integer LLL. All four exact LLL
  entry points support `_parallel` variants.
- `ModContext::square` and reusable `reduce_into`, `mul_into`, `square_into`
  and `pow_into` for fixed-modulus arithmetic.
- `CvpPlan::visit_vectors_within` streams points and exact squared distances
  through a visitor. `EnumerationSummary` reports visits and early stops.
- `Matrix<Int>::determinant_parallel` for exact fraction-free elimination.
- `babai_nearest_plane`, `lattice_contains` and `lattice_coordinates` for
  approximation and exact membership tests, including dependent generators.
- `vectors_within` and `vectors_within_with` enumerate an inclusive ball
  with optional node and result limits and cooperative cancellation.
  `shortest_vector_with_limits` and `closest_vector_with_limits` return
  the best candidate found and report whether optimality was proved.
- `bkz_reduce_transform` returns a unimodular change of basis, including
  relations among dependent rows. `bkz_reduce_with_stats` counts LLL swaps,
  enumeration nodes, insertions and completed tours. Both support parallel runs.
- `FloatScratch::fma_into` for single-rounding fused multiply-add and
  `ArithmeticScratch::rem_into` for reusable integer remainders.
- `ArithmeticScratch::div_exact_into` for repeated exact divisions.
- `ArithmeticScratch::isqrt_rem_into` computes a root and remainder together.
- Ordered parallel batches of independent floating-point LLL and BKZ reductions.
- [`CvpPlan`](docs/parallel.md#closest-vector-queries) for repeated
  closest-vector queries, including ordered parallel batches. Parallel
  shortest- and closest-vector searches can split a single large tree.
- Integer lattice reduction, vector search and reusable plans in
  [C](include/puremp.h), [Python](python/README.md#integer-lattices)
  and [WebAssembly](wasm/README.md#integer-lattices).
- `Nat::isqrt_rem` returns the floor square root and remainder together.
- [Paired sine and cosine comparisons](docs/comparison.md) against MPFR
  with full-precision checks and allocation budgets.

### Changed

- Exact LLL uses bounds to settle Lovász comparisons, falling back to the
  full products near equality. Workers reuse product buffers across wide
  swap updates. Bounded searches update sibling distances
  without a fresh division at every node.
- Faster certified exponential and logarithm evaluation at medium precisions.
- Faster ordinary products with medium-width odd moduli in `ModContext`.
- BKZ, vector searches and sieving use leading limbs for Gram ratios when
  they determine the same rounded quotient as a full division.
- `ModContext` reuses buffers for even moduli and computes power-of-two
  residues with a mask.
- Parallel lattice searches split promising branches more deeply and share
  pruning bounds after exact verification. Integer determinants, Hermite
  form pivot searches and lattice projections reuse Bareiss product buffers.
- Faster two-limb remainders and aligned floating-point sums.
  `ArithmeticScratch::isqrt_into` reuses larger square root buffers.
  The comparison suite checks fused multiply-add against MPFR.
- Exact integer division recovers quotient digits from low limbs.
  `CvpPlan` caches the triangular projection for repeated targets.
- BKZ reuses overlapping block data and maintains exact Gram–Schmidt
  entries through unit insertions. Expensive block searches and the final
  search after sieving can use parallel workers.
- Faster certified sine and cosine, paired trigonometric evaluation,
  integer square roots and short-quotient remainders.

### Fixed

- Exact LLL rejects a delta outside the documented interval `(1/4, 1]`.
  Values above one could cause repeated swaps without termination.
- Large dependent generating sets near full rank use certified LLL to
  avoid runaway coefficient growth during row elimination.
- `Nat::low_bits` handles bit counts larger than `usize` on 32-bit targets.
- Lattice enumeration retries with rational distances and unbounded
  integer coefficients on uncertain floating-point bounds or extreme
  scales. This avoids excessive searches along short axes and removes
  the previous `i64` limit from the exact fallback.

## [0.3.10](https://github.com/KarpelesLab/puremp/compare/v0.3.9...v0.3.10) - 2026-12-13

### Added

- [Parallel lattice reduction](docs/parallel.md#lattice-reduction) for
  certified floating-point LLL, tracked transformations and BKZ. All six
  entry points support scoped workers and reusable pools. The lattice
  benchmark now measures individual reductions and independent batches.
- Optional `parallel-pool` feature and [reusable worker pools](docs/parallel.md#reusing-workers)
  for repeated calls. `parallel::map_init` initializes scratch storage per
  range. Only `parallel-pool` adds the `rayon-core` dependency.
- Real transforms `rfft` and `irfft` with serial and parallel support for
  arbitrary signal lengths, plus `Matrix::as_mut_slice` and `inverse`.
- Parallel LU, Cholesky, QR, inversion, SVD and eigenvector routines,
  multiple linear and logistic regression, and maximum likelihood fitting
  for normal, lognormal, gamma and exponential distributions.
- [Scoped parallel operations](docs/parallel.md) with caller-inclusive
  thread budgets, ordered maps, fallible maps and disjoint mutable chunks.
  The optional `parallel` feature now covers factorials, binomial coefficients,
  Float reductions, dense and sparse matrix products and solves, transforms,
  polynomial batches, derivatives, quadrature, sparse Lanczos iteration,
  bootstrap intervals and goodness-of-fit simulations. Parallel methods
  also cover FFT plan setup, batch moments, simple linear regression and
  certified evaluation of π, ln 2, e, Catalan’s constant and Euler’s constant.
- In-place `Float` methods `neg_assign`, `checked_ldexp_assign` and
  `round_assign` for negation, binary scaling and precision changes.
- [Numerical solvers](docs/numerics.md) for Gauss–Kronrod and tanh–sinh
  integration, Brent root finding and minimization, automatic and finite
  difference Jacobians, generalized Schur decomposition, homogeneous
  eigenpairs and sparse symmetric eigenproblems.
- [Special functions](docs/special.md) for complex gamma, log gamma,
  Riemann zeta and principal Lambert W, plus outward-rounded interval
  functions including gamma across its positive minimum.
- [Statistical models](docs/stats.md) for categorical, Dirichlet and
  multivariate normal data, conjugate updates, multiple linear and logistic
  regression, and one-sample Kolmogorov–Smirnov and Anderson–Darling tests.
- [C](include/puremp.h), [Python](python/README.md) and
  [WebAssembly](wasm/README.md) support for seeded sampling, streaming
  moments, linear regression, bootstrap mean intervals and vector ODEs.
  Native binaries and Python wheels support per-call thread limits.
- [Worker scaling benchmarks](docs/benchmarks.md) and
  [independent accuracy checks](docs/differential.md) for the new solvers.

### Changed

- Reused squared norms, Gram entries and triangular workspaces during
  lattice reduction. Accelerated modular rank checks, signed dot products
  and interval certification. BKZ skips a redundant exact orthogonalization
  when modular rank proves independence.
- Accelerated factorials, central binomial coefficients, integer division,
  remainders, GCDs, square roots and common Montgomery widths. Large
  balanced products can run Karatsuba or Toom subproducts concurrently.
- Reduced temporary storage in Float arithmetic, elementary series and
  FFTs. Square roots reuse trial division remainders at rounding boundaries.
  With `std`, bounded per-thread caches reuse constant enclosures and
  quadrature rules across calls.
- Improved dense Float and sparse products, fused moment calculations
  and sped up Anderson–Darling simulations. Normal and lognormal fits
  can differ in the last bits through more accurate moment calculations.
- Extended worker benchmarks through 32 threads and added native x86-64
  and ARM64 scaling reports. Library comparisons now cover integer
  remainder and square root plus Float exponential, sine and cosine.
- Batch statistics and simple linear regression accumulate exact sums
  and centered products for bounded input spans. Improved accuracy can
  change the last bits of previous results. Quantiles select the required
  ranks in linear time.
- Reduced allocations in mixed-precision Float comparisons, exact
  reductions and FFT butterflies. Improved fixed-width multiplication,
  self-convolution and the final division for several certified constants.
- Parallelized more of large integer and polynomial transforms and
  distributed wide matrix products across workers within a row.
- Improved 1024-bit integer multiplication, aligned 4096-bit Float
  addition and exact polynomial differentiation. C norm and log-sum-exp
  calls now borrow the input values without cloning their significands.
- Extended real Bessel argument ranges and high-order recurrence support.
  Tiny Bessel and hypergeometric corrections can resolve directed rounding
  even when the leading term is exactly representable.
- Integer products, factorization and lattice sieving respect scoped
  thread limits. Existing serial entry points remain available.
- Release pull requests refresh the WebAssembly and comparison lockfiles
  after a version bump.

### Fixed

- Empty LLL subranges at the end of a basis leave it untouched. BKZ
  scheduling estimates saturate on very large inputs.

## [0.3.9](https://github.com/KarpelesLab/puremp/compare/v0.3.8...v0.3.9) - 2026-12-13

### Added

- [Certified special functions](docs/special.md) for generalized
  hypergeometric series, spherical Bessel functions, Struve H and L and
  the imaginary error function. Complex erf, erfc, erfi, Dawson and
  integer-order Bessel J and I certify both components.
- Automatic working precision with `Float::checked_adaptive`, unique
  interval rounding, certified bisection and interval Newton roots.
  `integrate_gauss3_certified` encloses a three-point Gauss–Legendre
  integral using a sixth derivative bound.
- [Statistics](docs/stats.md) including Pareto, geometric, hypergeometric
  and multinomial laws. All 19 models support sampling and maximum
  likelihood fitting. Added mergeable moments and covariance, t-tests,
  chi-square tests, linear regression and percentile bootstrap intervals.
- [Matrix and numerical solvers](docs/numerics.md) for Hermitian and
  generalized eigenproblems, complex matrix exponential, logarithm and
  square root, single-rounding sparse products and reusable sparse solves.
  Added adaptive BDF2, multiple ODE event searches, certified component
  roots of cubic interpolants, trust-region Newton minimization and
  constrained nonlinear least squares.
- [C](include/puremp.h), [Python](python/README.md) and
  [WebAssembly](wasm/README.md) bindings for likelihood fits, real special
  functions, scalar quadrature and initial value problems.
  [NumPy](python/NUMPY.md) gains axis reductions, batched matrix products
  and additional elementwise functions.
- [Independent solver checks](docs/differential.md), accuracy comparisons,
  four fuzz targets and [benchmarks](docs/benchmarks.md) for aligned
  operands and the neighbors of large exact quotients.

### Changed

- Extended real ₂F₁ to negative arguments outside the unit disk and
  convergent values at one.
- Reduced work and temporary storage for equal-exponent addition, 1024-bit
  multiplication and normalized four-limb divisors. Large quotient correction
  uses rectangular partial products and smaller recursive division blocks.
- The `ffi` feature now enables `numerics`. Updated the comparison and
  WebAssembly lockfiles for the 0.3.8 release.

## [0.3.8](https://github.com/KarpelesLab/puremp/compare/v0.3.7...v0.3.8) - 2026-12-13

### Added

- Checked binary addition, subtraction and precision changes. `Float::sum`
  and `Float::dot` round once after exact accumulation. `FloatScratch` reuses
  buffers across operations. In-place methods return the rounding direction.
- Real nth roots, cube roots, reciprocal square roots, base-10 logarithms
  and exponentials, and the arithmetic–geometric mean.
- Exact binary scaling with `frexp` and `ldexp`, three remainder operations
  (`fmod`, `remainder`, `remquo`) and single-rounding weighted sums and
  Euclidean norms.
- Half-turn trigonometric pairs, tangent and inverse angles, `logaddexp`,
  `logsumexp`, `log1mexp` and `erfcx`. Finite intervals now enclose powers,
  fused multiply-add, logarithms, hyperbolic functions, error functions and
  half-turn trigonometric ranges with interior extrema and pole checks.
- [Checked special functions](docs/special.md) for both real branches of
  Lambert W, exponential and Fresnel integrals, Legendre elliptic integrals,
  Jacobi functions, inverse regularized gamma and beta tails, Dawson's
  integral, ₀F₁, ₁F₁, ₂F₁ and five families of orthogonal polynomials.
- Correctly rounded inverse error functions, checked incomplete gamma and
  beta tails, digamma and polygamma, Hurwitz zeta, integer-order real
  polylogarithms, Airy Ai and Bi, and integer-order Bessel J, Y, I and K.
  Use `checked_riemann_zeta` for negative arguments.
- Checked complex powers, square roots, logarithms, exponentials, circular
  and hyperbolic functions and their inverses. Signed zeros select the
  side of a branch cut and each component rounds independently.
- Student t, chi-squared and F distributions with densities, direct tails,
  quantiles and inverse survival functions. `Normal::isf` also accepts a
  small upper-tail probability directly.
- Gamma, beta, Weibull, log-normal, Cauchy, logistic, binomial, Poisson and
  negative binomial distributions. All fifteen laws support checked log
  probabilities. The [statistics guide](docs/stats.md) covers eight maximum
  likelihood estimators and four confidence intervals.
- Real Schur decomposition, complex right eigenvectors of real matrices,
  complex QR and Cholesky factors, matrix exponential, logarithm, square
  root and powers, and Sylvester solves. `solve_refined` returns rigorous
  residual and forward error bounds for the stored binary inputs.
- Sparse LU and Cholesky, restarted GMRES, preconditioned conjugate
  gradients, Jacobi, SSOR and incomplete LU and Cholesky factors.
- Complex SVD, Schur form and right eigenpairs, matrix trigonometric and
  hyperbolic functions, Fréchet derivatives, sparse LSQR and LSMR, and
  sparse iterative refinement with a rigorous residual bound.
- L-BFGS, box-constrained minimization, Levenberg–Marquardt least squares,
  gradients, Jacobians, Hessians, Hessian-vector products and higher
  directional derivatives. Reverse-mode differentiation supports weighted
  outputs. Adaptive Dormand–Prince 5(4) integrates scalar and vector ODEs.
- [Numerical solvers](docs/numerics.md) for smooth nonlinear constraints,
  dense ODE output, event crossings and stiff systems using SDIRK2.
- Certified complex root isolation with disjoint rational disks and
  multiplicities. Number fields support embeddings, generated subfields,
  composita, relative traces, norms and characteristic polynomials.
- Bounded expression evaluation with rounding at each step in Rust, C,
  Python and WebAssembly. The bindings expose single-rounding reductions,
  special functions and directed probabilities. C and Python add matrix
  functions and Sylvester solves.
- Floating matrix arithmetic, QR, SVD, complex eigenpairs of real matrices
  and refined solves in C, Python and WebAssembly. Python supports `+`, `-`
  and `@` on `FloatMatrix`. CI checks the exported C symbols against the header.
- Fuzz tests for expressions, complementary tails and solver error bounds.
  [Accuracy reports](docs/differential.md) compare all five rounding modes
  with independent references. Matrix reports separately check numerical
  residuals and use exact rational arithmetic to verify solve bounds.
- [NumPy object arrays](python/NUMPY.md), eight executable
  [cookbook examples](docs/cookbook.md), MPC and mpmath comparisons, and
  [benchmark reports](docs/comparison.md#public-reports) with native
  timing ratios and peak heap usage.

### Performance

- Specialize aligned floating-point addition, four-limb multiplication and
  53-bit square roots. Defer more partial products in large integer division.
  The [measurements](docs/comparison.md#fixed-width-arithmetic-measurements)
  include native timing ratios and allocation counts. Paired benchmarks
  also cover rounding boundaries, cancellation, reused LU and inverse tails.
- Accelerate Lehmer GCD with high-word bounds. Compute fewer low limbs
  for large floating-point products, round aligned quotients from residual
  bounds and use a bounded trial quotient for square roots. Ambiguous
  cases fall back to exact arithmetic.
- Extend Airy evaluation to |x| ≤ 2³² and Bessel evaluation to |x| ≤ 2⁴⁰,
  subject to the [order and precision limits](docs/special.md#large-arguments-and-limits).
- Add Linux thread CPU timings, median absolute deviations and allocation
  checks for repeated floating-point operations.
- Reuse working storage for large modular powers, floating-point addition
  and division. Round single-word results directly and propagate carries
  and borrows in larger groups.
- Speed up long division by subtracting each partial product before
  applying the borrow from the preceding limb.
- Use certified prime-log reduction for high-precision logarithms. Skip
  the orthogonal basis when requesting eigenvalues alone.

### Fixed

- Validate ECPP point addition over composite rings and expand the table
  to 62 discriminants with class polynomials of degree up to six.
- Check questionable floating-point LU pivots using exact arithmetic and
  reject singular matrices before computing a logarithm.
- Preserve method inference for nested dual numbers and fix documentation
  links when optional polynomial and number field dependencies are disabled.
- Updated the standalone comparison and WebAssembly lockfiles for v0.3.7.
  Release notes link to the full commit history alongside the curated changes.

## [0.3.7](https://github.com/KarpelesLab/puremp/compare/v0.3.6...v0.3.7) - 2026-12-13

### Added

- Certified rounding and checked precision budgets for `pow`, `erf`, `erfc`,
  `gamma`, `ln_gamma`, `zeta` and all five mathematical constants.
- Incomplete gamma and beta functions, their regularized probability tails,
  inverse error functions and sampling for normal, uniform and exponential
  distributions. These functions use numerical approximations.
- `Complex<Float>::checked_div` and `div_rounded` round each component
  of a finite quotient once. Complex `sin_cos` and `sinh_cosh` return pairs.
- Pivoted LU and Cholesky factors with reusable solves, mixed dense and
  sparse products, conjugate gradient, BiCGSTAB, BFGS and damped Newton.
- Certified real-root isolation with rational bounds and multiplicities.
  `Poly::mul_fft` supports exact integer and approximate floating products.
- Mixed owned and borrowed `Float` arithmetic operators.
- C and Python numerical functions, floating matrices, linear solvers and
  statistics. NumPy object arrays preserve exact and high-precision entries.
- [WebAssembly bindings](wasm/README.md) for Node and browsers with
  TypeScript declarations.
- Automated library comparisons, allocation budgets and streaming MPFR
  differential checks with high-precision and extreme-scale fixtures.

### Fixed

- LU and Cholesky verify unresolved pivots with exact rational arithmetic.
  This distinguishes exact singularity from a genuinely small pivot.
- Complex tangent and hyperbolic tangent retain small components when
  intermediate hyperbolic values would round to the same number.
- The comparison tool builds with the v0.3.6 lockfile. The comparison and
  WebAssembly workflows refresh the local dependency after version changes.

### Performance

- Single-limb float division uses the exact integer remainder. Certified
  logarithms reuse scratch space and reduce arguments against prime logs.
- Integer quotient calculations skip unnecessary remainder allocations and
  defer low products until their error bound requires an exact correction.
  Montgomery squaring combines product and reduction work.
- Sparse multiplication accumulates only active columns. Complex function
  pairs share argument reduction and exponential work.

## [0.3.6](https://github.com/KarpelesLab/puremp/compare/v0.3.5...v0.3.6) - 2026-12-13

### Other

- Preserve complex logarithms near the unit circle and inverse trig on the real axis
- Share certified sine and cosine work in transforms, roots, series and complex functions
- Document numerical guarantees, feature selection, bindings and performance tools
- Retain small residuals in SVD projections, complex linear roots and sample statistics
- Bind complex, interval and rational matrix operations in Python
- Test minimal calculator and wire builds and compile numerical APIs on embedded targets
- Certify hyperbolic functions and their inverses with explicit precision budgets
- Expose complex numbers, real intervals and rational matrices through the C ABI
- Fuzz canonical wire decoding, nested types and resource limits
- Compare arithmetic throughput and allocation counts with GMP, MPFR, Rug and num-bigint
- Expand the calculator with exact functions, real approximations and script support
- Preserve small components and signed zeros in complex square roots
- Certify inverse trigonometric rounding and handle signed axes in atan2
- Share certified sin and cos evaluation and reduce large and pi-scaled angles exactly
- Encode typed numbers and matrices with a portable versioned binary format and bounded decoder
- Pair sieve projections across eight SIMD lanes with a scalar fallback
- Compute high-precision statistics and normal, exponential and uniform distributions
- Find real and complex polynomial roots with multiplicities and residual checks
- Certify expm1, log1p, exp2 and log2 and preserve near-one logarithms
- Reuse radix-two roots and Bluestein kernels across in-place FFTs
- Defer and coalesce exact Gram-Schmidt updates in BKZ and sieve tours
- Enclose definite integrals using interval extensions and bounded Simpson remainders
- Round fused multiply-add and hypot once and expose adjacent floats and ulps
- Solve least-squares systems and compute pseudoinverses and condition numbers with rank cutoffs
- Preserve rounding directions, enclose ball operations and check matrix, interval and BKZ boundaries

### Added

- `Float::from_int_ternary`, `from_rational_ternary`, `from_f32_ternary`, and
  `from_f64_ternary` report the direction of rounding.
- `Interval::contains`, `Interval::checked_div`, and checked matrix construction
  and access through `Matrix::try_new`, `try_get`, and `try_get_mut`.
- Single-rounding `Float::fma` and `hypot`, their checked and ternary
  variants, and `next_up`, `next_down` and `ulp`.
- Certified rounding for `expm1`, `log1p`, `exp2`, `log2`, `sin_cos`, `sinpi`,
  `cospi`, inverse trigonometric functions, `sinh`, `cosh`, `tanh` and
  their inverses. Checked methods accept explicit working limits.
- Least squares, pseudoinverses and condition numbers with configurable
  singular value cutoffs. `roots` computes numerical polynomial roots
  with multiplicities.
- `stats` provides descriptive statistics and normal, exponential and
  uniform distributions. `integral` provides certified quadrature for
  functions supplied with interval enclosures.
- `Wire` and a [versioned binary format](docs/wire.md) with bounded decoding.
- C and Python APIs for complex numbers, real intervals and rational matrices.
- Calculator scripting, number theory functions and approximate real
  expressions. See the [calculator guide](docs/cli.md).
- A standalone [comparison tool](docs/comparison.md) for timings against
  GMP, MPFR, Rug and num-bigint, and for profiling Rust allocation requests.

### Fixed

- Ball conversions enclose inexact inputs at low precision. Division by a ball
  containing zero returns an indeterminate ball, and square root encloses the
  defined part of a ball crossing zero.
- Ball bisection preserves the bracket when the working precision rounds a
  midpoint out of its interior.
- Matrix access validates each coordinate and matrix construction checks for
  dimension overflow.
- BKZ checks exact improvements whose floating-point norm rounds to the
  pruning cutoff.
- Complex square roots preserve tiny components near the real axis and
  respect signed imaginary zeros on the negative real axis.
- Complex logarithms retain small real parts near the unit circle.
  Complex inverse sine and cosine avoid cancellation on the real axis.
- `atan2` handles signed zeros on both axes. Statistics, least squares
  and complex linear roots retain small residuals in cancellation cases.

### Performance

- `FftPlan` and `FftWorkspace` reuse roots, chirps, transformed kernels
  and scratch buffers for repeated Fourier transforms.
- Large-angle reduction uses a window of precomputed bits of 2/π.
  `sin_cos` shares the reduction between both outputs.
- BKZ and lattice sieving defer and combine exact Gram–Schmidt updates.
  The sieve evaluates paired projections with a scalar fallback.
- Float addition retains the rounding information from tiny addends without
  allocating storage proportional to the exponent gap.
- Interval multiplication and division select the extrema from endpoint signs,
  reducing the number of directed operations. Rational-to-ball conversion
  obtains its error bound directly from the rounding flag.

## [0.3.5](https://github.com/KarpelesLab/puremp/compare/v0.3.4...v0.3.5) - 2026-12-13

### Other

- Document precision guarantees, feature choices, native wheels and release changes
- Bound the final AGM iteration with one mean and expand MPFR special function coverage
- Expose tangent in C and Python and return elementary function errors without unwinding
- Round-trip balls and p-adic values, validate numeric encodings and document Serde formats
- Stage Hensel reconstruction by candidate degree and verify factors by exact division
- Retain tiny arguments, exact powers and distances to poles during adaptive evaluation
- Apply native ARM64 arithmetic thresholds and verify generated profiles with Cargo
- Check the packaged crate and public API on release PRs and expand embedded CI coverage
- Preserve small Jacobi blocks, deflate dependent SVD columns and check transform limits
- Serialize arithmetic settings, sparse data, expressions, units and solver results with shape checks
- Certify exp, ln, sin, cos and tan rounding, enclose intervals and compare against MPFR
- Document native arithmetic calibration and profile selection
- Fuzz decimal scales, binary ties, sparse arithmetic, convolutions and Taylor identities
- Reuse division, GCD and root buffers, speed up decimal I/O and lift Hensel factors in stages
- Implement high-precision Householder QR, Jacobi SVD and symmetric eigenpairs
- Add truncated Taylor series for exact and floating-point higher derivatives
- Support named symbolic polynomials, exact simplification, substitution and derivatives
- Add exact unit conversions and checked SI dimensional arithmetic
- Add arbitrary-length high-precision FFTs and linear convolution
- Bundle the native library in Python wheels and publish tested assets with GitHub releases
- Round separated Float addends without allocating across the exponent gap
- Compute Float square roots up to 63 output bits with an exact u128 radicand window
- Propagate solver diagnostics through puremp results and support core error handling
- Compile polynomial benchmark helpers in standalone number field test builds
- Respect optional features in tests, examples and no_std unit builds
- Explain fixed-scale rounding, algebra, solver accuracy, Python and performance options
- Provide Python numeric bindings with exact conversions and round-trip tests in CI
- Document the new arithmetic layers and exercise solvers in bare-metal CI
- Extend the C ABI with decimals, exact conversions, integer division and transcendental functions
- Report finite Float domain and normalized exponent errors through checked operations
- Integrate smooth functions and solve initial value problems at caller-selected precision
- Preserve tiny logarithms near one and compare arithmetic with independent seeded oracles
- Track paired arithmetic benchmark regressions and archive CI measurements
- Check arithmetic domains and modular compatibility and add configurable size limits
- Reuse arithmetic scratch space and modular reductions, tune thresholds and add parallel paths
- Add sparse algebra, multivariate Gröbner bases and exact two-phase simplex
- Add single-rounding decimal division, roots, powers, contexts and compact formatting
- Merge remote-tracking branch 'origin/master'
- Add forward-mode automatic differentiation over generic rings and Float

### Added

- Added correctly rounded `Float` methods for exp, ln, sin, cos and tan,
  checked precision budgets and outward-rounded interval versions.
- Added arbitrary-length FFTs, convolution, thin QR and SVD, symmetric
  eigendecomposition and higher derivatives through Taylor series.
- Added named polynomial expressions, symbolic derivatives, exact unit
  conversions and dimensional checks.
- Added Serde support for balls, p-adic values, sparse types, arithmetic
  settings, expressions, quantities, series, linear programs and results.
- Exposed tangent to C and Python and returned errors on certification
  failures at the language boundary.
- Bundled the shared library in Python wheels for Linux, macOS and Windows.
- Added MPFR comparisons, five more fuzz targets, native ARM64 and x86-64
  calibration jobs, and package and public API checks.
- Added fixed-scale decimal division, square roots, powers, reciprocals,
  scientific and engineering formatting, and a context with sticky flags.
- Added checked arithmetic and configurable limits for parsing, magnitude,
  scale and precision.
- Added forward-mode differentiation, sparse matrices and polynomials,
  multivariate polynomial division and Gröbner bases, and rational simplex.
- Added arbitrary-precision quadrature and initial-value ODE solvers with
  tolerance and evaluation controls.
- Extended the C ABI and added Python bindings for integers, rationals,
  binary floats and decimals.
- Added seeded differential tests and paired CI benchmark comparisons.

### Fixed

- Rejected invalid modular, matrix, interval and algebraic representations
  during deserialization.
- Preserved tiny arguments and distances to poles in adaptive special
  functions, including inverse hyperbolic functions, gamma and zeta.
- Preserved small independent blocks in Jacobi eigenvalue calculations and
  handled cancellation in rank-deficient SVD inputs.
- Continued searching for a suitable prime when the first candidates all
  merge roots during polynomial factorization.
- Preserved tiny differences from one in `Float::ln`, including directed rounding.
- Rejected arithmetic across incompatible `ModInt` moduli in release builds.

### Performance

- Accelerated decimal conversion and staged Hensel lifting by factor degree.
- Reused scratch storage for recursive division, GCD and integer square
  roots. Calibrated native x86-64 and ARM64 arithmetic thresholds.
- Added bounded multi-prime and rectangular series evaluation for elementary
  functions and an arithmetic–geometric mean algorithm for high-precision logs.
- Added reusable natural number scratch buffers, cached modular reductions,
  tunable multiplication, division and GCD thresholds, and opt-in parallel
  multiplication and factorization.

## [0.3.4](https://github.com/KarpelesLab/puremp/compare/v0.3.3...v0.3.4) - 2026-12-13

### Added

- *(poly)* CLD columns and two-sided bounds in van Hoeij recombination
- *(dlog)* index calculus in prime fields
- *(poly)* adaptive van Hoeij recombination with gradual trace feeding
- *(lattice)* pump down, db truncation, SIMD kernels and sieve tests
- *(lattice)* G6K-style sieve kernel, pump and pump-and-jump BKZ
- *(lattice)* transform-returning and generating-set (MLLL) floating-point LLL
- *(lattice)* floating-point L² LLL with certified output
- *(simd)* opt-in nightly `simd` feature and shared f64 vector kernels
- *(lattice)* BKZ reduction with exact SVP/CVP enumeration

### Fixed

- *(lattice)* keep the sieve's bucket search out of the `std` gate
- *(lattice)* guard the sieve's center draw for a tiny database
- *(nat)* dead-code warning in release test builds
- *(poly)* equal-degree splitting exponent overflow in factor_mod_p

### Other

- Detect terminating decimal quotients and skip excess precision work
- Document conversion and rounding semantics and benchmark numeric I/O
- Convert dyadics without expanding the scale and parse exact decimals with int alone
- Round Float directly to native formats and bound mixed-precision division and square root work
- Round decimal division once and preserve scale across conversions and serde
- Round integer and rational conversions directly and accelerate rational decimal output
- *(readme)* BKZ tours on the floating-point LLL
- *(lattice)* cross-check the floating-point inner LLL on q-ary bases
- *(lattice)* pick the inner LLL by the size of the exact data
- *(lattice)* decide sub-range LLL just below the caller's delta
- *(lattice)* run BKZ's inner LLL in certified floating point
- *(lattice)* BKZ timing sweep over ranks and block sizes
- *(readme)* sieve threading and database carry
- *(lattice)* sketch the whole database in one kernel
- *(lattice)* one search-then-apply reduction pass, best partner first
- *(lattice)* thread, batch and age the sieve kernel
- *(lattice)* carry the sieve database through an insertion
- *(readme)* CLD columns in van Hoeij recombination
- *(poly)* CLD column tests and a factor() differential dump
- *(poly)* benchmark recombination on large-coefficient and small inputs
- *(readme)* gradual-feeding van Hoeij recombination
- *(poly)* highly split cyclotomic products factor via van Hoeij
- *(poly)* single exponentiation for the splitting exponent when p^d fits
- *(readme)* document the lattice sieve kernel
- *(lattice)* record the measured dims-for-free margin and BKZ-40 baseline
- *(lattice)* pump down off by default; sieve test to rank 40
- *(lattice)* expose bkz internals to sibling modules
- *(readme)* floating-point LLL generating sets, transform, van Hoeij
- *(lattice)* keep the transform test fast in debug builds
- *(lattice)* time transform tracking and generating sets in lattice_bench
- *(poly)* floating-point LLL for van Hoeij recombination
- *(readme)* document floating-point LLL
- *(lattice)* simd kernels for the f64 GSO rows; cost-based certificate choice
- *(lattice)* describe the interval certificate of lll_reduce_fp
- *(lattice)* clippy and std-only gating for the fp LLL benches
- *(lattice)* multiprecision interval certificate before the exact check
- *(lattice)* independent exact checks for the floating-point LLL
- *(lattice)* f64 interval certificate and lazily discovered Gram rows
- *(readme)* document the nightly-only simd feature
- build stable jobs without nightly-only features; add nightly-simd job
- *(readme)* document BKZ and SVP/CVP enumeration
- satisfy new clippy lints (needless_bool, needless_range_loop)
- *(lattice)* BKZ/SVP/CVP integration tests and hard-instance bench

### Numeric conversions and rounding

- Added native `f32` and `f64` conversions for integers, rationals, dyadics
  and decimals, plus directed `Float::to_f32_round`, `to_f64_round`,
  `to_int`, `from_int_exp` and `round_ternary`.
- Fixed incorrect rounding of large ratios, high-precision floats and
  subnormals. Mixed-precision division and square root now compute only
  the bits needed for the requested result and its rounding direction.
- Added rational radix I/O for bases 2–62 and `Rational::to_decimal_string`.
  Fixed-point output now scales once per number. The `num-traits` bridge
  supports primitive conversions for `Int`, `Nat` and `Rational`, including
  128-bit integers.
- Added `Decimal::checked_div_exact` and `Decimal::from_rational_exact`.
  High-precision division skips unnecessary padding for terminating results.
- Added `Decimal::precision`, `from_rational` and `to_exact_string`. Decimal
  division rounds from the exact remainder, and rounding handles carries
  across all significant digits. Serde preserves the exponent, including
  for zero, and may emit exponent notation.
- Dyadic decimal and fraction parsing now work without the `rational`
  feature. Added `Dyadic::ceil` and avoided large shifts when comparing
  values with distant scales.
- Operations requiring a normalized exponent or scale outside `i64` now
  report overflow or panic consistently in affected arithmetic paths.

## [0.3.3](https://github.com/KarpelesLab/puremp/compare/v0.3.2...v0.3.3) - 2026-11-04

### Added

- *(nat)* RadixConverter with cached power ladders
- *(int)* constant-time modpow_sec for secret exponents
- *(int)* ASCII byte-slice radix I/O, pow10/mul_pow10, u64 Nat::pow

### Fixed

- *(int)* addmul/submul fast path overflowed i128 on large single-limb operands
- *(nat)* keep no_std builds working without f64::sqrt
- *(algebraic)* keep the value when negation, negative scaling or reciprocal flips the interval

### Other

- *(nat)* isqrt in stack buffers up to 192 limbs
- *(nat)* radix ladders as odd part times a power of two
- *(nat)* wrap-around products in Newton division
- *(nat)* shorter carry chain in the division submul_1 kernel
- *(nat)* faster multiplication and squaring
- *(nat)* allocation-free double-word Lehmer gcd/extgcd and cheaper Half-GCD
- *(nat)* product-scanning Montgomery kernels for modpow and modpow_sec
- *(nat)* allocation-free Karatsuba square root on limb slices
- *(nat)* Newton-reciprocal division for long quotients, tighter BZ padding
- *(nat)* faster isqrt base case and fewer temporaries per level
- *(int)* extended Lehmer / Half-GCD extended_gcd with GMP cofactor normalization
- *(int)* borrow magnitudes, in-place add/sub and u64 fast paths

### Added

- *(int)* `Int::add_u64`/`sub_u64`/`mul_u64` and in-place
  `add_assign_u64`/`sub_assign_u64`/`mul_assign_u64`; `Int::from_limb_vec`
- *(int)* `Nat`/`Int::modpow_sec`: constant-time modular exponentiation for
  secret exponents (odd moduli), like GMP's `mpz_powm_sec` — Montgomery CIOS
  with masked final subtraction, fixed windows over every exponent bit, a
  full masked table scan per lookup, and bit-serial masked reductions
- *(int)* ASCII byte-slice I/O without `&str`/`String`:
  `Nat`/`Int::from_ascii_radix`, `to_ascii_radix`, `write_ascii_radix`
  (appends to a `Vec<u8>`)
- *(int)* `Nat`/`Int::pow10` and `mul_pow10`
- *(nat)* `RadixConverter`: printing / parsing in a fixed radix with the power
  ladders (and Newton reciprocals of the large print divisors) cached across
  calls, for converting many numbers of similar size (~10–25% faster at
  10k–100k digits)
- *(nat)* `Nat::from_limb_vec`/`into_limbs` (no copy), `add_u64`,
  `checked_sub_u64`, `mul_u64`, and `+= &Nat`, `+= u64`, `*= &Nat`, `*= u64`

### Changed

- *(nat)* `Nat::pow` takes a `u64` exponent (like `Int::pow`), answering
  bases `0`, `1` and `2^k` directly

### Performance

- *(nat)* `Nat::mul`/`Nat::square` are 1.1–1.9× faster from ~1000 bits up:
  an interleaved `addmul_2` basecase with short carry chains, unrolled
  carry-flag add/sub loops, allocation-free Toom-3/Toom-3.2/Toom-4 (and
  Toom-3/Toom-4 squaring) on limb slices with one shared scratch buffer,
  block-split unbalanced products, radix-4 NTT butterflies, and NTT lengths
  that wrap a few top coefficients (fixed up exactly) instead of padding to
  the next size step; crossovers retuned (Toom-3 from ~96 limbs, NTT from
  ~2000)
- *(nat)* `Nat::modpow` (odd moduli) and `Nat::modpow_sec`/`Int::modpow_sec`
  use new Montgomery kernels (finely integrated product scanning, constant
  flow, no per-step allocation); `modpow` also switches to sliding windows and
  `modpow_sec` gets its `R² mod m` and base conversion from Montgomery
  operations instead of bit-serial reductions: `modpow` 1.3–1.35× faster at
  512–4096 bits, `modpow_sec` 1.6× at 512 bits and 1.7–2.2× at 2048–4096 bits
- *(nat)* `Nat::isqrt` is 2.7–4.5× faster up to ~12k bits: an `f64`-seeded
  single-step `u128` base case, and an allocation-free Karatsuba square root
  on limb slices below 96-limb roots, run entirely in stack buffers
- *(nat)* Schoolbook division's `submul_1` kernel uses the `!(!r + a·q)`
  form, adding the carry last (the addmul kernels' short carry chain): ~20%
  faster per limb, ~1.25× faster division at 4096/2048 bits
- *(nat)* Radix conversion keeps its power ladders as odd part × power of
  two (`10^e = 5^e·2^e`), so products and divisions against them are ~30%
  shorter for radix 10, and the parse base case is retuned: decimal parsing
  ~1.3× and printing ~1.2× faster at 100k–1M digits
- *(nat)* Large Newton divisions take their back-multiplication and the
  reciprocal's Newton-step product modulo `β^L − 1` (one cyclic transform of
  about half the length, the true value recovered from its small signed
  residue); balanced divisions switch to Newton from ~6000 limbs, 10–23%
  faster than Burnikel–Ziegler there
- *(nat)* Division: Burnikel–Ziegler pads the divisor to a block that halves
  evenly down to the base case instead of the next power of two (12–33% at
  non-power-of-two sizes), and long quotients (and very large operands) use
  Newton-reciprocal division — ~2 products per further quotient block instead
  of ~5 (e.g. a 5n/n division at 8000 limbs drops from ~20 to ~11 products)
- *(nat)* `gcd`/`extended_gcd`/`modinv`: allocation-free double-word Lehmer
  (Jebelean's exact-quotient condition, ~64 bits per in-place pass, cofactors
  tracked as magnitudes), the same pass as the Half-GCD base case, a
  top-part Half-GCD driver with an `O(n)` residue guard, and retuned
  crossovers: gcd 1.3–2× faster (256 bits to 200k bits), extended gcd
  1.6–2.6×
- *(int)* `Int::extended_gcd` uses an extended Lehmer loop (and the Half-GCD
  driver past ~256 limbs) and reduces the Bézout pair to the same
  GMP-normalized cofactors, instead of quadratic plain Euclid: ~17× faster at
  256 bits, ~16× at 20k bits; `Int::modinv` takes the same path
- *(int)* `Int` arithmetic, division and comparison borrow multi-limb
  magnitudes instead of cloning them, single-limb operands no longer go
  through a heap `Nat`, and `+=`/`-=` (and `+`/`-` with an owned left
  operand) update the left operand's buffer in place

### Fixed

- *(int)* `Int::addmul`/`submul` with two single-limb operands no longer
  overflow `i128` in their inline fast path (wrong results in release builds
  for products of magnitudes near `u64::MAX`)

- *(algebraic)* `neg`, `sub`, `recip`/`div` and multiplication by a negative
  rational no longer collapse the value onto a spurious root of a non-minimal
  defining polynomial sitting at the excluded lower end of the isolating
  interval (`-(√3 + √3)` read as `0`, `1/(2 + 2√3)` as `1/2`)

## [0.3.2](https://github.com/KarpelesLab/puremp/compare/v0.3.1...v0.3.2) - 2026-10-22

### Added

- *(random)* GMP-compatible bounded random integers
- *(random)* GMP-compatible Mersenne Twister seeding

### Other

- bump MSRV to Rust 1.95

### Added

- *(random)* `MersenneTwister::gmp_seeded`: GMP's `gmp_randseed` seed
  expansion for `gmp_randinit_mt`, so `Nat`/`Int::random_bits` reproduce
  `mpz_urandomb` streams bit-for-bit for the same request sizes (verified
  against libgmp; seed `5489` is the unseeded default)
- *(random)* `Nat`/`Int::random_below_gmp`: GMP's `mpz_urandomm` /
  `gmp_urandomm_ui` selection (`bit_len(N − 1)`-bit candidates, at most 80,
  then one subtraction), reproducing GMP's values and generator advancement
  with a `gmp_seeded` source

### Changed

- minimum supported Rust version raised to 1.95 (was 1.88)

## [0.3.1](https://github.com/KarpelesLab/puremp/compare/v0.3.0...v0.3.1) - 2026-10-22

### Other

- *(changelog)* file the post-0.3.0 perf notes under Unreleased
- *(nat)* single-pass digit validation and packing in parse_radix
- *(changelog)* note the division, radix conversion and multiplication speedups
- *(nat)* subtractive Karatsuba and retuned multiplication crossovers
- *(nat)* single-buffer radix output and Horner-based radix parsing
- *(nat)* 3-by-2 reciprocal schoolbook division, skip BZ for short quotients

### Other

- *(nat)* schoolbook division estimates each quotient limb with the
  Möller–Granlund 3-by-2 reciprocal (no 128-by-64 hardware/libcall divide)
  and a fused multiply-subtract with a single rare add-back; long divisors
  with short quotients stay on the `O(n·m)` schoolbook path instead of
  padding into Burnikel–Ziegler: `Nat::div_rem` is 1.6–2.7x faster below
  128 limbs, 1.25–1.4x faster in the Burnikel–Ziegler range (faster base
  case), and 3.6–4.8x faster for `(n+2)/n`-limb divisions from 256 limbs
- *(nat)* radix output appends every recursion level into one byte buffer
  and the base case divides a stack copy of the limbs in place by
  `radix^chunk` with a precomputed reciprocal and const-specialized digit
  extraction for radix 10/16: decimal `Display`/`write_radix` is 2.2–3x
  faster up to 128 limbs and 1.4–1.9x faster above
- *(nat)* radix parsing evaluates the packed `radix^chunk` limbs by in-place
  Horner (up to 512 chunks) under a shared power ladder instead of a tree of
  per-chunk `Nat`s: 1.3–2.2x faster decimal parsing
- *(nat)* radix parsing validates and packs digits in a single pass over the
  input bytes instead of collecting a `Vec<u32>` first: a further 2–4.5x on
  small decimal inputs (2–128 limbs), now 1.5–2x ahead of num-bigint there
- *(nat)* subtractive Karatsuba (`|a0 − a1|·|b0 − b1|`, so every recursive
  product is exactly half size) with the general product's crossovers
  retuned on random operands — Karatsuba from 32 limbs (was 128; squaring
  keeps 128) and Toom-3 from 640 (was 1400): `Nat::mul` is 1.15–1.7x
  faster from 32 to 1024 limbs

## [0.3.0](https://github.com/KarpelesLab/puremp/compare/v0.2.5...v0.3.0) - 2026-10-22

### Added

- *(random)* MT19937 generator and Int::random_bits
- *(int)* GMP-parity bit ops, roots, Kronecker, radix 62, byte I/O; fix to_f64 rounding
- *(int)* Jacobsthal function
- *(elliptic)* rational point search and sums of two rational cubes
- *(rational)* Egyptian fraction expansions (greedy, divisor method, shortest)
- *(elliptic)* certified rank via 2-isogeny descent
- *(int)* multiplicative order, Carmichael λ, primitive roots, inverse totient

### Fixed

- *(nat)* cap the Goldilocks NTT at its 2^32 transform-length limit

### Other

- *(int)* [**breaking**] widen pow, mul_2k, div_2k_trunc, mod_2k and bit to u64
- *(float)* binary-split Catalan and Euler–Mascheroni constants
- *(nat)* parallel twiddle chains and iterator-based inverse butterflies
- *(nat)* 3*2^k NTT lengths via a radix-3 outer stage
- *(nat)* three-prime NTT multiplication with full 64-bit limb coefficients

### Added

- *(int)* GMP-parity integer operations, differentially tested against libgmp:
  `Int::to_f64_trunc`/`Nat::to_f64_trunc` (`mpz_get_d`) and `Nat::to_f64`;
  `Int::kronecker`; two's-complement `Int::test_bit`/`set_bit`/`clear_bit`/
  `complement_bit` and `Int::not` (`!`); `count_ones`, `hamming_distance`,
  `scan0`/`scan1` on `Int` and `Nat`; `Int::div_2k_floor`/`div_2k_ceil`/
  `rem_2k_trunc`; `isqrt`/`isqrt_rem`/`root`/`root_rem` (any `u64` degree),
  `is_perfect_square` and `is_perfect_power`; `Int::binomial_int` for any
  integer `n` (`mpz_bin_ui`); `Int::magnitude_ref`/`into_magnitude`;
  big-endian and two's-complement byte import/export (`Int::{from,to}_bytes_{be,le}`,
  `Int::{from,to}_signed_bytes_{be,le}`, `Nat::{from,to}_bytes_be`)
- *(int)* `<<`/`>>` (`u64` shift, `>>` rounding toward −∞) and `&`/`|`/`^`
  operators for `Int`
- *(random)* `MersenneTwister` (MT19937 with the reference `init_genrand`/
  `init_by_array` seeding, stream-compatible with `std::mt19937` and Python's
  `random`; not with GMP's `gmp_randinit_mt`) and `Int::random_bits`
  (`mpz_urandomb`-like, next to the `mpz_urandomm`-like `random_below`)
- *(nat)* radixes up to 62 in parsing and `write_radix` (GMP's `0-9A-Za-z`
  alphabet above 36; case-insensitive up to 36); the CLI's `:base` follows

### Fixed

- *(int)* `Int::to_f64` rounds correctly (nearest, ties to even) for values of
  three or more limbs; it previously accumulated limbs with double rounding,
  e.g. `2^128 + 2^75 + 1` gave `2^128` instead of `2^128 + 2^76`
- *(int)* `Int::jacobi` no longer panics for even or non-positive `n`; it
  answers with the Kronecker extension, like `mpz_jacobi`
- *(int)* `Int::extended_gcd(0, 0)` returns `(0, 0, 0)` (was `(0, 1, 0)`)

### Changed

- **breaking** *(int)* `Int::pow`, `Int::mul_2k`, `Int::div_2k_trunc`,
  `Int::mod_2k` and `Int::bit` take a `u64` (was `u32`), matching `Nat`'s
  bit-index and shift widths
- *(int)* `Int::pow` answers bases `0`, `±1` and `±2^k` directly, so their
  exponent may be any `u64`

### Fixed

- *(nat)* the Goldilocks NTT multiply no longer picks an unsupported transform
  length: past ~4 GiB of combined operand bytes it previously chose 1-byte
  digits with a length ≥ 2^33 (the field only has 2^k-th roots of unity for
  k ≤ 32), silently producing wrong products; such sizes now fall back to Toom-4

### Other

- *(nat)* three-prime NTT multiplication (Pollard's multi-modular convolution
  with Garner CRT, lazy-reduction Montgomery butterflies, no bit-reversal pass)
  replaces the single-prime Goldilocks NTT: each transform point carries a whole
  64-bit limb instead of a 2–3-byte digit, the transform is ~5x faster, and it
  now takes over from ~800–1300 limbs — `Nat::mul`/`Nat::square` are 2–7x
  faster from 2k to 1M limbs and up to 13x on unbalanced operands; the
  transform-length limit rises from 2^32 to 2^42 points
- *(nat)* NTT transform lengths `3·2^k` as well as `2^k` (one radix-3 stage;
  the three primes have `3 | p − 1`), capping the zero-padding at a third
  instead of a half: 12–19% faster products and squares at sizes just past a
  power of two
- *(nat)* NTT twiddle tables built from 64 interleaved power chains instead of
  one latency-bound chain, and a bounds-check-free inverse butterfly loop:
  a further 6–20% on NTT-sized products and squares
- add a `mul_bench` example for large `Nat` multiplication and squaring

## [0.2.5](https://github.com/KarpelesLab/puremp/compare/v0.2.4...v0.2.5) - 2026-09-27

### Added

- *(numberfield)* add Buchmann sub-exponential class group + regulator
- *(elliptic)* SEA point counting — Elkies improvement over Schoof
- *(gnfs)* add General Number Field Sieve integer factorization
- *(numberfield)* class group and class number via Minkowski/relations/SNF
- *(numberfield)* unit group, fundamental units, roots of unity, regulator
- *(numberfield)* ring of integers, ideals, and prime factorization (phase 2)
- *(matrix)* exact integer Hermite and Smith normal forms + applications
- algebraic number fields ℚ(θ)=ℚ[x]/(T) under the numberfield feature
- *(qsieve)* block Lanczos + double-large-prime, scaling SIQS toward 60 digits
- *(elliptic)* add Schoof's point-counting algorithm over GF(p)
- *(primality)* add Atkin–Morain ECPP proving for n∓1-hard primes

### Other

- fix README Rational quick-start — new() returns Rational, not Result
- roadmap — GNFS, SEA (Elkies), Buchmann shipped; scaling/Atkin/general-degree remain
- add numberfield to the feature table (ℚ(θ), O_K, ideals, units, class group)
- *(matrix)* modulo-determinant Hermite normal form for large full-rank inputs
- roadmap — ECPP, Schoof, and scaled SIQS shipped; GNFS/SEA/wider-ECPP remain

## [0.2.4](https://github.com/KarpelesLab/puremp/compare/v0.2.3...v0.2.4) - 2026-07-08

### Other

- run BSGS + Pollard-rho discrete-log loops in the Montgomery domain
- integral (de Weger / Cohen §2.6.3) LLL — bounded-integer Gram–Schmidt, 5–21x faster
- nested Kronecker multiply for Poly<GF(pᵏ)> — 4-30x over Karatsuba
- signed rectangular-splitting for the ascending Bessel series
- product-tree factorial/binomial (up to ~64x / ~10x faster)
- rectangular-splitting exp/atanh/atan/erf series — O(√T) multiplies
- Kronecker Poly<ModInt> multiply over GF(p) (~2-27x vs Karatsuba)
- *(elliptic)* inversion-free Jacobian scalar_mul, gated to expensive-inversion fields
- O(√w) rectangular sin/cos series — up to ~9x faster at high precision
- cross-reduce Rational add/sub/mul/div (Henrici + cross-cancel)
- Montgomery-resident ModInt for odd moduli
- *(nat)* small-prime trial-division prefilter for Baillie–PSW
- *(galois)* fused GF(pᵏ) multiply with precomputed x^k…x^{2k-2} reduction table
- *(poly)* gate Newton division and Half-GCD dispatch high (base case wins)
- *(poly)* Newton fast division, Half-GCD gcd, and Kronecker multiplication
- Strassen–Winograd matrix multiply for exact rings (Int/Rational)
- subquadratic modular inverse via Half-GCD cofactor driver
- *(factor)* single large-prime variation for SIQS
- *(factor)* run Pollard rho and ECM in the Montgomery domain
- *(factor)* lower the SIQS escalation threshold from 130 to 100 bits

## [0.2.3](https://github.com/KarpelesLab/puremp/compare/v0.2.2...v0.2.3) - 2026-07-05

### Added

- *(float)* digamma/polygamma, beta, and second-kind Bessel Yₙ/Kₙ
- elliptic curves y² = x³ + a·x + b over GF(p) and ℚ
- *(complex)* add remaining elementary transcendentals to Complex<Float>
- *(matrix)* exact eigenvalues of a rational matrix (algebraic feature)
- *(matrix)* division-free determinant & charpoly over any ring (Berkowitz)

### Other

- *(float)* AGM (Brent–Salamin) ln above a 4096-bit threshold
- roadmap/feature-table updates for the new capabilities; minor cleanups

## [0.2.2](https://github.com/KarpelesLab/puremp/compare/v0.2.1...v0.2.2) - 2026-07-04

### Added

- *(poly)* Cantor–Zassenhaus factorization over finite fields GF(q)
- *(matrix)* generic linear algebra over any Field via FieldMatrix trait
- *(ring)* add Field trait (Ring + Div, with inv)
- *(ring)* generic Ring layer — Poly/Matrix over ModInt, GF(pᵏ), any ring
- add GF(pᵏ) finite field extensions (galois feature)
- *(float)* add gamma, ln_gamma and first-kind Bessel Jₙ/Iₙ
- *(factor)* self-initializing MPQS (SIQS) for balanced semiprimes
- *(primality)* certificate-based primality proving (Pocklington + BLS n^{1/3})
- *(identify)* inverse symbolic calculator + Machin-formula discovery
- *(ball)* rigorous root solving + monotone exp/ln on Ball
- *(dlog)* add Pohlig–Hellman discrete log; dispatch composite orders to it
- *(ball)* add Ball — midpoint–radius rigorous arithmetic (Arb-style)

### Other

- note FieldMatrix and FactorOverField in the generic-ring bullet
- add finite fields (GaloisField) to the intro blurb and feature table
- drop Half-GCD from roadmap (shipped, guarded)
- harden Half-GCD: always-on gcd-preservation guard + exhaustive determinism
- subquadratic Half-GCD for Nat::gcd (O(M(n)·log n))
- drop Subresultant PRS (shipped) and Sharper Newton building blocks from roadmap
- *(algebraic)* subresultant PRS for Sturm chains and polynomial GCD
- prune SIQS/gamma-Bessel/primality from the roadmap; add primality feature
- prune shipped items from the roadmap
- add Ball/p-adic to the intro blurb and dlog/padic to the feature table
- note identify/machin, Pohlig–Hellman, and Ball root-finding as shipped

## [0.2.1](https://github.com/KarpelesLab/puremp/compare/v0.2.0...v0.2.1) - 2026-07-04

### Added

- *(complex)* complete the operator set — all owned/borrowed combinations
- *(padic)* fixed-precision p-adic numbers (ℤ_p / ℚ_p)
- *(dlog)* add discrete-logarithm solving (BSGS + Pollard's rho)
- *(lattice)* add PSLQ integer-relation detection
- *(float)* add erf/erfc and Riemann zeta special functions

### Other

- promote dlog, p-adic, PSLQ, and ζ/erf from roadmap candidates to shipped
- remove accidentally-committed agent memory dir
- remove accidentally-committed agent memory dir

## [0.2.0](https://github.com/KarpelesLab/puremp/compare/v0.1.9...v0.2.0) - 2026-07-04

### Added

- *(float)* Euler–Mascheroni γ and Catalan's constant
- *(float,rational,algebraic)* rounding conveniences + exact-rational detection
- *(int,random)* number-theory helpers, RNG-free prime successors, SeedRng
- *(complex,float)* Complex<Float> support — operators + transcendentals
- multi-prime argument reduction for exp (+ restore const ln2/pi wiring)

### Other

- embed ln2/pi as precomputed constants; remove FloatContext

## [0.1.9](https://github.com/KarpelesLab/puremp/compare/v0.1.8...v0.1.9) - 2026-07-04

### Added

- quadratic sieve for balanced-semiprime factorization
- FloatContext — context-cached exp (caller-held, no global state)
- Lenstra ECM for medium-factor integer factorization
- Algebraic::from_float — recover an exact algebraic number from a float
- van Hoeij LLL recombination for polynomial factorization
- polynomial factorization over ℚ (Poly::factor, Berlekamp–Zassenhaus)
- integer-relation detection and minimal-polynomial recovery (LLL)
- LLL lattice basis reduction (lattice feature)

### Fixed

- use integer sqrt in ECM stage 2 for no_std builds
- collapse if-let in normalize_sign (clippy -D warnings)

### Other

- surface the exact-algebra capabilities in the README
- cite rectangular splitting (Γ) and Brent–McMillan B3 (γ) in the roadmap
- refine roadmap from the literature survey (verified references)
- double-word Lehmer window and O(1) window reads — gcd ~20% faster at 14k bits, ~2x at 200k
- expand future work into a roadmap (faster algorithms + new capabilities)

## [0.1.8](https://github.com/KarpelesLab/puremp/compare/v0.1.7...v0.1.8) - 2026-07-04

### Fixed

- clippy needless_range_loop in the matrix zero-pivot test

### Other

- scaled-integer atanh/atan/sin/cos series — ln ~4x, sin ~3x, atan ~3.5x faster at 1k bits
- don't intra-doc-link private ntt_worthwhile from public square docs
- retire the nth_root_floor future-work item
- Newton's method for nth_root_floor (k>2) — 10-29x faster
- fill-aware NTT dispatch, 24-bit digits and one-transform squaring
- Karatsuba multiplication for Poly<T>
- paired REDC steps and addmul_2 product in Montgomery arithmetic — modpow ~10% faster
- fraction-free Matrix<Rational> solve/inverse — solve up to ~8x
- binary splitting for ln2/atan series and integer-series exp — pi ~2.5x, exp ~2.6x faster
- fraction-free (Bareiss) Matrix<Rational> determinant
- Möller–Granlund reciprocal in divmod_small — pi ~26%, exp ~19% faster

## [0.1.7](https://github.com/KarpelesLab/puremp/compare/v0.1.6...v0.1.7) - 2026-07-04

### Fixed

- clippy clean-up for the CIOS Montgomery commit

### Other

- do not intra-doc-link the private sqrt_rem from public isqrt docs
- changelog entries for the performance work
- unit fast paths in Nat::mul, gcd and Rational::normalize — integer-valued rationals ~4x faster
- slice-recursion Karatsuba into shared out/scratch buffers
- retune Burnikel–Ziegler base case to 96 half-block limbs
- skip the discarded top-of-ladder squarings in radix I/O — ~16% faster
- fused single-pass Lehmer cofactor application — gcd ~3x faster
- second range-reduction stage in exp — ~40% faster
- Zimmermann square root with remainder — isqrt ~2.9x faster
- raise the radix-conversion base case to 10 limbs
- machine-word fast path for small gcd — small Rational ops ~4x faster
- evaluate pi and ln2 by scaled integer series — pi ~4.7x, exp ~2x faster
- fold significand trailing zeros into the exponent in Float mul/div
- retune multiplication crossovers for the addmul_2 basecase
- dedicated Montgomery squaring + bounds-check-free CIOS — modpow ~18% faster
- paired triangle rows (addmul_2) in schoolbook squaring
- addmul_2 inner loop for schoolbook multiplication — ~2.5x faster basecase
- emit 19 digits per division in the radix base case — to_string ~10% faster
- precompute NTT twiddle factors per stage — NTT ~40% faster
- CIOS Montgomery multiplication — modpow ~32% faster

### Other

- unit fast paths in Nat::mul, gcd and Rational::normalize — integer-valued rationals ~4x faster
- slice-recursion Karatsuba into shared out/scratch buffers (2 allocations per multiply)
- retune Burnikel–Ziegler base case for the addmul_2 basecase
- skip the discarded top-of-ladder squarings in radix I/O (~16% faster)
- fused single-pass Lehmer cofactor application — gcd ~3x faster
- second range-reduction stage in exp — ~40% faster
- Zimmermann square root with remainder — isqrt ~2.9x faster
- machine-word fast path for small gcd — small Rational ops ~4x faster
- evaluate pi and ln2 by scaled integer series — pi ~4.7x, exp ~2x faster
- fold significand trailing zeros into the exponent in Float mul/div (pi ~39%, exp ~35% faster)
- dedicated Montgomery squaring + bounds-check-free CIOS — modpow ~18% faster
- retune multiplication crossovers for the addmul_2 basecase
- addmul_2 inner loops for schoolbook multiplication and squaring (~2.5x faster basecase)
- emit 19 digits per division in the radix base case — to_string ~10% faster

## [0.1.6](https://github.com/KarpelesLab/puremp/compare/v0.1.5...v0.1.6) - 2026-07-04

### Other

- Nat-native Lehmer cofactor combination — gcd ~28% faster
- direct add-into-place recombination for Toom-3/Toom-4 (~10-24%)
- low-half multiply in Montgomery reduction (~12% faster modpow)
- direct add-into-place recombination in Karatsuba multiply
- retune multiplication crossovers — division ~24% faster
- division-free Goldilocks reduction + fix NTT crossover threshold
- update known-optimizations (isqrt SqrtRem and BZ padding now done)
- k-ary windowed modular exponentiation (~14% faster modpow)
- split-loop add/sub with a bulk-copy tail
- power-of-two block padding for Burnikel–Ziegler division; tune threshold
- recursive (Karatsuba) integer square root — isqrt ~8.8× faster
- add CI / crates.io / docs.rs / license badges to the README
- note isqrt SqrtRem and BZ block-padding as future optimizations
- drop redundant full-width clones in the division inner loops
- bounds-check-free schoolbook multiply/square inner loops
- route Nat::from_str through the fast parser; share to_string power ladder
- sub-quadratic base-N parsing (from_string ~29× faster)
- Add fuzz targets for Decimal and Poly
- Property-based hardening for the extended types; fix Algebraic::signum on zero
- serde + num-traits coverage for the extended numeric types
- drop the pre-1.0 status blockquote from the README
- Remove ROADMAP.md; fold provenance/design into the README
- Expose real-root finding on Poly<Rational>; share Sturm code with Algebraic

## [0.1.5](https://github.com/KarpelesLab/puremp/compare/v0.1.4...v0.1.5) - 2026-07-03

### Other

- document Quadratic and Algebraic numbers
- Algebraic numbers (2/4): general real Algebraic via Sturm + Faddeev–LeVerrier
- Algebraic numbers (1/4): Quadratic — exact field ℚ(√d)
- cover the full expanded type family and number-theory toolkit
- decimal Display, precision, and scientific {:e}/{:E}
- TryFrom for primitive integers; to_i128/to_u128; Error::Overflow
- Add Matrix<T>: generic matrices with exact linear algebra
- Add Interval: interval arithmetic with outward rounding
- Add Poly<T>: generic univariate polynomials
- continued fractions and best rational approximation
- Add num-traits bridge; Int Div/Rem, Nat/Rational operators
- Add Complex<T>: generic complex numbers
- Add Decimal: arbitrary-precision base-10 floating point
- Add ModInt: modular integers (ℤ/mℤ) with operators
- Number theory: integer factorization and random_prime
- Number theory: Jacobi/Legendre, sqrt_mod (Tonelli–Shanks), CRT
- Number theory: combinatorics (factorial/binomial/multinomial/fibonacci/lucas)

## [0.1.4](https://github.com/KarpelesLab/puremp/compare/v0.1.3...v0.1.4) - 2026-07-03

### Other

- use the n·2^-k convention (fix inverted exponent sign)

## [0.1.3](https://github.com/KarpelesLab/puremp/compare/v0.1.2...v0.1.3) - 2026-07-03

### Other

- document the extended numeric types (Dyadic/FixedFloat/InfRational)
- Add InfRational: extended rationals with ±∞ and NaN
- Add FixedFloat: fixed-precision float wrapper (mpfx-style)
- Add Dyadic: exact dyadic rationals (n·2^-k)
- pre-1.0 API review; document deferred HGCD and scratch-buffer work
- measure and tune multiplication crossover thresholds
- public Reciprocal (Möller–Granlund division by an invariant)
- adaptive-width NTT (lift the single-prime size cap)
- Toom-4 multiplication
- deterministic Baillie–PSW primality test
- Barrett reduction for even-modulus modpow

## [0.1.2](https://github.com/KarpelesLab/puremp/compare/v0.1.1...v0.1.2) - 2026-07-03

### Other

- correct-rounding verification tests for div and sqrt
- prev_prime
- shortest round-tripping decimal + fix Float::div guard sizing
- Montgomery-reduction modpow and next_prime
- modular arithmetic and primality (modpow, modinv, Miller–Rabin)
- add inverse hyperbolics (asinh/acosh/atanh)

## [0.1.1](https://github.com/KarpelesLab/puremp/compare/v0.1.0...v0.1.1) - 2026-07-03

### Other

- Update ROADMAP/README/CHANGELOG: M1–M8 complete, M9 nearly so
- NTT (FFT) multiplication for very large operands
- Burnikel–Ziegler recursive division
- Lehmer's subquadratic GCD
- Toom-3 multiplication
- dedicated squaring fast path
- sub-quadratic (divide-and-conquer) radix conversion
- expand the benchmark harness
- expand the CLI — exact rationals, functions, and radices
- C ABI over Float
- serde support (hand-written, no serde_derive)
- randomness — in-house RandomSource trait + rand_core bridge
- Float transcendentals via Ziv's strategy
- Fix clippy approx_constant in float test (use core::f64::consts::PI)
- Float special values, ternary flag, and f64/f32/rational/decimal I/O
- expand the C ABI over Rational
- M9 (partial) + docs: Sum/Product, ROADMAP/README/CHANGELOG status
- Implement M8 (core): correctly-rounded Float arithmetic
- Implement M7: Karatsuba multiplication and Knuth Algorithm D division
- Implement M6: full Rational surface
- Implement M1–M4 for Int: inline representation + full integer surface
- Re-enable float in the default feature set
- Expand ROADMAP to cover the Integer/Rational spec; make float opt-in

### Added (fast algorithms, float, and interop)

- **Fast multiplication (M7):** a schoolbook → Karatsuba → Toom-3 → NTT
  (Goldilocks-field) ladder plus a dedicated `square`, all differentially tested.
- **Fast division & GCD (M7):** Burnikel–Ziegler recursive division above 64
  limbs (over Knuth Algorithm D) and Lehmer's subquadratic GCD above 16 limbs.
- **Sub-quadratic radix conversion (M5):** divide-and-conquer base-B formatting
  (`to_string` of huge numbers is ~46× faster).
- **Float layer complete (M8):** IEEE special values (±0/±∞/NaN), the MPFR
  ternary flag (`*_ternary`), `f64`/`f32`/rational/decimal conversions, an exact
  string codec, and correctly-rounded transcendentals via Ziv's strategy
  (`pi`/`e`/`ln2`, `exp`/`ln`/`sin`/`cos`/`tan`/`atan`).
- **Interop (M9):** in-house `RandomSource` with random `Nat`/`Int` generation
  (plus an optional `rand_core` bridge), optional hand-written `serde` support,
  a C ABI over `Rational` and `Float`, `Sum`/`Product`, byte conversions
  (`from_bytes_le`/`to_bytes_le`), and a REPL that evaluates exact rationals with
  functions (`gcd`/`lcm`/`isqrt`/`fact`/…) and non-decimal literals/radices.

### Added (core surface)

- **`Int` full surface (M1–M5):** tagged `Small/Large` inline representation with
  demotion; `From` for all primitive integers; `ZERO`/`ONE`/`MINUS_ONE`;
  predicates, `signum`, `abs`; fused `addmul`/`submul`; truncated/Euclidean/
  floored division (`div_*`/`rem_*`/`div_rem_*`), `div_exact`, `divides`;
  `gcd`/`lcm`/`extended_gcd`; power-of-two ops (`mul_2k`/`div_2k_trunc`/`mod_2k`/
  `is_power_of_two`/`next`/`prev_power_of_two`/`trailing_zeros`); width-aware
  two's-complement `bitand`/`bitor`/`bitxor`/`bitnot`; `sqrt_exact`/
  `nth_root_exact`; `bit`/`limbs`/`least_significant_limb`/`from_limbs`; bounded
  conversions (`fits_*`/`to_i64`/`to_u64`/`to_f64`); `from_str_radix`/`write_radix`;
  `Hash`; value/ref/`i64` operator + `*Assign` overloads.
- **`Rational` full surface (M6):** `const ZERO`/`ONE`/`MINUS_ONE`;
  `new`/`checked_new`/`from_integer`/`power_of_two`; `From`/`FromStr` (including
  decimals like `"1.5"`); predicates + `signum`; `recip`/`abs`/`pow`; fused
  `addmul`/`submul`; `floor`/`ceil`/`trunc`/`to_integer`; integer division of
  rationals; bounded conversions; `write_decimal`; `Hash`; operators.
- **Fast algorithms (M7):** Karatsuba multiplication and Knuth Algorithm D
  division, replacing the schoolbook/bit-at-a-time cores (same public API),
  differentially tested.
- **Float core (M8):** normalized representation and correctly-rounded
  `add`/`sub`/`mul`/`div`/`sqrt` in all five rounding modes, plus `from_int`/
  `round`/`to_f64` and value-based ordering.
- Free `u_gcd`/`u64_gcd`; extensive integer/rational/float integration tests and
  a Knuth-vs-reference differential unit test.

### Changed

- `Rational::new` now panics on a zero denominator (use `checked_new` for the
  fallible form); the denominator accessor returns `&Int`.
- `Int::pow` takes a `u32` exponent (was `u64`).

## [0.1.0] - 2026-07-03

Initial release: the project scaffold and a working integer/rational core.

### Added

- Single `no_std` + `alloc` crate exposing arbitrary-precision `Nat`, `Int`,
  `Rational`, and a `Float` skeleton, plus an optional C ABI (`ffi` feature,
  `include/puremp.h`) and a `puremp` CLI calculator (`cli` feature).
- `Nat`: normalized limb representation, comparison, addition, checked
  subtraction, schoolbook multiplication, bit shifts, `bit`/`bit_len`/
  `trailing_zeros`, binary (Stein) GCD, bit-at-a-time `div_rem`, and decimal /
  hex I/O.
- `Int`: sign handling, `add`/`sub`/`mul`, `pow`, truncated `div_rem`, ordering,
  decimal I/O, and operator overloads.
- `Rational`: construction with GCD reduction, arithmetic, canonical sign, and
  ordering.
- `Float`: representation, `RoundingMode`, exact integer conversion, and exact
  `Display`. Arithmetic is not yet implemented — see `ROADMAP.md`.
- C ABI over `Int` with panic-safe opaque-handle entry points, plus a C smoke
  test (`tests/ffi_smoke.c`).
- `ROADMAP.md` documenting the design decisions, clean-room provenance, and the
  M1–M10 milestone plan.
- CI: format, clippy (`-D warnings`), tests, `no_std` builds (incl. 32-bit
  `thumbv7em-none-eabi`), MSRV 1.88, C ABI smoke test, and docs.

> **Note:** this is an early scaffold. The arithmetic is correctness-first and
> not yet tuned; sub-quadratic multiplication/division, subquadratic GCD, and
> the floating-point arithmetic layer are on the roadmap.

[Unreleased]: https://github.com/KarpelesLab/puremp/compare/v0.3.11...HEAD
[0.1.0]: https://github.com/KarpelesLab/puremp/releases/tag/v0.1.0
