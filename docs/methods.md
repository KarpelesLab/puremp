# Algebra, derivatives and numerical solvers

This guide lists Rust methods by task. For worked examples see the
[numerical cookbook](cookbook.md). For feature requirements and solver
parameters see [choosing a numerical solver](numerics.md).

## Derivatives and series

```rust
use puremp::{Dual, Rational};

let x = Dual::variable(Rational::from(3));
let y = x.pow(3) - x;
assert_eq!(y.value, Rational::from(24));
assert_eq!(y.derivative, Rational::from(26));
```

`Dual<T>` propagates a directional derivative. Nest dual numbers for higher
derivatives. With `Dual<Float>`, elementary functions include `ln`, `exp`,
`sqrt`, `sin`, `cos` and `tan`. With `alloc`, use `reverse_gradient` for
a scalar function of many inputs. `ReverseTape::pullback` computes a
weighted sum of output gradients in one backward pass.

| Task | API | Considerations |
|---|---|---|
| Compute several derivatives at once | `Taylor::variable`, `derivatives` | The coefficient of order `k` is the derivative divided by `k!`. Use equal orders for arithmetic. |
| Expand [powers and roots](series.md#rational-powers-and-real-roots) | `Taylor::pow_ratio`, `rootn`, `cbrt` | Odd reduced denominators allow negative centers. Rational centers must admit the exact root. |
| Expand a [linear ODE solution](series.md#first-order-linear-differential-equations) | `solve_linear_ode`, `solve_second_order_ode` | Order-n input series give the solution through order n + 1 or n + 2, respectively. |
| Expand an [implicit function](series.md#implicit-equations) | `solve_implicit`, `lambert_w`, `lambert_wm1` | At a simple root, supply the residual and its partial derivative. Both real Lambert W branches have dedicated methods. |
| Invert or approximate a [Taylor series](series.md) | `revert`, `pade` | Reversion requires a zero constant and invertible slope. A Padé approximant can have poles. |
| Differentiate a function of several variables | `dual::gradient`, `jacobian`, `hessian`, `hessian_vector_product`, `directional_derivatives` | Use a Hessian-vector product to avoid building the full Hessian. |
| Simplify or differentiate a polynomial | `Expr`, `derivative`, `substitute` | Products expand into named monomials with exact rational coefficients. |

## Polynomials, units and exact optimization

| Task | API | Considerations |
|---|---|---|
| Convert physical quantities | `Unit`, `Quantity`, `Dimension` | Scales are rational and multiplicative. Offset units require a separate conversion. |
| Multiply polynomials | `Poly::mul_fft` | With `fft` and `poly`, integer products are exact. Real and complex products use a requested precision. |
| Eliminate variables | `MultiPoly<T>`, `groebner_basis` | Choose `Lex`, `GrLex` or `GrevLex` and an exact coefficient field. |
| Optimize with rational constraints | `LinearProgram` or `simplex` | Variables are nonnegative. `LpResult` distinguishes an optimum, infeasibility and an unbounded ray. |

## Transforms, interpolation and filtering

| Task | API | Considerations |
|---|---|---|
| Transform [real or complex samples](fft.md) | `fft`, `ifft`, `rfft`, `irfft`, `dct`, `idct` | Reuse `FftPlan` and its workspace or `DctPlan` for repeated transforms at any length. |
| Transform [interior](fft.md#sine-coefficients-on-an-interior-grid) or [midpoint samples](fft.md#sine-coefficients-on-a-midpoint-grid) | `dst_i`, `idst_i`, `dst_ii`, `idst_ii` | Use `DstIPlan` for interior values between zero endpoints. Midpoint transforms share `DctPlan` with cosine transforms. Append `2` for matrices. |
| [Solve Poisson or heat equations](numerics.md#rectangular-grids) | `poisson2`, `Dirichlet2Plan` | Specify positive row and column spacings and supply just the interior samples. Reuse the plan for different sources, shifts or times. |
| Transform [rectangular matrices](fft.md#two-dimensional-transforms) | `fft2`, `ifft2`, `rfft2`, `irfft2`, `dct2`, `idct2` | `Fft2Plan` and `Dct2Plan` reuse `Fft2Workspace`. The real FFT stores the nonnegative frequencies along the last axis. |
| [Interpolate irregular samples](numerics.md#cubic-splines) | `CubicSpline` | Choose `pchip` to preserve monotone sections, `akima` or `makima` for local slope estimates, `periodic` for repeating data or `hermite` for known slopes. |
| [Fit one polynomial or a rational function](numerics.md#barycentric-interpolation) | `BarycentricInterpolator::polynomial`, `floater_hormann` | Evaluate values and slopes at or between nodes. Reuse weights with `set_values`. |
| [Differentiate tabulated samples](numerics.md#finite-differences) | `FiniteDifference`, `finite_difference_weights_exact` | Reuse a stencil on distinct nodes in any order, or obtain exact coefficients for rational coordinates. |
| Compare or filter signals | `convolve`, `convolve_real`, `correlate_real`, `autocorrelate_real` | Cross-correlation includes all overlapping lags. Autocorrelation returns nonnegative lags. |
| [Filter many signals with one kernel](fft.md#repeated-filtering) | `RealConvolutionPlan` | Reuse the kernel spectrum, scratch space and output storage for real convolution or correlation. |
| [Interpolate a smooth function](fft.md#chebyshev-interpolation) | `ChebyshevSeries::interpolate`, `interpolate_lobatto`, `interpolate_adaptive` | Choose interior nodes or include both endpoints. Adaptive refinement reuses earlier samples and estimates the maximum absolute error. |
| [Reuse a cosine grid](fft.md#reusing-a-grid) | `ChebyshevPlan::new`, `ChebyshevPlan::lobatto` | Transform samples, evaluate a series on the grid or obtain Fejér I and Clenshaw–Curtis integration weights. |

## Dense linear algebra

| Task | API | Considerations |
|---|---|---|
| Find a symmetric tridiagonal spectrum | `tridiagonal_eigenvalues`, `tridiagonal_eigen` | Only the two distinct diagonals are needed. Eigenvalues alone take linear storage. |
| Solve a [tridiagonal system](numerics.md#tridiagonal-systems) | `tridiagonal_lu` | Pass three bands. Reuse one factorization for the system and its transpose. |
| [Fit one or more observation vectors](svd.md) | `least_squares_matrix`, `ridge_least_squares_matrix`, `Svd::solve`, `Svd::solve_ridge` | Reuse an SVD for many observations or penalty parameters. A positive λ adds λ² ‖x‖² to the squared residual. Use `singular_values` for the spectrum alone. |
| [Solve or fit over the rationals](exact_linear_algebra.md) | `Matrix<Rational>` with `solve_affine`, `rank_factorization`, `least_squares`, `pseudoinverse` | Exact rank and minimum-norm fits, including dependent features. Enable `matrix` and `rational`. |
| Build or transpose a dense matrix | `Matrix::from_fn`, `transpose_in_place`, `into_transpose`, `into_vec` | Owned transposition keeps the entry buffer and supports elements without `Clone`. For a rectangular matrix it uses a bit per entry. |
| Decompose a real matrix | `qr`, `svd`, `symmetric_eigen` | QR and SVD return thin factors. Jacobi methods take a sweep limit and can return `Error::NoConvergence`. |
| [Estimate rank or fit a dense model](qr.md) | `pivoted_qr`, `qr_least_squares` | Reuse the factor for full-column-rank fits. Use `least_squares` for a minimum-norm solution when the matrix is rank deficient or underdetermined. |
| Analyze a nonsymmetric real matrix | `schur`, `eigenvalues`, `eigen` | With `complex`, use `eigen` for right eigenvectors or `eigenvalues` for the spectrum alone. |
| [Fit a complex model](numerics.md#complex-least-squares) | `complex_least_squares`, `complex_ridge_least_squares`, `ComplexSvd::solve_matrix` | Reuse the factors for multiple right-hand sides, rank estimates and pseudoinverses. |
| Factor a complex matrix | `complex_qr`, `complex_cholesky`, `complex_svd`, `complex_schur`, `complex_eigen` | Enable `complex` and `linalg`. Cholesky requires a Hermitian positive definite matrix. |
| Solve A x = λ B x | `generalized_symmetric_eigen`, `generalized_hermitian_eigen`, `generalized_eigen`, `complex_generalized_eigen` | The structured solvers require positive definite B. The general solvers require invertible B. For Hermitian A alone, use `hermitian_eigen`. |
| Compute a complex matrix function | `complex_matrix_exp`, `complex_matrix_log`, `complex_matrix_sqrt` | The logarithm and square root use the principal branch. Accuracy can degrade near the branch cut. |
| Compute a matrix function | `matrix_exp`, `matrix_log`, `matrix_sqrt`, `matrix_pow`, `matrix_powi` | These are numerical. The principal logarithm requires a spectrum disjoint from the nonpositive real axis. Use `matrix_powi` for integer powers. |
| Compute matrix sines and cosines | `matrix_sin_cos`, `matrix_sinh_cosh` | Use `matrix_tan` or `matrix_tanh` when the corresponding cosine is invertible. |
| Differentiate a matrix function | `matrix_frechet`, `matrix_exp_frechet`, `matrix_log_frechet`, `matrix_sqrt_frechet` | Supply a direction matrix of the same shape. |
| Solve A X + X B = C | `solve_sylvester` | A and B must be square. Uniqueness requires the spectra of A and −B to be disjoint. |
| Bound the error in A x = b | `solve_refined` | Returns rigorous residual and forward error bounds in the infinity norm for the supplied binary values. |
| Solve a dense system | `lu`, `cholesky`, `inverse` | Reuse the factor's `solve` method for multiple right-hand sides. Cholesky requires a symmetric positive definite matrix. |
| Fit linear models | `least_squares`, `pseudoinverse`, `condition_number` | The `_with_rcond` variants let you specify the relative singular value cutoff. |

## Sparse linear algebra

| Task | API | Considerations |
|---|---|---|
| Store mostly zero data | `SparseMatrix<T>`, `SparsePoly<T>` | Repeated entries are summed and zeros are discarded. |
| Solve a sparse system | `conjugate_gradient`, `bicgstab`, `gmres`, `gmres_preconditioned`, `sparse_lu` | Use conjugate gradient for symmetric positive definite systems. Try Jacobi or `ilu0` to precondition restarted GMRES. |
| Fit a sparse linear model | `lsqr`, `lsmr` | Solve a rectangular least-squares problem using products with the matrix and its transpose. |
| Multiply sparse matrices | `checked_mul`, `checked_mul_vec` | Round each output entry once. For repeated solves use `solve_matrix` on a sparse LU or Cholesky factor. |
| Refine a sparse solution | `sparse_solve_refined`, `SparseRefiner` | Reuse sparse LU factors to correct a solution and bound its residual. |
| Solve a sparse positive definite system | `sparse_cholesky`, `conjugate_gradient_preconditioned` | Reuse a Cholesky factor for repeated solves or precondition with `ichol0` or `Ssor`. |

## Optimization and nonlinear systems

| Task | API | Considerations |
|---|---|---|
| Minimize a differentiable function | `minimize_bfgs`, `minimize_lbfgs`, `minimize_bounded` | Supply a gradient. Choose L-BFGS to limit storage or bounded minimization for box constraints. |
| Minimize with an explicit Hessian | `minimize_trust_region` | Supply the objective, gradient and Hessian. |
| Minimize with smooth constraints | `minimize_constrained` | Supply equality and inequality constraints and their gradients for the augmented Lagrangian. |
| Solve nonlinear equations or fit residuals | `solve_nonlinear`, `levenberg_marquardt`, `constrained_least_squares` | Supply a Jacobian. The evaluation budget includes rejected steps. |

## Roots and isolation

| Task | API | Considerations |
|---|---|---|
| Find polynomial roots | `polynomial_roots`, `complex_roots` | Results include multiplicities. Small residuals alone cannot certify the accuracy of a root. |
| Compute with [exact real roots](algebraic.md) | `SturmSequence`, `Algebraic`, `RealRootTable` | Count, compare and round roots or determine the exact sign of another polynomial there. See also [C, Python and WebAssembly queries](sturm_bindings.md). |
| Bound real roots | `isolate_real_roots`, `isolate_float_roots` | Obtain disjoint rational intervals, midpoint error bounds and multiplicities. Float coefficients represent exact binary values. |
| Bound complex roots | `isolate_complex_roots`, `isolate_gaussian_roots` | Obtain disjoint disks with exact rational centers and radii, and root multiplicities. |
| Bound a zero of a continuous function | `Interval::bisect_root`, `Interval::newton_root` | Supply enclosing callbacks and a sign bracket. Check `CertifiedZero::unique` for a uniqueness proof. |

## Integration and differential equations

| Task | API | Considerations |
|---|---|---|
| [Integrate across jumps or infinite tails](numerics.md#adaptive-quadrature-and-scalar-search) | `integrate_piecewise` | Provide the endpoints and known breakpoints in order. All segments share one error estimate and evaluation budget. |
| Integrate repeatedly against one weight | [`GaussRule`](numerics.md#reusable-quadrature-rules) | Reuse fixed nodes and weights. Compare different orders to check accuracy. |
| Integrate or solve a system of ODEs | `integrate`, `solve_ivp`, `ode_dopri5`, `ode_dopri5_system` | Specify binary precision, absolute tolerance and an evaluation budget. Use the callback input's precision for intermediate calculations. |

`integrate` and `solve_ivp` target smooth integrands and smooth, nonstiff systems.
Their error estimates use successive approximations and include output
rounding. They can miss narrow peaks or oscillations. Split the domain at
known changes. For a certified integral, supply `integrate_certified` with
a callback enclosing **all** values on each interval. For smooth functions,
`integrate_simpson_certified` also uses a fourth-derivative enclosure
to tighten the error bound. `integrate_gauss3_certified` uses a sixth
derivative enclosure. To round a quantity computed by an interval callback,
`Float::checked_adaptive` increases working precision until the two bounds
round identically or the supplied limit is reached.

For adaptive integration of a smooth, nonstiff initial value problem,
use `ode_dopri5` for one variable or `ode_dopri5_system` for a vector.
The Dormand–Prince 5(4) pair estimates local error and adjusts the step
size. Rejected steps also consume the evaluation budget.

Use `ode_dopri5_dense` to interpolate a trajectory. `OdeTrajectory::events`
checks subdivisions for crossings and may miss tangencies. With `roots`,
`component_roots` isolates every isolated root of a stored cubic component
at a given level, including repeated roots. Its certificates cover the
interpolant and exclude integration error. For stiff problems enable
`linalg` and supply a Jacobian to `ode_sdirk2` or `ode_bdf2`. Use the
corresponding `_system` methods for vector states.

For integration with embedded error estimates or endpoint singularities,
see [Gauss–Kronrod and tanh–sinh quadrature](numerics.md#adaptive-quadrature-and-scalar-search).
The same guide covers Brent searches, Jacobian construction, sparse
Lanczos iteration and generalized Schur decomposition.

## Probability and statistics

| Task | API | Considerations |
|---|---|---|
| Summarize data in chunks | `StreamingStats`, `StreamingCovariance` | Use `push` for one observation or `merge` for a partition. |
| Estimate uncertainty | `bootstrap_interval`, `bootstrap_mean_interval` | Pass a random source for reproducible percentile intervals. |
| Summarize observations | `mean`, `variance`, `sample_variance`, `covariance`, `correlation`, `quantile` | Choose population or sample moments explicitly. |
| Find [several quantiles](stats.md#quantiles) | `quantiles`, `quantiles_with` | Share rank selection across probabilities. |
| Reuse a [sorted sample](stats.md#repeated-queries-and-robust-summaries) | `Empirical` | Invert the empirical CDF, measure tails or compute robust summaries. |
| Measure [rank association](stats.md#ranks-and-association) | `rank_data`, `spearman_correlation`, `kendall_tau_b` | Reuse `kendall_counts` to calculate tau-a, tau-b and Goodman–Kruskal gamma. |
| Evaluate probability tails | `checked_sf`, `checked_isf`, `checked_logsf` | Pass small upper-tail probabilities directly. See the [distribution table](stats.md#selecting-a-distribution) for parameter conventions. |
| Predict [binary outcomes](stats.md#multiple-predictors) | `LogisticRegression::predict_log_odds`, `predict_probabilities`, `predict_log_probabilities` | The probability pairs are in class order (zero, one). A small tail can survive even when the other probability rounds to one. |
| Fit a distribution | `fit_mle` | All 13 continuous and six count models support fitting. Some count models require known parameters. |

The 13 continuous distributions offer `checked_pdf` and `checked_logpdf`.
The five univariate count laws and `Multinomial` offer `checked_pmf` and
`checked_logpmf`. All 18 univariate laws have `checked_cdf`, `checked_sf`,
`checked_logcdf` and `checked_logsf`. Continuous laws round inverse tails
with `checked_quantile` and `checked_isf`. Discrete `quantile` and `isf`
return integer counts. The [statistics guide](stats.md) covers
rounding, fitting, hypothesis tests, regression and bootstrap intervals.
It also covers categorical and Dirichlet models, Bayesian updates,
multivariate normal data and simulated goodness-of-fit tests.

Each model supports sampling. Pass a `SeedRng` for reproducible draws.
The `stats` feature works with any `RandomSource`. Continuous models use
finite dyadic grids, so their sampled tails are finite.

[Documentation index](README.md)
