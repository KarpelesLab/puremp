//! `puremp` — arbitrary-precision arithmetic written entirely in Rust, depending
//! on no foreign code.
//!
//! # Choosing a numeric type
//!
//! Enable the relevant Cargo features to include these layers. The default
//! build provides all of them. The standalone core works without `std`.
//!
#![cfg_attr(
    feature = "int",
    doc = "- [`Nat`] and [`Int`] represent unsigned and signed integers, with modular arithmetic, GCDs, factorization and combinatorics (`int`)."
)]
#![cfg_attr(
    feature = "rational",
    doc = "- [`Rational`] stores reduced fractions. [`RationalScratch`] reuses arithmetic buffers. [`InfRational`] adds infinities and NaN. [`EgyptianExpansion`] represents sums of unit fractions (`rational`)."
)]
#![cfg_attr(
    feature = "dyadic",
    doc = "- [`Dyadic`] stores exact binary fractions as an integer times a power of two (`dyadic`)."
)]
#![cfg_attr(
    feature = "float",
    doc = "- [`Float`] takes a binary precision and [`RoundingMode`]. [`FixedFloat`] fixes the precision in the type. [`Float::eval`] rounds each step of an expression. [`Float::sum`], [`Float::dot`] and [`Float::norm`] round once. [`FloatScratch`] reuses arithmetic buffers (`float`)."
)]
#![cfg_attr(
    feature = "decimal",
    doc = "- [`Decimal`] and [`DecimalContext`] provide exact decimal storage and explicit rounding for calculations (`decimal`)."
)]
#![cfg_attr(
    feature = "complex",
    doc = "- [`Complex`] works with generic components, including Gaussian integers and binary floats (`complex`)."
)]
#![cfg_attr(
    feature = "interval",
    doc = "- [`Interval`] encloses real values using outward rounding. See [`Float::checked_adaptive`] for precision selection and [`Interval::newton_root`] for certified zeros (`interval`)."
)]
#![cfg_attr(
    feature = "ball",
    doc = "- [`Ball`] stores a midpoint and a rigorous error radius (`ball`)."
)]
#![cfg_attr(
    feature = "padic",
    doc = "- [`Padic`] represents a p-adic number at finite precision (`padic`)."
)]
//!
//! # Algebra and number theory
//!
//! [`Ring`] obtains its identities from a sample element, so a generic
//! algorithm can preserve the modulus or field of the input.
//!
#![cfg_attr(
    feature = "int",
    doc = "- [`ModInt`] reduces modular integers automatically (`int`)."
)]
#![cfg_attr(
    feature = "galois",
    doc = "- [`GaloisField`] and [`GfElement`] represent finite field extensions (`galois`)."
)]
#![cfg_attr(
    feature = "poly",
    doc = "- [`Poly`] represents univariate polynomials over a ring (`poly`)."
)]
#![cfg_attr(
    feature = "matrix",
    doc = "- [`Matrix`] stores dense matrices and supports exact linear algebra (`matrix`)."
)]
#![cfg_attr(
    feature = "sparse",
    doc = "- [`SparseMatrix`] and [`SparsePoly`] store nonzero entries (`sparse`)."
)]
#![cfg_attr(
    feature = "multivariate",
    doc = "- [`MultiPoly`] supports division in several variables and [`groebner_basis`] over exact fields (`multivariate`)."
)]
#![cfg_attr(
    feature = "simplex",
    doc = "- [`LinearProgram`] solves rational linear programs (`simplex`)."
)]
#![cfg_attr(
    feature = "symbolic",
    doc = "- [`Expr`] simplifies, evaluates and differentiates polynomials in named variables (`symbolic`)."
)]
#![cfg_attr(
    feature = "algebraic",
    doc = "- [`Quadratic`] and [`Algebraic`] store exact quadratic irrationals and general real algebraic numbers (`algebraic`)."
)]
#![cfg_attr(
    feature = "elliptic",
    doc = "- [`EllipticCurve`] and [`Point`] provide the group law. [`TwoIsogenyCurve`] certifies ranks by descent. [`sum_of_two_cubes`] finds rational solutions of x³ + y³ = n (`elliptic`)."
)]
#![cfg_attr(
    feature = "numberfield",
    doc = "- [`NumberFieldEmbedding`] verifies generator images and computes relative traces and norms in number field towers (`numberfield`)."
)]
#![cfg_attr(
    feature = "lfunctions",
    doc = "- [`lfunctions`] covers Euler factors, Dirichlet series, characters, quadratic fields, modular forms and critical L-values."
)]
#![cfg_attr(
    feature = "primality",
    doc = "- [`primality`] generates and verifies primality certificates (`primality`)."
)]
//!
//! # Numerical computing
//!
//! [`Dual`] propagates forward derivatives. Nest dual numbers for higher orders.
#![cfg_attr(
    feature = "alloc",
    doc = "Use [`reverse_gradient`] for a scalar function of many variables or [`ReverseTape::pullback`] to differentiate a weighted sum of outputs."
)]
//!
#![cfg_attr(
    feature = "matrix",
    doc = "- [`dual::jacobian`] and [`dual::hessian`] differentiate functions of several variables (`matrix`)."
)]
#![cfg_attr(
    feature = "series",
    doc = "- [`Taylor`] computes truncated series, higher derivatives, [rational powers](Taylor::pow_ratio), inverse series and [Padé approximants](Pade). Expand solutions with [`Taylor::solve_implicit`], [`Taylor::solve_linear_ode`] and [`Taylor::solve_second_order_ode`] (`series`)."
)]
#![cfg_attr(
    feature = "float",
    doc = "- [`special`] covers certified special functions and probability tails. Use [`Float::checked_si_ci`] and [`Float::checked_shi_chi`] for paired integrals. See [`Float::checked_sigmoid`], [`Float::checked_log_sigmoid`], [`Float::checked_softplus`] and [`Float::checked_logit`] for logistic functions (`float`)."
)]
#![cfg_attr(
    feature = "numerics",
    doc = "- [`GaussRule`] stores reusable nodes and weights. [`integrate`], [`integrate_gauss_kronrod`], [`integrate_piecewise`], [`integrate_tanh_sinh`], [`solve_ivp`] and [`ode_dopri5_system`] return empirical error estimates. [`brent_root`] and [`minimize_brent`] work without derivatives. [`minimize_bfgs`], [`minimize_lbfgs`], [`minimize_bounded`] and [`minimize_constrained`] take gradients. [`ode_dopri5_dense`] retains an interpolant for event searches (`numerics`)."
)]
#![cfg_attr(
    feature = "numerics",
    doc = "- [`CubicSpline`] interpolates irregular samples with derivatives and integrals. [`BarycentricInterpolator`] supports polynomial and rational interpolation. [`FiniteDifference`] differentiates sampled data (`numerics`)."
)]
#![cfg_attr(
    any(feature = "linalg", feature = "numerics"),
    doc = "- [`tridiagonal_lu`] solves real tridiagonal systems and their transposes in linear time (`linalg` or `numerics`)."
)]
#![cfg_attr(
    all(feature = "numerics", feature = "linalg"),
    doc = "- [`solve_nonlinear`] solves nonlinear systems. [`levenberg_marquardt`] and [`constrained_least_squares`] fit residuals. [`minimize_trust_region`] uses a Hessian. [`ode_sdirk2_system`] and [`ode_bdf2_system`] integrate stiff systems (`numerics` and `linalg`)."
)]
#![cfg_attr(
    feature = "integral",
    doc = "- [`integrate_certified`], [`integrate_simpson_certified`] and [`integrate_gauss3_certified`] give rigorous bounds from enclosing callbacks (`integral`)."
)]
#![cfg_attr(
    feature = "roots",
    doc = "- [`polynomial_roots`] and [`complex_roots`] approximate roots. [`isolate_real_roots`], [`isolate_float_roots`] and [`isolate_complex_roots`] give exact rational bounds and multiplicities (`roots`)."
)]
#![cfg_attr(
    feature = "stats",
    doc = "- [`stats`] provides descriptive statistics and checked densities, probabilities and quantiles for continuous and discrete distributions. See [`stats::fit`] for maximum likelihood and confidence intervals, [`StreamingStats`] for running moments and [`linear_regression`] for simple regression (`stats`)."
)]
#![cfg_attr(
    feature = "units",
    doc = "- [`Quantity`] and [`Unit`] check SI dimensions and convert measurements (`units`)."
)]
#![cfg_attr(
    feature = "fft",
    doc = "- [`fft()`], [`rfft`], [`dct`], [`dst_i`] and [`dst_ii`] work at arbitrary lengths. Reuse [`FftPlan`], [`DstIPlan`] or [`DctPlan`] across calls. See [`convolve`], [`correlate_real`] and [`RealConvolutionPlan`] for filtering (`fft`)."
)]
#![cfg_attr(
    all(feature = "fft", feature = "matrix"),
    doc = "- [`fft2`], [`rfft2`], [`dct2`], [`dst_i2`] and [`dst_ii2`] transform matrices. [`Fft2Plan`], [`DstI2Plan`] and [`Dct2Plan`] share [`Fft2Workspace`] for repeated transforms (`fft` and `matrix`)."
)]
#![cfg_attr(
    all(feature = "fft", feature = "numerics", feature = "matrix"),
    doc = "- [`poisson2`] solves a five-point Poisson equation. [`Dirichlet2Plan`] reuses a rectangular grid for shifted systems and heat flow (`fft`, `numerics` and `matrix`)."
)]
#![cfg_attr(
    all(feature = "fft", feature = "numerics"),
    doc = "- [`ChebyshevSeries`] supports fixed and [adaptive interpolation](ChebyshevSeries::interpolate_adaptive), differentiation and integration. Reuse [`ChebyshevPlan`] for grid evaluation or quadrature (`fft` and `numerics`)."
)]
#![cfg_attr(
    feature = "linalg",
    doc = "- [`lu`], [`cholesky`], [`qr`], [`svd`], [`schur`] and [`symmetric_eigen`] decompose real matrices. [`pivoted_qr`] estimates rank and [`qr_least_squares`] fits full-column-rank systems. [`tridiagonal_eigenvalues`] uses linear storage for symmetric tridiagonal input. [`singular_values`] skips the vectors. Use [`least_squares`] or [`ridge_least_squares`] for one fit. Reuse [`Svd`] for [repeated fits](Svd::solve), the [pseudoinverse](Svd::pseudoinverse) or the [condition number](Svd::condition_number). [`solve_refined`] bounds the residual and solution error. See also [`solve_sylvester`], [`matrix_sqrt`] and [`matrix_pow`] (`linalg`)."
)]
#![cfg_attr(
    all(feature = "linalg", feature = "complex"),
    doc = "- [`eigen`] finds complex right eigenvectors of real matrices. [`complex_qr`], [`complex_cholesky`], [`complex_schur`] and [`complex_svd`] factor complex matrices. Use [`complex_singular_values`] for the spectrum alone or [`ComplexSvd::solve`] for repeated fits. See also [`hermitian_eigen`], [`generalized_eigen`], [`complex_matrix_exp`], [`complex_matrix_log`] and [`complex_matrix_sqrt`] (`linalg` and `complex`)."
)]
#![cfg_attr(
    all(feature = "sparse", feature = "float"),
    doc = "- [`conjugate_gradient`], [`bicgstab`], [`gmres`], [`sparse_lu`] and [`sparse_cholesky`] solve sparse systems. Use [`ichol0`] or [`Ssor`] with [`conjugate_gradient_preconditioned`]. [`lsqr`] and [`lsmr`] solve sparse least squares (`sparse` and `float`)."
)]
//!
//! # Controlling work
//!
#![cfg_attr(
    feature = "int",
    doc = "[`Limits`] bounds inputs for selected operations. [`ArithmeticScratch`] reuses temporary buffers. [`ModContext`] caches reduction data for a fixed modulus. The `parallel` feature adds scoped worker limits and explicit parallel operations."
)]
#![cfg_attr(
    feature = "parallel",
    doc = "Use [`parallel::with_threads`] to set the maximum number of threads for a call. For example, `parallel::with_threads(4, || Int::factorial_parallel(100_000))` includes the caller in its four-thread budget. [`parallel::map`] preserves input order."
)]
#![cfg_attr(
    feature = "wire",
    doc = "[`Wire`] encodes typed, versioned binary messages with bounded decoding (`wire`)."
)]
//!
//! The `ffi` feature exposes a C ABI for the header in `include/puremp.h`
//! and the Python package under `python/`. The `cli` feature builds the
//! standalone `puremp` calculator.
//!
//! This is a clean-room implementation: it is MIT-licensed and its algorithms
//! are drawn from the open literature (Knuth; Brent & Zimmermann's *Modern
//! Computer Arithmetic*; the HAC), never from GMP/MPFR source. See the README's
//! "Design & provenance" section for the algorithm references.
//!
//! # Example
//!
//! ```
//! # #[cfg(feature = "int")] {
//! use puremp::Int;
//!
//! // Arbitrary-precision integers.
//! let big = Int::from(2).pow(128);
//! assert_eq!(big.to_string(), "340282366920938463463374607431768211456");
//! assert_eq!(Int::from(1071).gcd(&Int::from(462)).to_string(), "21");
//! assert_eq!(Int::from(2).modpow(&Int::from(10), &Int::from(1000)).to_string(), "24");
//!
//! # #[cfg(feature = "rational")] {
//! // Exact rationals, always in lowest terms.
//! use puremp::Rational;
//! let third = Rational::new(Int::from(1), Int::from(3));
//! let sum = &(&third + &third) + &third;
//! assert_eq!(sum.to_string(), "1");
//! # }
//! # }
//! ```
//!
//! # `no_std`
//!
//! The crate is `#![no_std]` at its core. Arbitrary-precision types are
//! heap-backed, so they need the `alloc` crate; the `alloc` feature (implied by
//! every type layer) pulls it in. The `std` feature (enabled by default) adds
//! system I/O and enables optional threaded operations. Error types implement
//! `core::error::Error`. Build with `--no-default-features` for a bare
//! `no_std` target.
//!
//! # SIMD (nightly only)
//!
//! The opt-in `simd` feature switches the internal `f64` vector kernels used by
//! the floating-point lattice code to `core::simd`. It requires a **nightly**
//! toolchain (`portable_simd`) and is excluded from the stable feature set;
//! without it the same kernels use portable scalar code. Floating-point
//! reductions may differ in the last bits between the two back ends; all
//! lattice results are re-verified exactly, so this never affects outputs.

#![no_std]
#![cfg_attr(feature = "simd", feature(portable_simd))]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod error;

#[cfg(feature = "parallel")]
pub mod parallel;

pub mod ring;

pub mod dual;
pub use dual::Dual;
#[cfg(feature = "alloc")]
pub use dual::{Reverse, ReverseTape, reverse_gradient};

#[cfg(feature = "numerics")]
pub mod numerics;
#[cfg(feature = "numerics")]
pub use numerics::{
    BarycentricInterpolator, ConstrainedResult, Constraint, CubicSpline, Estimate, EventDirection,
    FiniteDifference, GaussRule, NumericalError, OdeEvent, OdeTrajectory, OptimizationResult,
    brent_root, finite_difference_weights_exact, integrate, integrate_gauss_kronrod,
    integrate_piecewise, integrate_tanh_sinh, minimize_bfgs, minimize_bounded, minimize_brent,
    minimize_constrained, minimize_lbfgs, ode_dopri5, ode_dopri5_dense, ode_dopri5_system,
    solve_ivp,
};
#[cfg(all(feature = "numerics", feature = "fft"))]
pub use numerics::{ChebyshevPlan, ChebyshevSeries};
#[cfg(all(feature = "numerics", feature = "fft", feature = "matrix"))]
pub use numerics::{Dirichlet2Plan, poisson2};
#[cfg(all(feature = "numerics", feature = "linalg"))]
pub use numerics::{
    NonlinearSolution, automatic_jacobian, constrained_least_squares, finite_difference_jacobian,
    levenberg_marquardt, minimize_trust_region, ode_bdf2, ode_bdf2_system, ode_sdirk2,
    ode_sdirk2_system, solve_nonlinear,
};
#[cfg(all(feature = "numerics", feature = "linalg", feature = "parallel"))]
pub use numerics::{automatic_jacobian_parallel, finite_difference_jacobian_parallel};
#[cfg(all(feature = "numerics", feature = "parallel"))]
pub use numerics::{
    integrate_gauss_kronrod_parallel, integrate_piecewise_parallel, integrate_tanh_sinh_parallel,
};
#[cfg(feature = "int")]
mod checked;
#[cfg(feature = "int")]
pub mod limits;
#[cfg(feature = "int")]
pub use limits::Limits;
#[cfg(feature = "int")]
pub mod performance;
#[cfg(feature = "int")]
pub use performance::{ArithmeticScratch, ModContext, Thresholds};
#[cfg(feature = "sparse")]
pub mod sparse;
#[cfg(all(feature = "sparse", feature = "linalg", feature = "parallel"))]
pub use sparse::lanczos_parallel;
#[cfg(all(feature = "sparse", feature = "float"))]
pub use sparse::{
    IterativeSolution, Jacobi, SparseCholesky, SparseLeastSquares, SparseLu, SparseRefinedSolution,
    SparseRefiner, Ssor, bicgstab, conjugate_gradient, conjugate_gradient_preconditioned, gmres,
    gmres_preconditioned, ichol0, ilu0, lsmr, lsqr, sparse_cholesky, sparse_lu,
    sparse_solve_refined,
};
#[cfg(all(feature = "sparse", feature = "linalg"))]
pub use sparse::{LanczosSolution, lanczos};
#[cfg(feature = "sparse")]
pub use sparse::{SparseMatrix, SparsePoly};
#[cfg(feature = "multivariate")]
pub mod multivariate;
#[cfg(feature = "multivariate")]
pub use multivariate::{MonomialOrder, MultiPoly, groebner_basis};
#[cfg(feature = "simplex")]
pub mod simplex;
#[cfg(feature = "simplex")]
pub use simplex::{LinearProgram, LpResult, Relation, simplex};

#[cfg(feature = "fft")]
pub mod fft;
#[cfg(all(feature = "fft", feature = "matrix"))]
pub use fft::{
    Dct2Plan, DstI2Plan, Fft2Plan, Fft2Workspace, dct2, dst_i2, dst_ii2, fft2, idct2, idst_i2,
    idst_ii2, ifft2, irfft2, rfft2,
};
#[cfg(feature = "fft")]
pub use fft::{
    DctPlan, DstIPlan, FftPlan, FftWorkspace, FourierResampler, RealConvolutionPlan,
    RealFilterStream, SignalWorkspace, analytic_signal, autocorrelate, autocorrelate_real,
    convolve, convolve_real, correlate, correlate_real, dct, dst_i, dst_ii, fft, hilbert_transform,
    idct, idst_i, idst_ii, ifft, irfft, resample_real, rfft,
};
#[cfg(all(feature = "fft", feature = "parallel"))]
pub use fft::{
    analytic_signal_parallel, autocorrelate_parallel, autocorrelate_real_parallel,
    convolve_parallel, convolve_real_parallel, correlate_parallel, correlate_real_parallel,
    dct_parallel, dst_i_parallel, dst_ii_parallel, fft_parallel, hilbert_transform_parallel,
    idct_parallel, idst_i_parallel, idst_ii_parallel, ifft_parallel, irfft_parallel,
    resample_real_parallel, rfft_parallel,
};
#[cfg(all(feature = "fft", feature = "matrix", feature = "parallel"))]
pub use fft::{
    dct2_parallel, dst_i2_parallel, dst_ii2_parallel, fft2_parallel, idct2_parallel,
    idst_i2_parallel, idst_ii2_parallel, ifft2_parallel, irfft2_parallel, rfft2_parallel,
};

#[cfg(feature = "units")]
pub mod units;
#[cfg(feature = "units")]
pub use units::{Dimension, Quantity, Unit};

#[cfg(feature = "symbolic")]
pub mod symbolic;
#[cfg(feature = "symbolic")]
pub use symbolic::Expr;

#[cfg(any(feature = "series", feature = "lfunctions"))]
mod pade;

#[cfg(feature = "series")]
pub mod series;
#[cfg(feature = "series")]
pub use series::{Pade, Taylor, TaylorCoefficient};

#[cfg(feature = "lfunctions")]
pub mod lfunctions;

#[cfg(feature = "linalg")]
pub mod linalg;
#[cfg(any(feature = "numerics", feature = "linalg"))]
mod tridiagonal;
#[cfg(all(feature = "linalg", feature = "parallel", feature = "complex"))]
pub use linalg::eigen_parallel;
#[cfg(feature = "linalg")]
pub use linalg::{
    Cholesky, Lu, PivotedQr, Qr, RefinedSolution, Schur, Svd, SymmetricEigen, cholesky,
    condition_number, condition_number_with_rcond, generalized_symmetric_eigen, inverse,
    least_squares, least_squares_matrix, least_squares_with_rcond, lu, matrix_cos, matrix_cosh,
    matrix_exp, matrix_exp_frechet, matrix_frechet, matrix_log, matrix_log_frechet, matrix_pow,
    matrix_powi, matrix_sin, matrix_sin_cos, matrix_sinh, matrix_sinh_cosh, matrix_sqrt,
    matrix_sqrt_frechet, matrix_tan, matrix_tanh, pivoted_qr, pseudoinverse,
    pseudoinverse_with_rcond, qr, qr_least_squares, ridge_least_squares,
    ridge_least_squares_matrix, schur, singular_values, solve_refined, solve_sylvester, svd,
    symmetric_eigen, tridiagonal_eigen, tridiagonal_eigenvalues,
};
#[cfg(all(feature = "linalg", feature = "parallel"))]
pub use linalg::{
    cholesky_parallel, inverse_parallel, lu_parallel, pivoted_qr_parallel, qr_parallel,
    singular_values_parallel, svd_parallel, symmetric_eigen_parallel,
};
#[cfg(any(feature = "numerics", feature = "linalg"))]
pub use tridiagonal::{TridiagonalLu, tridiagonal_lu};

#[cfg(all(feature = "linalg", feature = "complex"))]
pub use linalg::{
    ComplexCholesky, ComplexQr, ComplexSchur, ComplexSvd, Eigen, GeneralizedSchur, HermitianEigen,
    complex_cholesky, complex_condition_number, complex_condition_number_with_rcond, complex_eigen,
    complex_eigenvalues, complex_generalized_eigen, complex_generalized_schur,
    complex_least_squares, complex_least_squares_matrix, complex_least_squares_with_rcond,
    complex_matrix_exp, complex_matrix_log, complex_matrix_sqrt, complex_pseudoinverse,
    complex_pseudoinverse_with_rcond, complex_qr, complex_ridge_least_squares,
    complex_ridge_least_squares_matrix, complex_schur, complex_singular_values, complex_svd, eigen,
    eigenvalues, generalized_eigen, generalized_hermitian_eigen, generalized_schur,
    hermitian_eigen,
};
#[cfg(feature = "roots")]
pub mod roots;
#[cfg(feature = "roots")]
pub use roots::{
    CertifiedComplexRoot, CertifiedRoot, complex_roots, isolate_complex_roots, isolate_float_roots,
    isolate_float_roots_in, isolate_gaussian_roots, isolate_real_roots, isolate_real_roots_in,
    polynomial_roots,
};

#[cfg(feature = "stats")]
pub mod stats;
#[cfg(feature = "stats")]
pub use stats::{
    Alternative, Beta, Binomial, Categorical, Cauchy, ChiSquared, ConfidenceInterval, Dirichlet,
    Empirical, Exponential, FisherF, Gamma, Geometric, GoodnessOfFit, Hypergeometric,
    KendallCounts, LinearRegression, LogNormal, Logistic, Multinomial, NegativeBinomial, Normal,
    Pareto, Poisson, QuantileMethod, StreamingCovariance, StreamingStats, StudentT, TestResult,
    TieMethod, Uniform, Weibull, anderson_darling_test, binomial_proportion_interval,
    bootstrap_interval, bootstrap_mean_interval, checked_quantile, checked_quantiles,
    chi_square_test, correlation, covariance, exponential_rate_interval, kendall_counts,
    kendall_tau_b, kolmogorov_smirnov_test, linear_regression, mean, median, normal_mean_interval,
    one_sample_t_test, poisson_rate_interval, quantile, quantile_with, quantiles, quantiles_with,
    rank_data, sample_covariance, sample_std_dev, sample_variance, spearman_correlation, std_dev,
    variance, welch_t_test,
};
#[cfg(all(feature = "stats", feature = "linalg"))]
pub use stats::{
    LogisticRegression, MultipleLinearRegression, MultivariateNormal, logistic_regression,
    multiple_linear_regression,
};
#[cfg(all(feature = "stats", feature = "parallel"))]
pub use stats::{
    anderson_darling_test_parallel, bootstrap_interval_parallel, bootstrap_mean_interval_parallel,
    correlation_parallel, covariance_parallel, kolmogorov_smirnov_test_parallel,
    linear_regression_parallel, mean_parallel, sample_covariance_parallel, sample_std_dev_parallel,
    sample_variance_parallel, std_dev_parallel, variance_parallel,
};
#[cfg(all(feature = "stats", feature = "linalg", feature = "parallel"))]
pub use stats::{logistic_regression_parallel, multiple_linear_regression_parallel};

#[cfg(feature = "integral")]
pub mod integral;
#[cfg(feature = "integral")]
pub use integral::{
    CertifiedIntegral, integrate_certified, integrate_gauss3_certified, integrate_simpson_certified,
};

#[cfg(feature = "wire")]
pub mod wire;
#[cfg(feature = "wire")]
pub use wire::Wire;

mod simd_kernels;

#[cfg(feature = "int")]
mod limb;

#[cfg(feature = "int")]
mod binary;
#[cfg(feature = "int")]
pub mod int;
#[cfg(feature = "int")]
mod int_bits;
#[cfg(feature = "int")]
mod int_jacobsthal;
#[cfg(feature = "int")]
mod int_multiplicative;
#[cfg(feature = "int")]
mod int_roots;
#[cfg(feature = "int")]
mod modpow_sec;
#[cfg(feature = "int")]
mod mont;
#[cfg(feature = "int")]
pub mod nat;
#[cfg(feature = "int")]
mod radix_converter;

#[cfg(feature = "int")]
pub mod random;

#[cfg(feature = "int")]
mod ecm;

#[cfg(feature = "int")]
mod qsieve;

#[cfg(feature = "num-traits")]
mod num_traits_impls;

#[cfg(feature = "rational")]
pub mod rational;
#[cfg(feature = "rational")]
#[path = "float/certified/two_over_pi.rs"]
mod two_over_pi;

#[cfg(feature = "rational")]
pub mod inf_rational;

#[cfg(feature = "rational")]
pub mod egyptian;

#[cfg(feature = "int")]
pub mod mod_int;

#[cfg(feature = "dyadic")]
pub mod dyadic;

#[cfg(feature = "padic")]
pub mod padic;

#[cfg(feature = "decimal")]
pub mod decimal;

#[cfg(feature = "complex")]
pub mod complex;

#[cfg(feature = "galois")]
pub mod galois;

#[cfg(feature = "poly")]
pub mod poly;

#[cfg(feature = "matrix")]
pub mod matrix;

#[cfg(all(feature = "poly", feature = "rational"))]
mod poly_factor;

#[cfg(all(feature = "poly", feature = "int"))]
mod poly_finite_field;

#[cfg(feature = "lattice")]
pub mod lattice;

#[cfg(feature = "identify")]
pub mod identify;

#[cfg(feature = "dlog")]
pub mod dlog;

#[cfg(feature = "primality")]
pub mod primality;

#[cfg(feature = "primality")]
mod ecpp;

#[cfg(feature = "algebraic")]
pub mod quadratic;

#[cfg(feature = "algebraic")]
pub mod algebraic;

#[cfg(feature = "elliptic")]
mod modular_poly;

#[cfg(feature = "elliptic")]
pub mod elliptic;

#[cfg(feature = "elliptic")]
pub mod elliptic_descent;

#[cfg(feature = "elliptic")]
pub mod cubes;

#[cfg(feature = "numberfield")]
pub mod numberfield;

#[cfg(feature = "numberfield")]
pub mod numberfield_ideal;

#[cfg(feature = "gnfs")]
pub mod gnfs;

#[cfg(feature = "numberfield")]
pub mod numberfield_class;
#[cfg(feature = "numberfield")]
pub mod numberfield_units;

#[cfg(feature = "float")]
pub mod float;
#[cfg(feature = "float")]
mod float_consts;
#[cfg(feature = "float")]
mod float_mp;
#[cfg(feature = "float")]
mod float_mp_consts;
#[cfg(feature = "float")]
pub mod pi;
#[cfg(feature = "float")]
pub mod special;

#[cfg(feature = "float")]
pub mod fixed_float;

#[cfg(feature = "interval")]
pub mod interval;

#[cfg(feature = "ball")]
pub mod ball;

#[cfg(feature = "ball")]
pub mod ball_solve;

#[cfg(feature = "ffi")]
pub mod ffi;

#[cfg(feature = "serde")]
mod serde_impls;

pub use error::{Error, Result};

pub use ring::{Field, Ring};

#[cfg(feature = "int")]
pub use ring::FiniteField;

#[cfg(all(feature = "poly", feature = "int"))]
pub use poly_finite_field::FactorOverField;

#[cfg(feature = "int")]
pub use int::{Int, Sign};
#[cfg(feature = "int")]
pub use nat::{Nat, Reciprocal, u_gcd, u64_gcd};
#[cfg(feature = "int")]
pub use radix_converter::RadixConverter;
#[cfg(feature = "int")]
pub use random::{MersenneTwister, RandomSource, SeedRng};

#[cfg(feature = "rational")]
pub use egyptian::{EgyptianExpansion, ShortestEgyptian};
#[cfg(feature = "rational")]
pub use inf_rational::InfRational;
#[cfg(feature = "rational")]
pub use rational::{Rational, RationalScratch};

#[cfg(feature = "int")]
pub use mod_int::ModInt;

#[cfg(feature = "dyadic")]
pub use dyadic::Dyadic;

#[cfg(feature = "padic")]
pub use padic::Padic;

#[cfg(feature = "decimal")]
pub use decimal::{Decimal, DecimalContext, DecimalStatus, Rounding};

#[cfg(feature = "complex")]
pub use complex::Complex;

#[cfg(feature = "galois")]
pub use galois::{GaloisField, GfElement};

#[cfg(feature = "poly")]
pub use poly::Poly;
#[cfg(all(feature = "poly", feature = "float"))]
pub use poly::RealRootTable;
#[cfg(all(feature = "poly", feature = "rational"))]
pub use poly::SturmSequence;

#[cfg(feature = "matrix")]
pub use matrix::{FieldMatrix, Matrix, RingMatrix};

#[cfg(feature = "lattice")]
pub use lattice::{lll_reduce, lll_reduce_delta};

#[cfg(feature = "identify")]
pub use identify::{Identification, identify, identify_with, machin_like};

#[cfg(feature = "dlog")]
pub use dlog::{bsgs, discrete_log, pohlig_hellman, pollard_rho};

#[cfg(feature = "primality")]
pub use primality::{Primality, PrimalityCertificate, prove_prime};

#[cfg(feature = "algebraic")]
pub use algebraic::Algebraic;
#[cfg(feature = "algebraic")]
pub use quadratic::Quadratic;

#[cfg(feature = "elliptic")]
pub use cubes::sum_of_two_cubes;
#[cfg(feature = "elliptic")]
pub use elliptic::{EllipticCurve, Point};
#[cfg(feature = "elliptic")]
pub use elliptic_descent::{RankCertificate, RankMethod, TwoIsogenyCurve};

#[cfg(feature = "numberfield")]
pub use numberfield::{NumberField, NumberFieldElement, NumberFieldEmbedding};

#[cfg(feature = "numberfield")]
pub use numberfield_ideal::{Ideal, Order, PrimeIdeal};

#[cfg(feature = "numberfield")]
pub use numberfield_class::ClassGroup;
#[cfg(feature = "numberfield")]
pub use numberfield_units::UnitGroup;

#[cfg(feature = "float")]
pub use fixed_float::FixedFloat;
#[cfg(all(feature = "float", feature = "matrix"))]
pub use float::{AttentionMask, AttentionPlan, MxMatrix, MxPacking};
#[cfg(feature = "float")]
pub use float::{
    Float, FloatFormat, FloatOverflow, FloatScratch, MxBlock, RationalApproximation, RealFunction,
    RoundingMode,
};

#[cfg(feature = "ball")]
pub use ball::Ball;
#[cfg(feature = "ball")]
pub use ball_solve::bisect_root;
#[cfg(feature = "interval")]
pub use interval::{CertifiedZero, Interval};

/// The crate version string (`CARGO_PKG_VERSION`), exposed for the C ABI and CLI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
