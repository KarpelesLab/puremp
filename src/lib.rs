//! `puremp` — arbitrary-precision arithmetic written entirely in Rust, depending
//! on no foreign code.
//!
//! It provides a family of numeric types, built bottom-up:
//!
//! 1. **Integers** — unsigned [`Nat`] and signed [`Int`], the workhorse layer
//!    that carries the hard limb-level algorithms (multiplication, division,
//!    GCD, modular arithmetic, …). Enabled by the `int` feature.
//! 2. **Rationals** — [`Rational`], exact `p/q` fractions kept in lowest terms;
//!    plus [`InfRational`], the same extended with `±∞`/`NaN`, and Egyptian-fraction
//!    expansions ([`EgyptianExpansion`]). `rational` feature.
//! 3. **Dyadics** — [`Dyadic`], exact `n·2^-k` binary fractions. `dyadic` feature.
//! 4. **Floats** — [`Float`], binary floating-point with a caller-chosen
//!    precision and directed [`RoundingMode`], aiming at MPFR-class correct
//!    rounding, plus [`FixedFloat`], a fixed-precision wrapper with operators.
//!    `float` feature.
//! 5. **Decimals** — [`Decimal`], exact base-10 floating point (Python
//!    `Decimal`-style), with directed rounding and a [`DecimalContext`] for
//!    repeated calculations. The `decimal` feature enables both.
//!
//! Built on top of these are several *derived* structures, each generic or
//! specialised as noted:
//!
//! - [`ModInt`] — modular integers `ℤ/mℤ` with automatic reduction (`int`).
//! - [`Complex`] — generic complex numbers / Gaussian integers (`complex`).
//! - [`GaloisField`] / [`GfElement`] — finite field extensions `GF(pᵏ)`
//!   (`galois`).
//! - [`Poly`] — generic univariate polynomials (`poly`).
//! - [`Matrix`] — dense matrices with exact determinant/inverse/solve
//!   (`matrix`).
//!
//! - [`Dual`] — forward-mode automatic differentiation, with nested dual
//!   numbers for higher derivatives.
//! - [`SparsePoly`] and [`SparseMatrix`] store nonzero entries (`sparse`).
//!   With `float`, [`conjugate_gradient`] and [`bicgstab`] solve sparse systems.
//! - [`MultiPoly`] supports polynomial division in several variables and
//!   [`groebner_basis`] over exact fields (`multivariate`).
//! - [`LinearProgram`] solves linear programs over the rationals (`simplex`).
//! - [`integrate`] and [`solve_ivp`] use arbitrary-precision [`Float`] values
//!   and report empirical error estimates (`numerics`).
//! - [`minimize_bfgs`] uses a gradient to minimize an objective (`numerics`).
//!   [`solve_nonlinear`] uses a Jacobian to solve a system of equations
//!   (`numerics` and `linalg`).
//! - [`integrate_certified`] and [`integrate_simpson_certified`] return
//!   bounds when their callbacks enclose the function and, for Simpson's
//!   rule, its fourth derivative (`integral`).
//! - [`polynomial_roots`] and [`complex_roots`] approximate all complex
//!   roots of a polynomial, counting multiplicities (`roots`).
//!   [`isolate_real_roots`] and [`isolate_float_roots`] enclose the real
//!   roots with exact rational bounds.
//! - [`special`] covers probability tails and inverse error functions (`float`).
//! - [`stats`] provides descriptive statistics and the [`Normal`],
//!   [`Exponential`] and [`Uniform`] distributions.
//! - [`Taylor`] computes truncated series and higher derivatives (`series`).
//! - [`Expr`] simplifies, evaluates and differentiates exact polynomials
//!   in named variables (`symbolic`).
//! - [`Quantity`] and [`Unit`] support conversions and check SI dimensions
//!   (`units`).
//! - [`fft()`], [`ifft`] and [`convolve`] operate on arbitrary-length
//!   sequences of complex floating-point values. Reuse an [`FftPlan`]
//!   with an [`FftWorkspace`] for repeated transforms (`fft`).
//! - [`lu`], [`cholesky`], [`qr`], [`svd`] and [`symmetric_eigen`] decompose real matrices
//!   at a requested binary precision. [`least_squares`], [`pseudoinverse`]
//!   and [`condition_number`] use the singular values (`linalg`).
//! - [`Wire`] encodes typed, versioned binary messages and supports
//!   decoding with [`Limits`] (`wire`).
//!
//! The generic [`Poly`]/[`Matrix`] containers work over any [`Ring`], an
//! abstraction whose zero/one are taken relative to a sample element so that
//! context-carrying rings ([`ModInt`], [`GfElement`]) can supply identities in
//! their own modulus/field.
//!
//! - [`Interval`] — outward-rounded interval arithmetic (`interval`).
//! - [`Ball`] — midpoint–radius (mid-rad) rigorous arithmetic, Arb-style (`ball`).
//! - [`Padic`] — fixed-precision `p`-adic numbers in `ℚ_p` (`padic`).
//! - [`Quadratic`] / [`Algebraic`] — exact quadratic irrationals `ℚ(√d)` and
//!   general real algebraic numbers (`algebraic`).
//! - [`EllipticCurve`] / [`Point`] — elliptic curves `y² = x³ + a·x + b` over
//!   `GF(p)` or `ℚ`, with the chord-and-tangent group law (`elliptic`).
//! - [`TwoIsogenyCurve`] — certified Mordell–Weil ranks over `ℚ` for curves
//!   with a rational 2-torsion point, by 2-isogeny descent (`elliptic`).
//! - [`sum_of_two_cubes`] — rational solutions of `x³ + y³ = n` by a sieved
//!   search on the 3-isogeny descent coverings, plus a general rational point
//!   search on elliptic curves ([`cubes`], `elliptic`).
//!
//! `Int`/`Rational` also carry a number-theory toolkit (factorization,
//! `sqrt_mod`, Jacobi/Legendre, CRT, `random_prime`, combinatorics,
//! continued-fraction approximation), certificate-based primality *proving*
//! ([`primality`], the `primality` feature), and an optional `num-traits` bridge
//! slots the types into generic numeric code.
//!
//! # Controlling work
//!
//! [`Limits`] bounds input bytes, magnitudes and precision for selected
//! operations. Use the `checked_*` methods to handle domain errors separately.
//! [`ArithmeticScratch`] reuses temporary buffers and [`ModContext`] caches
//! reduction data for repeated arithmetic with one modulus. The `parallel`
//! feature adds explicit parallel multiplication and factorization.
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

pub mod ring;

pub mod dual;
pub use dual::Dual;

#[cfg(feature = "numerics")]
pub mod numerics;
#[cfg(feature = "numerics")]
pub use numerics::{
    Estimate, NumericalError, OptimizationResult, integrate, minimize_bfgs, minimize_bounded,
    minimize_lbfgs, solve_ivp,
};
#[cfg(all(feature = "numerics", feature = "linalg"))]
pub use numerics::{NonlinearSolution, levenberg_marquardt, solve_nonlinear};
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
#[cfg(all(feature = "sparse", feature = "float"))]
pub use sparse::{IterativeSolution, bicgstab, conjugate_gradient};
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
#[cfg(feature = "fft")]
pub use fft::{FftPlan, FftWorkspace, convolve, convolve_real, fft, ifft};

#[cfg(feature = "units")]
pub mod units;
#[cfg(feature = "units")]
pub use units::{Dimension, Quantity, Unit};

#[cfg(feature = "symbolic")]
pub mod symbolic;
#[cfg(feature = "symbolic")]
pub use symbolic::Expr;

#[cfg(feature = "series")]
pub mod series;
#[cfg(feature = "series")]
pub use series::{Taylor, TaylorCoefficient};

#[cfg(feature = "linalg")]
pub mod linalg;
#[cfg(feature = "linalg")]
pub use linalg::{
    Cholesky, Lu, Qr, Svd, SymmetricEigen, cholesky, condition_number, condition_number_with_rcond,
    least_squares, least_squares_with_rcond, lu, pseudoinverse, pseudoinverse_with_rcond, qr, svd,
    symmetric_eigen,
};

#[cfg(feature = "roots")]
pub mod roots;
#[cfg(feature = "roots")]
pub use roots::{
    CertifiedRoot, complex_roots, isolate_float_roots, isolate_real_roots, polynomial_roots,
};

#[cfg(feature = "stats")]
pub mod stats;
#[cfg(feature = "stats")]
pub use stats::{
    ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform, correlation, covariance, mean,
    median, quantile, sample_covariance, sample_std_dev, sample_variance, std_dev, variance,
};

#[cfg(feature = "integral")]
pub mod integral;
#[cfg(feature = "integral")]
pub use integral::{CertifiedIntegral, integrate_certified, integrate_simpson_certified};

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
pub use rational::Rational;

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
#[cfg(feature = "float")]
pub use float::{Float, RoundingMode};

#[cfg(feature = "ball")]
pub use ball::Ball;
#[cfg(feature = "ball")]
pub use ball_solve::bisect_root;
#[cfg(feature = "interval")]
pub use interval::Interval;

/// The crate version string (`CARGO_PKG_VERSION`), exposed for the C ABI and CLI.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
