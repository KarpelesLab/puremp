//! Exact Euler factors, Dirichlet characters and L-functions.
//!
//! Start with [`EulerFactor`] to expand an integer local factor or
//! [`dirichlet_coefficients`] to combine factors at distinct primes.
//! [`DirichletSeries`] supports exact convolution, inversion and twists.
//! It evaluates finite polynomials and, with `interval`, encloses infinite
//! series under an explicit coefficient bound.
//! [`QuadraticZeta`] counts ideals and evaluates Dedekind zeta functions.
//! [`QExpansion`] gives exact Fourier coefficients of classical modular forms.
//! [`LevelOneCuspForm`] evaluates ordinary and completed L-values at critical integers.
//! [`HeckePeriodRelations`] expresses critical periods by Hecke translates.
//! [`DirichletCharacter`] represents a full period of exact roots of
//! unity and evaluates real, complex and completed Dirichlet L-functions.
#![doc = include_str!("../docs/complex_l.md")]

mod arithmetic;
mod characters;
mod complex_l;
mod euler;
#[cfg(feature = "interval")]
mod explicit;
mod mangoldt;
mod modular;
mod quadratic;

pub use arithmetic::*;
pub use characters::*;
pub use complex_l::*;
pub use euler::*;
#[cfg(feature = "interval")]
pub use explicit::*;
pub use mangoldt::*;
pub use modular::*;
pub use quadratic::{QuadraticIdealPlan, QuadraticZeta};
