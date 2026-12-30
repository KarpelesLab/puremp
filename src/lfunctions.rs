//! Exact Euler factors, Dirichlet characters and L-functions.
//!
//! Start with [`EulerFactor`] to expand an integer local factor or
//! [`dirichlet_coefficients`] to combine factors at distinct primes.
//! [`DirichletSeries`] supports exact convolution, inversion and twists.
//! [`QExpansion`] gives exact Fourier coefficients of classical modular forms.
//! [`LevelOneCuspForm`] evaluates ordinary and completed L-values at critical integers.
//! [`DirichletCharacter`] represents a full period of exact roots of
//! unity and evaluates real, complex and completed Dirichlet L-functions.
#![doc = include_str!("../docs/complex_l.md")]

mod arithmetic;
mod characters;
mod complex_l;
mod euler;
mod modular;
mod quadratic;

pub use arithmetic::*;
pub use characters::*;
pub use complex_l::*;
pub use euler::*;
pub use modular::*;
pub use quadratic::QuadraticZeta;
