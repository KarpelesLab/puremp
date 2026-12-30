//! Exact Euler factors, Dirichlet characters and L-functions.
//!
//! Start with [`EulerFactor`] to expand an integer local factor or
//! [`dirichlet_coefficients`] to combine factors at distinct primes.
//! [`DirichletCharacter`] represents a full period of exact roots of
//! unity and evaluates real, complex and completed Dirichlet L-functions.
#![doc = include_str!("../docs/complex_l.md")]

mod characters;
mod complex_l;
mod euler;

pub use characters::*;
pub use complex_l::*;
pub use euler::*;
