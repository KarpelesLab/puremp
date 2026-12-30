//! Computation of π and exact verification of arctangent identities.

mod machin;
pub use machin::verify_machin;

pub(crate) const MAX_MACHIN_DENOMINATORS: usize = 4096;
