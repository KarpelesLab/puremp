//! Dedekind zeta functions of quadratic fields.
use super::*;
use crate::lfunctions::QuadraticZeta;

/// A quadratic field specified by its fundamental discriminant.
pub struct PurempQuadraticZeta(QuadraticZeta);
aggregate::release!(puremp_quadratic_zeta_free, PurempQuadraticZeta);

constructor!(
    puremp_quadratic_zeta_new(discriminant: i64) -> PurempQuadraticZeta,
    QuadraticZeta::new
);
inspect!(
    puremp_quadratic_zeta_discriminant(z: PurempQuadraticZeta) -> i64,
    0,
    z.discriminant(),
    "Signed field discriminant, or zero on error."
);

operation! {
    /// Independently owned primitive Kronecker character.
    fn puremp_quadratic_zeta_character(z: PurempQuadraticZeta) -> PurempCharacter {
        Some(z.character().clone())
    }
}
operation! {
    /// Local Euler factor at the indicated prime.
    fn puremp_quadratic_zeta_euler_factor(z: PurempQuadraticZeta; p: usize) -> PurempEulerFactor {
        z.euler_factor(p).ok()
    }
}
operation! {
    /// Number of ideals of each norm from 1 through the given bound.
    fn puremp_quadratic_zeta_coefficients(z: PurempQuadraticZeta; through: usize) -> PurempDirichletSeries {
        z.coefficients(through).ok()
    }
}
operation! {
    /// Number of nonzero integral ideals of norm at most the given bound.
    fn puremp_quadratic_zeta_summatory(z: PurempQuadraticZeta; through: u64) -> PurempInt {
        z.summatory(through).ok()
    }
}
operation! {
    /// Exact Dedekind zeta at −n.
    fn puremp_quadratic_zeta_at_nonpositive(z: PurempQuadraticZeta; n: u64) -> PurempRat {
        z.zeta_at_nonpositive(n).ok()
    }
}
