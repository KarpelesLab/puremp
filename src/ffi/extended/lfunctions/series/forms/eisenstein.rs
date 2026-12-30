//! Exact Eisenstein series with two primitive real characters.
use super::*;
use crate::lfunctions::EisensteinSeries;

/// Eisenstein series normalized by a(1) = 1.
pub struct PurempEisensteinSeries(EisensteinSeries);
aggregate::release!(puremp_eisenstein_series_free, PurempEisensteinSeries);

operation! {
    /// Construct Eₖ(first,second) from two borrowed primitive real characters.
    fn puremp_eisenstein_series_new(first: PurempCharacter, second: PurempCharacter; weight: u32) -> PurempEisensteinSeries {
        EisensteinSeries::new(weight, first, second).ok()
    }
}
inspect!(
    puremp_eisenstein_series_weight(f: PurempEisensteinSeries) -> u32,
    0,
    f.weight(),
    "Weight, or zero on error."
);
inspect!(
    puremp_eisenstein_series_level(f: PurempEisensteinSeries) -> u64,
    0,
    f.level(),
    "Product of the conductors, or zero on error."
);
inspect!(
    puremp_eisenstein_series_is_quasimodular(f: PurempEisensteinSeries) -> c_int,
    -1,
    f.is_quasimodular().into(),
    "One for the weight-two level-one exception, zero otherwise, −1 on error."
);
operation! {
    /// Copy the character evaluated at n/d.
    fn puremp_eisenstein_series_first_character(f: PurempEisensteinSeries) -> PurempCharacter {
        Some(f.first_character().clone())
    }
}
operation! {
    /// Copy the character evaluated at d.
    fn puremp_eisenstein_series_second_character(f: PurempEisensteinSeries) -> PurempCharacter {
        Some(f.second_character().clone())
    }
}
operation! {
    /// Constant coefficient at infinity.
    fn puremp_eisenstein_series_constant_term(f: PurempEisensteinSeries) -> PurempRat {
        f.constant_term().ok()
    }
}
operation! {
    /// One coefficient, including the constant term at n = 0.
    fn puremp_eisenstein_series_coefficient(f: PurempEisensteinSeries; n: usize) -> PurempRat {
        f.coefficient(n).ok()
    }
}
operation! {
    /// Positive integral coefficients through the indicated index.
    fn puremp_eisenstein_series_coefficients(f: PurempEisensteinSeries; through: usize) -> PurempDirichletSeries {
        f.coefficients(through).ok()
    }
}
operation! {
    /// Rational q-expansion including the constant term.
    fn puremp_eisenstein_series_q_expansion(f: PurempEisensteinSeries; through: usize) -> PurempQExpansion {
        f.q_expansion(through).ok()
    }
}
operation! {
    /// Local Euler factor at p, including primes dividing the level.
    fn puremp_eisenstein_series_euler_factor(f: PurempEisensteinSeries; p: usize) -> PurempEulerFactor {
        f.euler_factor(p).ok()
    }
}
