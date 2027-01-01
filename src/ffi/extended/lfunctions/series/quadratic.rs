//! Dedekind zeta functions of quadratic fields.
use super::*;
use crate::lfunctions::{QuadraticIdealPlan, QuadraticZeta};

/// A quadratic field specified by its fundamental discriminant.
pub struct PurempQuadraticZeta(QuadraticZeta);
aggregate::release!(puremp_quadratic_zeta_free, PurempQuadraticZeta);

evaluate!(puremp_quadratic_zeta_laurent(z: PurempQuadraticZeta; n: usize) -> PurempFMatrix,
    QuadraticZeta::checked_laurent);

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
    /// A local parameter retaining ramified characters.
    fn puremp_quadratic_zeta_weil_deligne(z: PurempQuadraticZeta; p: usize) -> PurempWeilDeligne {
        z.weil_deligne(p).ok()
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
/// Number of integral ideals of one norm given its prime powers.
/// Returns an independently owned integer or null on error.
///
/// # Safety
/// A non-null zeta handle must be live. Each non-null array must
/// contain count readable u64 entries for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_quadratic_zeta_coefficient_from_prime_powers(
    z: *const PurempQuadraticZeta,
    primes: *const u64,
    exponents: *const u64,
    count: usize,
) -> *mut PurempInt {
    catch_pointer(|| {
        if count > 1 << 20 {
            return None;
        }
        let z = &unsafe { z.as_ref() }?.0;
        let mut factors = Vec::new();
        if count != 0 {
            let primes = unsafe { borrow_nonempty(primes, count) }?;
            let exponents = unsafe { borrow_nonempty(exponents, count) }?;
            factors.try_reserve_exact(count).ok()?;
            factors.extend(primes.iter().copied().zip(exponents.iter().copied()));
        }
        z.coefficient_from_prime_powers(&factors)
            .ok()
            .map(to_handle)
    })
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

/// Shared character sums for quadratic ideal counts.
pub struct PurempQuadraticIdealPlan(QuadraticIdealPlan);
aggregate::release!(puremp_quadratic_ideal_plan_free, PurempQuadraticIdealPlan);
operation! {
    /// Prepare independently owned prefixes through the inclusive bound.
    fn puremp_quadratic_ideal_plan_new(z: PurempQuadraticZeta; through: u64) -> PurempQuadraticIdealPlan {
        QuadraticIdealPlan::new(z, through).ok()
    }
}
inspect!(
    puremp_quadratic_ideal_plan_discriminant(p: PurempQuadraticIdealPlan) -> i64,
    0,
    p.discriminant(),
    "Signed field discriminant, or zero on error."
);
inspect!(
    puremp_quadratic_ideal_plan_through(p: PurempQuadraticIdealPlan) -> u64,
    u64::MAX,
    p.through(),
    "Largest supported endpoint, or UINT64_MAX on error."
);
operation! {
    /// Count nonzero integral ideals of norm at most n.
    fn puremp_quadratic_ideal_plan_summatory(p: PurempQuadraticIdealPlan; n: u64) -> PurempInt {
        p.summatory(n).ok()
    }
}

evaluate!(
    puremp_quadratic_zeta_residue(z: PurempQuadraticZeta) -> PurempFloat,
    QuadraticZeta::checked_residue
);
evaluate!(
    puremp_quadratic_zeta_finite_part(z: PurempQuadraticZeta) -> PurempFloat,
    QuadraticZeta::checked_finite_part
);
evaluate!(
    puremp_quadratic_zeta_euler_kronecker(z: PurempQuadraticZeta) -> PurempFloat,
    QuadraticZeta::checked_euler_kronecker
);
evaluate!(
    puremp_quadratic_zeta_value(z: PurempQuadraticZeta, s: PurempFloat) -> PurempFloat,
    QuadraticZeta::checked_zeta
);
evaluate!(
    puremp_quadratic_zeta_derivative(z: PurempQuadraticZeta, s: PurempFloat) -> PurempFloat,
    QuadraticZeta::checked_zeta_derivative
);
evaluate!(
    puremp_quadratic_zeta_complex_value(z: PurempQuadraticZeta, s: PurempComplex) -> PurempComplex,
    QuadraticZeta::checked_complex_zeta
);
evaluate!(
    puremp_quadratic_zeta_complex_derivative(
        z: PurempQuadraticZeta,
        s: PurempComplex,
    ) -> PurempComplex,
    QuadraticZeta::checked_complex_zeta_derivative
);
evaluate!(
    puremp_quadratic_zeta_completed(z: PurempQuadraticZeta, s: PurempComplex) -> PurempComplex,
    QuadraticZeta::checked_completed_zeta
);
evaluate!(
    puremp_quadratic_zeta_completed_derivative(
        z: PurempQuadraticZeta,
        s: PurempComplex,
    ) -> PurempComplex,
    QuadraticZeta::checked_completed_zeta_derivative
);
evaluate!(
    puremp_quadratic_zeta_xi(z: PurempQuadraticZeta, s: PurempComplex) -> PurempComplex,
    QuadraticZeta::checked_xi
);
evaluate!(
    puremp_quadratic_zeta_xi_derivative(z: PurempQuadraticZeta, s: PurempComplex) -> PurempComplex,
    QuadraticZeta::checked_xi_derivative
);

operation! {
    /// Rational inertia and Frobenius of the quadratic zeta function.
    fn puremp_quadratic_zeta_matrix_weil_deligne(z:PurempQuadraticZeta; p:usize)->PurempMatrixWeilDeligne{
        z.matrix_weil_deligne(p).ok()
    }
}
