//! Pole subtraction, critical-line evaluations and certified zero counts.
use super::*;
use crate::lfunctions::{DirichletHardyPlan, zeta_zero_count};

pub(super) fn complex_columns(values: Vec<C>) -> Option<Matrix<Float>> {
    let n = values.len();
    let mut data = Vec::new();
    data.try_reserve_exact(2 * n).ok()?;
    let mut imag = Vec::new();
    imag.try_reserve_exact(n).ok()?;
    for z in values {
        let z = aggregate::complex(z)?;
        data.push(z.re);
        imag.push(z.im);
    }
    data.extend(imag);
    Matrix::try_new(2, n, data)
}

operation! {
    /// Primitive character of the local component at p.
    fn puremp_character_local_component(c: PurempCharacter; p: usize) -> PurempCharacter {
        c.local_component(p).ok()
    }
}
operation! {
    /// Exact residue at s = 1.
    fn puremp_character_l_residue(c: PurempCharacter) -> PurempRat { Some(c.l_residue()) }
}
evaluate!(
    puremp_character_l_finite_part(c: PurempCharacter) -> PurempFloat,
    DirichletCharacter::checked_l_finite_part
);
evaluate!(
    puremp_character_complex_l_finite_part(c: PurempCharacter) -> PurempComplex,
    DirichletCharacter::checked_complex_l_finite_part
);
evaluate!(
    puremp_character_euler_kronecker(c: PurempCharacter) -> PurempFloat,
    DirichletCharacter::checked_euler_kronecker
);
evaluate!(puremp_character_l_laurent(c: PurempCharacter; n: usize) -> PurempFMatrix,
    DirichletCharacter::checked_l_laurent);
operation! {
    /// Regular coefficients at one, with real and imaginary rows.
    fn puremp_character_complex_l_laurent(
        c: PurempCharacter; n: usize, precision: u64, rounding: c_int
    ) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        complex_columns(c.checked_complex_l_laurent(n, precision, mode).ok()?)
    }
}
evaluate!(
    puremp_character_l_regularized(c: PurempCharacter, s: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_l_regularized
);
evaluate!(
    puremp_character_complex_l_regularized(c: PurempCharacter, s: PurempComplex) -> PurempComplex,
    DirichletCharacter::checked_complex_l_regularized
);
evaluate!(
    puremp_character_l_regularized_derivative(c: PurempCharacter, s: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_l_regularized_derivative
);
evaluate!(
    puremp_character_complex_l_regularized_derivative(
        c: PurempCharacter,
        s: PurempComplex,
    ) -> PurempComplex,
    DirichletCharacter::checked_complex_l_regularized_derivative
);

operation! {
    /// Continuous phase of the rotated completed L-function.
    fn puremp_character_theta(c: PurempCharacter, t: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        let mode = checked_mode(precision, rounding)?;
        DirichletHardyPlan::new(c, precision).ok()?.checked_theta(t, mode).ok()
    }
}
operation! {
    /// Height derivative of the phase.
    fn puremp_character_theta_derivative(c: PurempCharacter, t: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        let mode = checked_mode(precision, rounding)?;
        DirichletHardyPlan::new(c, precision).ok()?.checked_theta_derivative(t, mode).ok()
    }
}
evaluate!(
    puremp_character_hardy_z(c: PurempCharacter, t: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_hardy_z
);
evaluate!(
    puremp_character_hardy_z_derivative(c: PurempCharacter, t: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_hardy_z_derivative
);
operation! {
    /// One row containing Z and its height derivative.
    fn puremp_character_hardy_z_and_derivative(c: PurempCharacter, t: PurempFloat; precision: u64, rounding: c_int) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        let (z, dz) = c.checked_hardy_z_and_derivative(t, precision, mode).ok()?;
        float_row(alloc::vec![z, dz])
    }
}
operation! {
    /// One row containing classical Hardy Z and its height derivative.
    fn puremp_float_hardy_z_and_derivative(t: PurempFloat; precision: u64, rounding: c_int) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        let (z, dz) = t.checked_hardy_z_and_derivative(precision, mode).ok()?;
        float_row(alloc::vec![z, dz])
    }
}
operation! {
    /// Range enclosure of Hardy Z.
    fn puremp_character_hardy_z_interval(c: PurempCharacter, t: PurempInterval) -> PurempInterval {
        aggregate::interval(c.checked_hardy_z_interval(t).ok()?)
    }
}
operation! {
    /// Range enclosure of the derivative of Hardy Z.
    fn puremp_character_hardy_z_derivative_interval(c: PurempCharacter, t: PurempInterval) -> PurempInterval {
        aggregate::interval(c.checked_hardy_z_derivative_interval(t).ok()?)
    }
}

/// Refine a sign-changing bracket. On failure return null and leave
/// the optional output locations untouched.
///
/// # Safety
/// All non-null handles must be live and of the indicated type. Non-null
/// output locations must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_character_hardy_z_zero(
    c: *const PurempCharacter,
    t: *const PurempInterval,
    tolerance: *const PurempFloat,
    budget: usize,
    unique: *mut c_int,
    evaluations: *mut usize,
) -> *mut PurempInterval {
    catch_pointer(|| {
        let c = &unsafe { c.as_ref() }?.0;
        let t = &unsafe { t.as_ref() }?.0;
        let tolerance = &unsafe { tolerance.as_ref() }?.0;
        let zero = c.hardy_z_zero(t, tolerance, budget).ok()?;
        unsafe { aggregate::zero_handle(zero, unique, evaluations) }
    })
}
operation! {
    /// All isolated critical-line zeros in the height window, in increasing order.
    fn puremp_character_hardy_z_zeros(
        c: PurempCharacter, t: PurempInterval, tolerance: PurempFloat; budget: usize
    ) -> PurempIntervalList {
        c.hardy_z_zeros(t, tolerance, budget).ok()
    }
}

inspect!(
    puremp_float_zeta_zero_count(t: PurempFloat, budget) -> usize,
    usize::MAX,
    zeta_zero_count(t, budget).ok()?,
    "Number of nontrivial zeta zeros with positive imaginary part through t, SIZE_MAX on error."
);

/// Count zeros throughout the critical strip between the two heights,
/// with multiplicity. Returns SIZE_MAX on error.
///
/// # Safety
/// Each handle must be null or a live handle of the indicated type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_character_critical_strip_zero_count(
    c: *const PurempCharacter,
    t: *const PurempInterval,
    budget: usize,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let c = &unsafe { c.as_ref() }?.0;
        let t = &unsafe { t.as_ref() }?.0;
        c.critical_strip_zero_count(t, budget).ok()
    }))
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}
