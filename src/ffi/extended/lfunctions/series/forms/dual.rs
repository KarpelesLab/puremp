//! Duals, trace-zero adjoints and real Weil polynomials.
use super::*;

operation! {
    /// Product of all nonzero parameters, with the empty product equal to one.
    fn puremp_euler_factor_determinant(f: PurempEulerFactor) -> PurempInt {
        Some(f.determinant())
    }
}
operation! {
    /// Remove an exact direct summand.
    fn puremp_euler_factor_exact_quotient(f: PurempEulerFactor, g: PurempEulerFactor) -> PurempEulerFactor {
        f.exact_quotient(g).ok()
    }
}
operation! {
    /// Scale by a rational, requiring integral output coefficients.
    fn puremp_euler_factor_scale_parameters_rational(f: PurempEulerFactor, a: PurempRat) -> PurempEulerFactor {
        f.scale_parameters_rational(a).ok()
    }
}
operation! {
    /// Scaled contragredient with parameters q/α.
    fn puremp_euler_factor_scaled_dual(f: PurempEulerFactor, q: PurempInt) -> PurempEulerFactor {
        f.scaled_dual(q).ok()
    }
}
operation! {
    /// Scaled trace-zero adjoint.
    fn puremp_euler_factor_scaled_adjoint(f: PurempEulerFactor, q: PurempInt) -> PurempEulerFactor {
        f.scaled_adjoint(q).ok()
    }
}
operation! {
    /// Monic real Weil polynomial as one ascending coefficient row.
    fn puremp_euler_factor_real_weil_polynomial(f: PurempEulerFactor, q: PurempInt) -> PurempMatrix {
        integer_row(f.real_weil_polynomial(q).ok()?.into_coeffs().into_iter())
    }
}
operation! {
    /// Recover a local factor from one monic polynomial row and a positive q.
    fn puremp_euler_factor_from_real_weil_polynomial(row: PurempMatrix, q: PurempInt) -> PurempEulerFactor {
        let h = crate::Poly::new(integers(entries(row, 513)?)?);
        EulerFactor::from_real_weil_polynomial(&h,q).ok()
    }
}

/// One if all parameters have squared modulus q, zero otherwise, or −1 on error.
///
/// # Safety
/// Each handle must be null or live and of the indicated type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_euler_factor_is_pure(
    f: *const PurempEulerFactor,
    q: *const PurempInt,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let f = &unsafe { f.as_ref() }?.0;
        let q = &unsafe { q.as_ref() }?.0;
        f.is_pure(q).ok().map(c_int::from)
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}
