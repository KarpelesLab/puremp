//! Synchronous numerical callbacks with explicit transfer of ownership.
use super::*;
use crate::numerics::{self, Estimate};
use core::ffi::c_void;

/// Receives borrowed time (or integration coordinate), optional borrowed
/// state and user data. The return value is a newly allocated Float, or
/// null to stop. Ownership of the result passes to the solver.
pub type PurempCallback =
    unsafe extern "C" fn(*const PurempFloat, *const PurempFloat, *mut c_void) -> *mut PurempFloat;

/// Numerical approximation and diagnostics. The error is an estimate.
pub struct PurempEstimate(Estimate<Float>);

operation! {
    /// Returns an independent copy, including precision and zero sign.
    fn puremp_float_clone(x:PurempFloat)->PurempFloat {Some(x.clone())}
}
operation! {
    /// The computed value.
    fn puremp_estimate_value(e:PurempEstimate)->PurempFloat {Some(e.value.clone())}
}
operation! {
    /// Estimated absolute error.
    fn puremp_estimate_error(e:PurempEstimate)->PurempFloat {Some(e.error.clone())}
}
/// Evaluations (pairs of right-hand side and Jacobian for implicit ODEs).
/// Returns zero for a null pointer.
///
/// # Safety
/// The argument must be null or a live estimate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_estimate_evaluations(e: *const PurempEstimate) -> usize {
    unsafe { e.as_ref() }.map_or(0, |e| e.0.evaluations)
}
/// Releases an estimate. Null is ignored.
///
/// # Safety
/// A non-null argument must be owned by the caller and never used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_estimate_free(e: *mut PurempEstimate) {
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) });
    }
}

/// Integrate a scalar function (method 0) or solve a scalar initial value
/// problem with Dormand–Prince (1), SDIRK2 (2) or BDF2 (3).
/// Returns a new estimate, or null on invalid input, callback failure
/// or nonconvergence. The initial value is required only for ODEs. For
/// implicit methods `jacobian` supplies the state derivative of the RHS.
///
/// # Safety
/// Every non-null handle must be live for the entire call. Callbacks may
/// only borrow their inputs during the callback. Return a fresh owned
/// float or null. Never unwind through C. Context must remain valid until
/// this call returns. No callback or handle is retained afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_solve_scalar(
    method: c_int,
    f: Option<PurempCallback>,
    jacobian: Option<PurempCallback>,
    context: *mut c_void,
    a: *const PurempFloat,
    b: *const PurempFloat,
    initial: *const PurempFloat,
    precision: u64,
    tolerance: *const PurempFloat,
    max_evaluations: usize,
) -> *mut PurempEstimate {
    catch_pointer(|| {
        let f = f?;
        let a = &unsafe { a.as_ref() }?.0;
        let b = &unsafe { b.as_ref() }?.0;
        let tol = &unsafe { tolerance.as_ref() }?.0;
        let mut failed = false;
        let mut call = |cb: PurempCallback, t: &Float, y: Option<&Float>| {
            if failed {
                return Float::nan(1);
            }
            let t = PurempFloat(t.clone());
            let state = y.cloned().map(PurempFloat);
            let ptr = unsafe {
                cb(
                    &t,
                    state.as_ref().map_or(ptr::null(), ptr::from_ref),
                    context,
                )
            };
            if ptr.is_null() {
                failed = true;
                return Float::nan(1);
            }
            let PurempFloat(v) = *unsafe { Box::from_raw(ptr) };
            if !v.is_finite() {
                failed = true;
            }
            v
        };
        let result = if method == 0 {
            numerics::integrate(|t| call(f, t, None), a, b, precision, tol, max_evaluations)
        } else {
            let y0 = &unsafe { initial.as_ref() }?.0;
            match method {
                1 => numerics::ode_dopri5(
                    |t, y| call(f, t, Some(y)),
                    a,
                    b,
                    y0,
                    precision,
                    tol,
                    max_evaluations,
                ),
                2 | 3 => {
                    let jac = jacobian?;
                    let both = |t: &Float, y: &Float| (call(f, t, Some(y)), call(jac, t, Some(y)));
                    if method == 2 {
                        numerics::ode_sdirk2(both, a, b, y0, precision, tol, max_evaluations)
                    } else {
                        numerics::ode_bdf2(both, a, b, y0, precision, tol, max_evaluations)
                    }
                }
                _ => return None,
            }
        }
        .ok()?;
        if failed {
            return None;
        }
        Some(Box::into_raw(Box::new(PurempEstimate(result))))
    })
}
