//! Vector initial value problems using column-matrix callbacks.
use super::*;
use crate::numerics::{self, Estimate};
use core::ffi::c_void;

/// Inputs are borrowed for one call. Return a newly allocated derivative
/// column or Jacobian matrix, transferring ownership, or null to abort.
pub type PurempSystemCallback = unsafe extern "C" fn(
    *const PurempFloat,
    *const PurempFMatrix,
    *mut c_void,
) -> *mut PurempFMatrix;

/// Vector solution, estimated absolute error and callback count.
pub struct PurempSystemEstimate(Estimate<Vec<Float>>);

operation! {
    /// Copy a floating matrix, for example to reuse a constant in a callback.
    fn puremp_fmatrix_clone(a:PurempFMatrix)->PurempFMatrix { Some(a.clone()) }
}
operation! {
    /// Independent column of final state values.
    fn puremp_system_estimate_value(e:PurempSystemEstimate)->PurempFMatrix {
        Some(Matrix::new(e.value.len(),1,e.value.clone()))
    }
}
operation! {
    /// Empirical maximum-component absolute error estimate.
    fn puremp_system_estimate_error(e:PurempSystemEstimate)->PurempFloat {Some(e.error.clone())}
}

/// Evaluation count. A null pointer yields zero.
///
/// # Safety
/// The pointer must be null or a live system estimate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_system_estimate_evaluations(
    e: *const PurempSystemEstimate,
) -> usize {
    unsafe { e.as_ref() }.map_or(0, |e| e.0.evaluations)
}

/// Release a system estimate.
///
/// # Safety
/// Pass null or an owned handle exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_system_estimate_free(e: *mut PurempSystemEstimate) {
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) })
    }
}

/// Solve a vector initial value problem using method 1 (DOPRI5), 2
/// (SDIRK2), or 3 (BDF2). Both state and derivative must be nonempty
/// columns. The implicit solvers require a square state Jacobian.
/// Returns null on invalid input, callback failure or nonconvergence.
///
/// # Safety
/// Non-null input handles must remain live throughout this synchronous call.
/// Callbacks must never unwind through C or retain borrowed arguments.
/// Each callback returns a fresh, owned floating matrix or null. The
/// caller must keep context valid until this function returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_solve_system(
    method: c_int,
    f: Option<PurempSystemCallback>,
    jacobian: Option<PurempSystemCallback>,
    context: *mut c_void,
    a: *const PurempFloat,
    b: *const PurempFloat,
    initial: *const PurempFMatrix,
    precision: u64,
    tolerance: *const PurempFloat,
    max_evaluations: usize,
) -> *mut PurempSystemEstimate {
    catch_pointer(|| {
        let f = f?;
        let a = &unsafe { a.as_ref() }?.0;
        let b = &unsafe { b.as_ref() }?.0;
        let state = &unsafe { initial.as_ref() }?.0;
        let tol = &unsafe { tolerance.as_ref() }?.0;
        let n = state.rows();
        if state.cols() != 1 || n == 0 {
            return None;
        }
        let y0 = state.as_slice();
        let mut failed = false;
        let mut call = |cb: PurempSystemCallback, t: &Float, y: &[Float], cols: usize| {
            if !failed {
                let time = PurempFloat(t.clone());
                let state = PurempFMatrix(Matrix::new(n, 1, y.to_vec()));
                let ptr = unsafe { cb(&time, &state, context) };
                if !ptr.is_null() {
                    let PurempFMatrix(m) = *unsafe { Box::from_raw(ptr) };
                    if m.rows() == n
                        && m.cols() == cols
                        && m.as_slice().iter().all(Float::is_finite)
                    {
                        return m;
                    }
                }
                failed = true;
            }
            Matrix::new(0, 0, Vec::new())
        };
        let result = match method {
            1 if jacobian.is_none() => numerics::ode_dopri5_system(
                |t, y| call(f, t, y, 1).as_slice().to_vec(),
                a,
                b,
                y0,
                precision,
                tol,
                max_evaluations,
            ),
            2 | 3 => {
                let jac = jacobian?;
                let pair = |t: &Float, y: &[Float]| {
                    (call(f, t, y, 1).as_slice().to_vec(), call(jac, t, y, n))
                };
                if method == 2 {
                    numerics::ode_sdirk2_system(pair, a, b, y0, precision, tol, max_evaluations)
                } else {
                    numerics::ode_bdf2_system(pair, a, b, y0, precision, tol, max_evaluations)
                }
            }
            _ => return None,
        }
        .ok()?;
        if failed {
            return None;
        }
        Some(Box::into_raw(Box::new(PurempSystemEstimate(result))))
    })
}
