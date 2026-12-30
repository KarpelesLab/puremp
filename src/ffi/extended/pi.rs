//! Certified π digit strings, closest fractions and arctangent identities.

use super::*;
use crate::RationalApproximation;
use alloc::vec::Vec;

/// Decimal digits of π including the integer part, truncated to `places`.
/// Free the returned string with [`puremp_string_free`]. Null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_pi_digits(places: u32) -> *mut c_char {
    catch_pointer(|| {
        Some(
            CString::new(Float::pi_digits(places).ok()?)
                .ok()?
                .into_raw(),
        )
    })
}

/// Hexadecimal counterpart of [`puremp_float_pi_digits`].
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_pi_hex_digits(places: u32) -> *mut c_char {
    catch_pointer(|| {
        Some(
            CString::new(Float::pi_hex_digits(places).ok()?)
                .ok()?
                .into_raw(),
        )
    })
}

/// Fractional hexadecimal digits starting at zero-based `offset`.
/// Free the returned string with [`puremp_string_free`]. Null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_pi_hex_block(offset: u64, count: u32) -> *mut c_char {
    catch_pointer(|| {
        Some(
            CString::new(Float::pi_hex_block(offset, count).ok()?)
                .ok()?
                .into_raw(),
        )
    })
}

operation! {
    /// Closest fraction to π for the given positive denominator bound.
    fn puremp_best_pi(max_denominator: PurempInt) -> PurempRat {
        Rational::best_pi(max_denominator).ok()
    }
}

/// Closest fraction to the named constant, with optional bounds on the
/// constant minus that fraction. Each result is a separate owned rational.
/// A null return denotes failure. Outputs remain unchanged on failure.
///
/// # Safety
/// Non-null inputs must point to a NUL-terminated string and a live integer
/// handle respectively. Non-null outputs must be writable pointer slots
/// separate from both inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_best_rational(
    name: *const c_char,
    max_denominator: *const PurempInt,
    error_lower: *mut *mut PurempRat,
    error_upper: *mut *mut PurempRat,
) -> *mut PurempRat {
    if name.is_null() || (!error_lower.is_null() && error_lower == error_upper) {
        return ptr::null_mut();
    }
    catch_pointer(|| {
        let name = unsafe { CStr::from_ptr(name) }.to_str().ok()?;
        let max = &unsafe { max_denominator.as_ref() }?.0;
        let a = RationalApproximation::for_constant(name, max).ok()?;
        let value = Box::new(PurempRat(a.value));
        let lo = (!error_lower.is_null()).then(|| Box::new(PurempRat(a.error_lower)));
        let hi = (!error_upper.is_null()).then(|| Box::new(PurempRat(a.error_upper)));
        if let Some(lo) = lo {
            unsafe { error_lower.write(Box::into_raw(lo)) };
        }
        if let Some(hi) = hi {
            unsafe { error_upper.write(Box::into_raw(hi)) };
        }
        Some(Box::into_raw(value))
    })
}

/// Exact [Machin identity](crate::pi::verify_machin) verification.
/// Returns 1 on equality, 0 on inequality and −1 on error.
///
/// # Safety
/// Each non-null array must contain the stated number of initialized entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_verify_machin(
    denominators: *const i64,
    count: usize,
    coefficients: *const i64,
    num_coefficients: usize,
) -> c_int {
    if count > crate::pi::MAX_MACHIN_DENOMINATORS || num_coefficients != count + 1 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ns = if count == 0 {
            &[]
        } else {
            unsafe { borrow_nonempty(denominators, count) }?
        };
        let a = unsafe { borrow_nonempty(coefficients, num_coefficients) }?;
        let a = a.iter().copied().map(Int::from).collect::<Vec<_>>();
        crate::pi::verify_machin(ns, &a).ok().map(c_int::from)
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}
