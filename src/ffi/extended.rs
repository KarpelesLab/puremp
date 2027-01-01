//! Additional operations and decimal handles.
use super::*;
use crate::{Decimal, Rounding};

/// Opaque handle for an exact decimal coefficient and scale.
pub struct PurempDecimal(Decimal);

fn checked_mode(precision: u64, code: c_int) -> Option<RoundingMode> {
    if precision == 0 || precision >= 1 << 30 || !(0..=4).contains(&code) {
        return None;
    }
    Some(rounding_from_c(code))
}

fn decimal_rounding(code: c_int) -> Option<Rounding> {
    Some(match code {
        0 => Rounding::HalfEven,
        1 => Rounding::Down,
        2 => Rounding::Ceiling,
        3 => Rounding::Floor,
        4 => Rounding::Up,
        5 => Rounding::HalfUp,
        6 => Rounding::HalfDown,
        _ => return None,
    })
}

// SAFETY: Non-null data points to len initialized items, valid for the
// duration of the call.
unsafe fn borrow_nonempty<'a, T>(data: *const T, len: usize) -> Option<&'a [T]> {
    if data.is_null() || len == 0 || len > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(data, len) })
}

// Safety: the non-null array holds len readable pointers. Each entry
// must be null or a live handle for the duration of the borrow.
unsafe fn handle_refs<'a, H: 'a, T>(
    ptr: *const *const H,
    len: usize,
    value: fn(&H) -> &T,
) -> Option<alloc::vec::Vec<&'a T>> {
    let mut refs = alloc::vec::Vec::new();
    if len != 0 {
        if ptr.is_null() || len > isize::MAX as usize / size_of::<*const H>() {
            return None;
        }
        refs.try_reserve_exact(len).ok()?;
        // SAFETY: The caller guarantees array validity and handle lifetimes.
        for &handle in unsafe { core::slice::from_raw_parts(ptr, len) } {
            refs.push(value(unsafe { handle.as_ref() }?));
        }
    }
    Some(refs)
}

// Each entry point validates nulls before borrowing the handles. The closure
// computes an Option so nulls, arithmetic errors and unwinds share one exit.
macro_rules! operation {
    ($(#[$doc:meta])* fn $name:ident($($a:ident : $t:ident),+ $(; $($p:ident : $pt:ty),+)?) -> $out:ident $body:block) => {
        $(#[$doc])*
        ///
        /// Returns a new allocation on success, or `NULL` on error.
        ///
        /// # Safety
        /// Each handle must be `NULL` or a live handle of the indicated type.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($a: *const $t),+ $(, $($p: $pt),+)?) -> *mut $out {
            catch_pointer(|| {
                $(let $a = &unsafe { $a.as_ref() }?.0;)+
                let result = $body?;
                Some(Box::into_raw(Box::new($out(result))))
            })
        }
    };
}

operation! {
    /// Integer division toward zero. A zero divisor gives an error.
    fn puremp_int_div(a: PurempInt, b: PurempInt) -> PurempInt { a.checked_div(b).ok() }
}
operation! {
    /// Remainder with the dividend's sign. A zero divisor gives an error.
    fn puremp_int_rem(a: PurempInt, b: PurempInt) -> PurempInt { a.checked_rem(b).ok() }
}
operation! {
    /// Nonnegative greatest common divisor.
    fn puremp_int_gcd(a: PurempInt, b: PurempInt) -> PurempInt { Some(a.gcd(b)) }
}
operation! {
    /// Floor square root of a nonnegative integer.
    fn puremp_int_isqrt(a: PurempInt) -> PurempInt { a.checked_isqrt().ok() }
}
operation! {
    /// Modular power with nonnegative exponent and nonzero modulus.
    fn puremp_int_modpow(a: PurempInt, e: PurempInt, m: PurempInt) -> PurempInt {
        a.checked_modpow(e, m).ok()
    }
}

/// Converts a finite binary64 value to a new rational exactly. Returns `NULL`
/// for infinities or NaNs.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_rat_from_double(x: f64) -> *mut PurempRat {
    catch_pointer(|| Rational::from_f64(x).map(rat_handle))
}

/// Rounds a rational to binary64, ties to even. Returns NaN on error.
///
/// # Safety
/// `a` must be `NULL` or a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_rat_to_double(a: *const PurempRat) -> f64 {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe { a.as_ref() }.map(|r| r.0.to_f64())
    }))
    .ok()
    .flatten()
    .unwrap_or(f64::NAN)
}

operation! {
    /// The signed numerator of a reduced fraction.
    fn puremp_rat_numerator(a: PurempRat) -> PurempInt { Some(a.numerator().clone()) }
}
operation! {
    /// The positive denominator of a reduced fraction.
    fn puremp_rat_denominator(a: PurempRat) -> PurempInt { Some(a.denominator().clone()) }
}
operation! {
    /// Greatest integer no larger than the fraction.
    fn puremp_rat_floor(a: PurempRat) -> PurempInt { Some(a.floor()) }
}
operation! {
    /// Least integer no smaller than the fraction.
    fn puremp_rat_ceil(a: PurempRat) -> PurempInt { Some(a.ceil()) }
}
operation! {
    /// Truncation toward zero.
    fn puremp_rat_trunc(a: PurempRat) -> PurempInt { Some(a.trunc()) }
}
operation! {
    /// Round to the nearest integer with ties to even.
    fn puremp_rat_round(a: PurempRat) -> PurempInt { Some(a.round()) }
}
operation! {
    /// Exact square of a reduced fraction.
    fn puremp_rat_square(a: PurempRat) -> PurempRat { Some(a.square()) }
}
operation! {
    /// Exact reciprocal of a nonzero fraction.
    fn puremp_rat_recip(a: PurempRat) -> PurempRat { a.checked_recip().ok() }
}
operation! {
    /// Exact signed power. Each input and result component must fit in
    /// `u32::MAX` bits. Zero to a negative power is undefined.
    fn puremp_rat_pow(a: PurempRat; exponent: i32) -> PurempRat {
        crate::Limits::new(0, u64::from(u32::MAX), 0).pow_rational(a, exponent).ok()
    }
}

operation! {
    /// Rounds an exact fraction directly to the requested precision.
    fn puremp_float_from_rat(a: PurempRat; precision: u64, rounding: c_int) -> PurempFloat {
        if precision > MAX_PRECISION { return None; }
        Some(Float::from_rational(a, precision, rounding_from_c(rounding)))
    }
}

/// Returns the binary precision in bits, or zero on a null pointer.
///
/// # Safety
/// `a` must be `NULL` or a live float handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_precision(a: *const PurempFloat) -> u64 {
    unsafe { a.as_ref() }.map_or(0, |x| x.0.precision())
}

// Match the Rust convenience methods' certification budget. The checked
// kernels report nonfinite inputs and ln(x <= 0) as domain errors. In these
// cases only, use the scalar method to preserve the IEEE special result.
fn elementary(
    x: &Float,
    precision: u64,
    rounding: c_int,
    checked: fn(&Float, u64, RoundingMode, u64) -> crate::Result<Float>,
    scalar: fn(&Float, u64, RoundingMode) -> Float,
) -> Option<Float> {
    if precision > MAX_PRECISION {
        return None;
    }
    let mode = rounding_from_c(rounding);
    match checked(x, precision, mode, precision + 65_536) {
        Err(crate::Error::Domain) => Some(scalar(x, precision, mode)),
        result => result.ok(),
    }
}

operation! {
    /// Natural logarithm.
    fn puremp_float_ln(a: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        elementary(a, precision, rounding, Float::checked_ln_with_limit, Float::ln)
    }
}
operation! {
    /// Natural exponential.
    fn puremp_float_exp(a: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        elementary(a, precision, rounding, Float::checked_exp_with_limit, Float::exp)
    }
}
operation! {
    /// Sine in radians.
    fn puremp_float_sin(a: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        elementary(a, precision, rounding, Float::checked_sin_with_limit, Float::sin)
    }
}
operation! {
    /// Cosine in radians.
    fn puremp_float_cos(a: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        elementary(a, precision, rounding, Float::checked_cos_with_limit, Float::cos)
    }
}
operation! {
    /// Tangent in radians.
    fn puremp_float_tan(a: PurempFloat; precision: u64, rounding: c_int) -> PurempFloat {
        elementary(a, precision, rounding, Float::checked_tan_with_limit, Float::tan)
    }
}

/// Evaluates the real arithmetic expression with [`Float::eval`], rounding
/// each literal and operation. Returns a new handle or `NULL` on error.
///
/// # Safety
/// `expression` must be `NULL` or point to a NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_eval(
    expression: *const c_char,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    if expression.is_null() || !(0..=4).contains(&rounding) {
        return ptr::null_mut();
    }
    catch_pointer(|| {
        let text = unsafe { CStr::from_ptr(expression) }.to_str().ok()?;
        Float::eval(text, precision, rounding_from_c(rounding))
            .ok()
            .map(flt_handle)
    })
}

/// Parses an exact float string, including its precision. Returns `NULL` on error.
///
/// # Safety
/// `s` must be `NULL` or point to a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_from_exact_string(s: *const c_char) -> *mut PurempFloat {
    if s.is_null() {
        return ptr::null_mut();
    }
    catch_pointer(|| {
        let text = unsafe { CStr::from_ptr(s) }.to_str().ok()?;
        crate::Limits::new(usize::MAX, u64::MAX, MAX_PRECISION)
            .parse_float(text)
            .ok()
            .map(flt_handle)
    })
}

/// Parses a decimal (including scientific notation). Returns `NULL` on error.
///
/// # Safety
/// `s` must be `NULL` or point to a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_decimal_from_str(s: *const c_char) -> *mut PurempDecimal {
    if s.is_null() {
        return ptr::null_mut();
    }
    catch_pointer(|| {
        let text = unsafe { CStr::from_ptr(s) }.to_str().ok()?;
        Some(Box::into_raw(Box::new(PurempDecimal(text.parse().ok()?))))
    })
}

/// Releases one decimal handle.
///
/// # Safety
/// `a` must be `NULL` or a live decimal allocated by this library. All borrows
/// of it must have ended. A freed handle must never be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_decimal_free(a: *mut PurempDecimal) {
    if !a.is_null() {
        drop(unsafe { Box::from_raw(a) });
    }
}

macro_rules! format_handle {
    ($name:ident, $t:ty, $method:ident) => {
        #[doc = concat!("Formats via `", stringify!($method), "`. Free the string with [`puremp_string_free`].")]
        ///
        /// # Safety
        /// `a` must be `NULL` or a live handle of the indicated type.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const $t) -> *mut c_char {
            catch_pointer(|| {
                let value = &unsafe { a.as_ref() }?.0;
                CString::new(value.$method()).ok().map(CString::into_raw)
            })
        }
    };
}

format_handle!(puremp_float_to_exact_string, PurempFloat, to_exact_string);
format_handle!(
    puremp_float_to_shortest_string,
    PurempFloat,
    to_shortest_string
);
format_handle!(
    puremp_decimal_to_scientific_string,
    PurempDecimal,
    to_scientific_string
);

/// Formats in plain decimal notation, retaining trailing fractional zeros.
/// Returns `NULL` if the output would require more than `u32::MAX` places
/// of padding. Use [`puremp_decimal_to_scientific_string`] for large scales.
///
/// # Safety
/// `a` must be `NULL` or a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_decimal_to_string(a: *const PurempDecimal) -> *mut c_char {
    catch_pointer(|| {
        let value = &unsafe { a.as_ref() }?.0;
        if value.exponent().unsigned_abs() > u64::from(u32::MAX) {
            return None;
        }
        CString::new(value.to_string()).ok().map(CString::into_raw)
    })
}

macro_rules! compare {
    ($name:ident, $t:ty) => {
        /// Compares two values, returning −1, 0, 1, or −2 on error or unordered input.
        ///
        /// # Safety
        /// `a` and `b` must be `NULL` or live handles of the indicated type.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const $t, b: *const $t) -> c_int {
            catch_unwind(AssertUnwindSafe(|| {
                let a = &unsafe { a.as_ref() }?.0;
                let b = &unsafe { b.as_ref() }?.0;
                a.partial_cmp(b).map(|order| order as c_int)
            }))
            .ok()
            .flatten()
            .unwrap_or(-2)
        }
    };
}

compare!(puremp_float_cmp, PurempFloat);
compare!(puremp_decimal_cmp, PurempDecimal);

operation! {
    /// Exact decimal addition.
    fn puremp_decimal_add(a: PurempDecimal, b: PurempDecimal) -> PurempDecimal { a.checked_add(b).ok() }
}
operation! {
    /// Exact decimal subtraction.
    fn puremp_decimal_sub(a: PurempDecimal, b: PurempDecimal) -> PurempDecimal { a.checked_sub(b).ok() }
}
operation! {
    /// Exact decimal multiplication.
    fn puremp_decimal_mul(a: PurempDecimal, b: PurempDecimal) -> PurempDecimal { a.checked_mul(b).ok() }
}
operation! {
    /// Division rounded to significant decimal digits.
    fn puremp_decimal_div(a: PurempDecimal, b: PurempDecimal; digits: u32, rounding: c_int) -> PurempDecimal {
        a.checked_div(b, digits, decimal_rounding(rounding)?).ok()
    }
}
operation! {
    /// Division rounded once at a fixed power of ten.
    fn puremp_decimal_div_quantized(a: PurempDecimal, b: PurempDecimal; exponent: i64, rounding: c_int) -> PurempDecimal {
        a.checked_div_quantized(b, exponent, decimal_rounding(rounding)?).ok()
    }
}
operation! {
    /// Quantizes to a fixed power of ten.
    fn puremp_decimal_quantize(a: PurempDecimal; exponent: i64, rounding: c_int) -> PurempDecimal {
        a.checked_quantize(exponent, decimal_rounding(rounding)?).ok()
    }
}
operation! {
    /// Decimal square root rounded to significant digits.
    fn puremp_decimal_sqrt(a: PurempDecimal; digits: u32, rounding: c_int) -> PurempDecimal {
        a.checked_sqrt(digits, decimal_rounding(rounding)?).ok()
    }
}
operation! {
    /// Exact nonnegative integer power.
    fn puremp_decimal_pow(a: PurempDecimal; exponent: u32) -> PurempDecimal { a.checked_pow(exponent).ok() }
}

mod aggregate;
pub use aggregate::*;
mod exact_matrix;
pub use exact_matrix::*;

mod complex_arithmetic;
pub use complex_arithmetic::*;

mod lfunctions;
pub use lfunctions::*;

mod lattice;
pub use lattice::*;

mod math;
pub use math::*;

mod pi;
pub use pi::*;

mod numerical;
pub use numerical::*;

mod fourier;
pub use fourier::*;

mod distributions;
pub use distributions::*;

mod solvers;
pub use solvers::*;
