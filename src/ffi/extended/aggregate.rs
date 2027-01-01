//! Aggregates own their components. Accessors return new handles so the
//! aggregate can be freed before its components, or vice versa.
use super::*;
use crate::{Complex, Interval, Matrix};
use alloc::vec::Vec;

type C = Complex<Float>;
type M = Matrix<Rational>;

/// A pair of finite binary floats.
pub struct PurempComplex(pub(super) C);
/// A nonempty real interval with outward-rounded bounds.
pub struct PurempInterval(pub(super) Interval);
/// A rectangular matrix of exact rational numbers.
pub struct PurempMatrix(pub(super) M);

macro_rules! release {
    ($name:ident, $handle:ident) => {
        /// Frees an owned handle. A null pointer is ignored.
        ///
        /// # Safety
        /// A non-null handle must have been returned by the matching
        /// puremp API and must never be used again.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(handle: *mut $handle) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle) });
            }
        }
    };
}
pub(super) use release;
release!(puremp_complex_free, PurempComplex);
release!(puremp_interval_free, PurempInterval);
release!(puremp_matrix_free, PurempMatrix);

// Keep headroom for exponents in complex products, squared norms and
// normalization. Reject values outside the range before the next operation.
pub(super) fn within_range(x: &Float) -> bool {
    !x.is_nan()
        && x.precision() < 1 << 30
        && x.exponent().is_none_or(|e| e.unsigned_abs() < 1 << 59)
}
pub(super) fn complex(z: C) -> Option<C> {
    (z.re.is_finite() && z.im.is_finite() && within_range(&z.re) && within_range(&z.im))
        .then_some(z)
}
operation! {
    /// Copies real and imaginary components.
    fn puremp_complex_new(re:PurempFloat, im:PurempFloat) -> PurempComplex {
        complex(C::new(re.clone(),im.clone()))
    }
}
operation! {
    /// Real component.
    fn puremp_complex_real(a:PurempComplex) -> PurempFloat {Some(a.re.clone())}
}
operation! {
    /// Imaginary component.
    fn puremp_complex_imag(a:PurempComplex) -> PurempFloat {Some(a.im.clone())}
}
operation! {
    /// Magnitude, rounded once at the larger component precision.
    fn puremp_complex_abs(a:PurempComplex) -> PurempFloat {
        a.re.checked_hypot(&a.im,a.re.precision().max(a.im.precision()),RoundingMode::Nearest).ok()
    }
}
operation! {
    /// Complex conjugate.
    fn puremp_complex_conj(a:PurempComplex) -> PurempComplex {Some(a.conj())}
}
operation! {
    /// Principal square root.
    fn puremp_complex_sqrt(a:PurempComplex) -> PurempComplex {complex(a.sqrt())}
}
operation! {
    /// Complex sum.
    fn puremp_complex_add(a:PurempComplex,b:PurempComplex) -> PurempComplex {complex(a.add(b))}
}
operation! {
    /// Complex difference.
    fn puremp_complex_sub(a:PurempComplex,b:PurempComplex) -> PurempComplex {complex(a.sub(b))}
}
operation! {
    /// Complex product.
    fn puremp_complex_mul(a:PurempComplex,b:PurempComplex) -> PurempComplex {complex(a.mul(b))}
}
operation! {
    /// Complex quotient with a nonzero denominator.
    fn puremp_complex_div(a:PurempComplex,b:PurempComplex) -> PurempComplex {
        let p = a.re.precision().max(a.im.precision()).max(b.re.precision()).max(b.im.precision());
        complex(a.checked_div(b,p,RoundingMode::Nearest).ok()?)
    }
}

pub(super) fn interval(x: Interval) -> Option<Interval> {
    (within_range(x.lower())
        && within_range(x.upper())
        && x.lower() <= x.upper()
        && !(x.lower().is_infinite() && x.lower() == x.upper()))
    .then_some(x)
}
operation! {
    /// Copies ordered endpoints and rounds outwards to the requested precision.
    fn puremp_interval_new(lo:PurempFloat, hi:PurempFloat; precision:u64) -> PurempInterval {
        if precision==0 || precision>=1<<30 || !within_range(lo) || !within_range(hi) || lo>hi {return None;}
        interval(Interval::new(lo.round(precision,RoundingMode::TowardNegative),hi.round(precision,RoundingMode::TowardPositive),precision))
    }
}
operation! {
    /// Lower endpoint.
    fn puremp_interval_lower(a:PurempInterval) -> PurempFloat {Some(a.lower().clone())}
}
operation! {
    /// Upper endpoint.
    fn puremp_interval_upper(a:PurempInterval) -> PurempFloat {Some(a.upper().clone())}
}
/// Working precision in bits, or zero for a null handle.
///
/// # Safety
/// The argument must be a live interval handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_interval_precision(a: *const PurempInterval) -> u64 {
    unsafe { a.as_ref() }.map_or(0, |x| x.0.precision())
}
/// One if x belongs to the interval, zero otherwise, or -1 for a null handle.
///
/// # Safety
/// Each argument must be a live handle of the indicated type or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_interval_contains(
    a: *const PurempInterval,
    x: *const PurempFloat,
) -> c_int {
    let (Some(a), Some(x)) = (unsafe { a.as_ref() }, unsafe { x.as_ref() }) else {
        return -1;
    };
    c_int::from(a.0.contains(&x.0))
}
operation! {
    /// Outward-rounded sum.
    fn puremp_interval_add(a:PurempInterval,b:PurempInterval) -> PurempInterval {interval(a.add(b))}
}
operation! {
    /// Outward-rounded difference.
    fn puremp_interval_sub(a:PurempInterval,b:PurempInterval) -> PurempInterval {interval(a.sub(b))}
}
operation! {
    /// Outward-rounded product.
    fn puremp_interval_mul(a:PurempInterval,b:PurempInterval) -> PurempInterval {interval(a.mul(b))}
}
operation! {
    /// Outward-rounded quotient. A divisor containing zero is an error.
    fn puremp_interval_div(a:PurempInterval,b:PurempInterval) -> PurempInterval {interval(a.checked_div(b)?)}
}
operation! {
    /// Square root of the nonnegative part of an interval.
    fn puremp_interval_sqrt(a:PurempInterval) -> PurempInterval {interval(a.sqrt())}
}
operation! {
    /// Outward-rounded integer power of a finite interval.
    fn puremp_interval_powi(a: PurempInterval; n: i64) -> PurempInterval {
        interval(a.checked_powi(n).ok()?)
    }
}
operation! {
    /// Outward-rounded real power with exact exponent n/d.
    fn puremp_interval_pow_ratio(a: PurempInterval; n: i64, d: u32) -> PurempInterval {
        interval(a.checked_pow_ratio(n, d).ok()?)
    }
}
macro_rules! elementary_interval {
    ($name:ident,$op:ident,$doc:literal) => {
        operation! {
            #[doc=$doc]
            fn $name(a:PurempInterval) -> PurempInterval {interval(a.$op().ok()?)}
        }
    };
}
elementary_interval!(
    puremp_interval_exp,
    checked_exp,
    "Certified exponential enclosure."
);
elementary_interval!(
    puremp_interval_ln,
    checked_ln,
    "Certified logarithm of a positive interval."
);
elementary_interval!(
    puremp_interval_sin,
    checked_sin,
    "Certified sine enclosure, in radians."
);
elementary_interval!(
    puremp_interval_cos,
    checked_cos,
    "Certified cosine enclosure, in radians."
);
elementary_interval!(
    puremp_interval_tan,
    checked_tan,
    "Certified tangent enclosure, excluding poles."
);

elementary_interval!(
    puremp_interval_hardy_z,
    checked_hardy_z,
    "Certified enclosure of Hardy Z on a height interval."
);
elementary_interval!(
    puremp_interval_hardy_z_derivative,
    checked_hardy_z_derivative,
    "Certified enclosure of the derivative of Hardy Z."
);

/// Refine a sign-changing bracket of Hardy Z to absolute width at most
/// tolerance. A successful result encloses at least one zero. The uniqueness
/// flag applies only to the returned bracket. The evaluation count includes
/// both function and derivative evaluations. Failure gives null and leaves
/// the optional outputs untouched.
///
/// # Safety
/// Non-null input handles must be live. Non-null output pointers must
/// point to writable locations disjoint from one another and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_interval_hardy_z_zero(
    t: *const PurempInterval,
    tolerance: *const PurempFloat,
    budget: usize,
    unique: *mut c_int,
    evaluations: *mut usize,
) -> *mut PurempInterval {
    catch_pointer(|| {
        let t = &unsafe { t.as_ref() }?.0;
        let tolerance = &unsafe { tolerance.as_ref() }?.0;
        let zero = t.hardy_z_zero(tolerance, budget).ok()?;
        unsafe { zero_handle(zero, unique, evaluations) }
    })
}

// Safety: the optional output locations must be writable, independent
// of each other and disjoint from all borrowed handles.
pub(super) unsafe fn zero_handle(
    zero: crate::CertifiedZero,
    unique: *mut c_int,
    evaluations: *mut usize,
) -> Option<*mut PurempInterval> {
    let output = Box::new(PurempInterval(interval(zero.enclosure)?));
    if !unique.is_null() {
        unsafe { unique.write(c_int::from(zero.unique)) };
    }
    if !evaluations.is_null() {
        unsafe { evaluations.write(zero.evaluations) };
    }
    Some(Box::into_raw(output))
}

/// An owned list of certified real intervals.
pub struct PurempIntervalList(pub(super) Vec<Interval>);
release!(puremp_interval_list_free, PurempIntervalList);

operation! {
    /// Isolate all Hardy Z zeros in order with one shared evaluation budget.
    /// An empty list certifies the absence of zeros. Failure gives no partial list.
    fn puremp_interval_hardy_z_zeros(
        t: PurempInterval, tolerance: PurempFloat; budget: usize
    ) -> PurempIntervalList {
        t.hardy_z_zeros(tolerance, budget).ok()
    }
}

/// Number of intervals, or SIZE_MAX for a null handle.
///
/// # Safety
/// The argument must be a live interval list handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_interval_list_len(list: *const PurempIntervalList) -> usize {
    unsafe { list.as_ref() }.map_or(usize::MAX, |x| x.0.len())
}

operation! {
    /// Independent copy of the interval at the given zero-based index.
    fn puremp_interval_list_get(list: PurempIntervalList; index: usize) -> PurempInterval {
        interval(list.get(index)?.clone())
    }
}

// SAFETY: A nonempty, non-null data array is readable for count items.
// The converter borrows any handles only for this call. Validate dimensions
// and reserve the complete result before reading the first item.
unsafe fn copy_matrix<T: Copy>(
    rows: usize,
    cols: usize,
    data: *const T,
    count: usize,
    convert: impl Fn(T) -> Option<Rational>,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        if rows.checked_mul(cols)? != count || (data.is_null() && count != 0) {
            return None;
        }
        let mut values = Vec::new();
        values.try_reserve_exact(count).ok()?;
        if count != 0 {
            for &x in unsafe { borrow_nonempty(data, count) }? {
                values.push(convert(x)?);
            }
        }
        let matrix = M::try_new(rows, cols, values)?;
        Some(Box::into_raw(Box::new(PurempMatrix(matrix))))
    })
}

/// Copies a row-major array of rational handles. Returns null on an invalid
/// shape, missing element or failed reservation.
///
/// # Safety
/// If count is nonzero, data must be null or point to count initialized
/// pointers. Each must be a live rational handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_new(
    rows: usize,
    cols: usize,
    data: *const *const PurempRat,
    count: usize,
) -> *mut PurempMatrix {
    let convert = |x: *const PurempRat| Some(unsafe { x.as_ref() }?.0.clone());
    unsafe { copy_matrix(rows, cols, data, count, convert) }
}

/// Copies a row-major array of signed 64-bit integers directly into a
/// rational matrix. Returns null on an invalid shape or failed reservation.
///
/// # Safety
/// If count is nonzero, data must be null or point to count initialized
/// integers readable during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_from_i64(
    rows: usize,
    cols: usize,
    data: *const i64,
    count: usize,
) -> *mut PurempMatrix {
    unsafe { copy_matrix(rows, cols, data, count, |x| Some(Rational::from(x))) }
}

/// Copies a row-major array of integer handles into a rational matrix.
/// Returns null on an invalid shape, missing element or failed reservation.
///
/// # Safety
/// If count is nonzero, data must be null or point to count initialized
/// pointers. Each must be a live integer handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_from_ints(
    rows: usize,
    cols: usize,
    data: *const *const PurempInt,
    count: usize,
) -> *mut PurempMatrix {
    let convert = |x: *const PurempInt| Some(Rational::from(unsafe { x.as_ref() }?.0.clone()));
    unsafe { copy_matrix(rows, cols, data, count, convert) }
}

macro_rules! matrix_size {
    ($name:ident,$op:ident,$description:literal) => {
        #[doc=$description]
        ///
        /// Returns SIZE_MAX for a null handle.
        ///
        /// # Safety
        /// The argument must be a live matrix handle or null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const PurempMatrix) -> usize {
            catch_unwind(AssertUnwindSafe(|| {
                unsafe { a.as_ref() }.map_or(usize::MAX, |x| x.0.$op())
            }))
            .unwrap_or(usize::MAX)
        }
    };
}
matrix_size!(puremp_matrix_rows, rows, "Number of rows.");
matrix_size!(puremp_matrix_cols, cols, "Number of columns.");
matrix_size!(puremp_matrix_rank, rank, "Exact rank.");
operation! {
    /// Returns a copy of the entry at zero-based coordinates.
    fn puremp_matrix_get(a:PurempMatrix;row:usize,col:usize) -> PurempRat {a.try_get(row,col).cloned()}
}
operation! {
    /// Return an exact integer copy. A nonintegral entry gives null.
    fn puremp_matrix_get_integer(a: PurempMatrix; row: usize, col: usize) -> PurempInt {
        a.try_get(row, col)?.to_integer()
    }
}
operation! {
    /// Transposed matrix.
    fn puremp_matrix_transpose(a:PurempMatrix) -> PurempMatrix {Some(a.transpose())}
}
operation! {
    /// Determinant of a square matrix.
    fn puremp_matrix_determinant(a:PurempMatrix) -> PurempRat {a.is_square().then(||a.determinant())}
}
operation! {
    /// Exact inverse of a nonsingular square matrix.
    fn puremp_matrix_inverse(a:PurempMatrix) -> PurempMatrix {
        if !a.is_square() {return None;}
        if a.rows()==0 {Some(a.clone())}else{a.inverse()}
    }
}
operation! {
    /// Elementwise sum of matrices with equal dimensions.
    fn puremp_matrix_add(a:PurempMatrix,b:PurempMatrix) -> PurempMatrix {
        (a.rows()==b.rows() && a.cols()==b.cols()).then(||a.add(b))
    }
}
operation! {
    /// Elementwise difference of matrices with equal dimensions.
    fn puremp_matrix_sub(a:PurempMatrix,b:PurempMatrix) -> PurempMatrix {
        (a.rows()==b.rows() && a.cols()==b.cols()).then(||a.sub(b))
    }
}
operation! {
    /// Matrix product, including empty inner dimensions.
    fn puremp_matrix_mul(a:PurempMatrix,b:PurempMatrix) -> PurempMatrix {
        if a.cols()!=b.rows() {return None;}
        let size=a.rows().checked_mul(b.cols())?;
        if size>isize::MAX as usize/core::mem::size_of::<Rational>() {return None;}
        if a.cols()==0 {
            let mut data=Vec::new();
            data.try_reserve_exact(size).ok()?;
            data.resize(size,Rational::ZERO);
            M::try_new(a.rows(),b.cols(),data)
        } else {Some(a.mul(b))}
    }
}
