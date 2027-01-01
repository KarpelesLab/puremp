//! Fixed-width float conversions and finite microscaling matrices.
use super::*;
use crate::{FloatFormat, FloatOverflow, MxMatrix};

const FORMATS: [FloatFormat; 9] = {
    use FloatFormat::*;
    [
        Binary64, Binary32, Binary16, BFloat16, E5M2, E4M3Fn, E3M2, E2M3, E2M1,
    ]
};

fn format(code: c_int) -> Option<FloatFormat> {
    FORMATS.get(code as usize).copied()
}

fn overflow(code: c_int) -> Option<FloatOverflow> {
    match code {
        0 => Some(FloatOverflow::Native),
        1 => Some(FloatOverflow::Saturate),
        _ => None,
    }
}

/// Encode one float. Returns 1 on success and 0 on failure. On failure
/// the output is untouched.
///
/// # Safety
/// The input handle must be live or null. A non-null output must be
/// aligned and writable for one u64, disjoint from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_float_encode(
    x: *const PurempFloat,
    fmt: c_int,
    rounding: c_int,
    policy: c_int,
    bits: *mut u64,
) -> c_int {
    let Some(y) = catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { x.as_ref() }?.0;
        format(fmt)?
            .encode(x, checked_mode(1, rounding)?, overflow(policy)?)
            .ok()
    }))
    .ok()
    .flatten() else {
        return 0;
    };
    if bits.is_null() {
        return 0;
    }
    unsafe { bits.write(y) };
    1
}

/// Decode a float exactly at the format precision, returning null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_decode(fmt: c_int, bits: u64) -> *mut PurempFloat {
    catch_pointer(|| {
        let x = format(fmt)?.decode(bits).ok()?;
        Some(Box::into_raw(Box::new(PurempFloat(x))))
    })
}

operation! {
    /// Encode and decode directly at the target format precision.
    fn puremp_float_quantize(x: PurempFloat; fmt: c_int, rounding: c_int, policy: c_int) -> PurempFloat {
        format(fmt)?.quantize(x, checked_mode(1, rounding)?, overflow(policy)?).ok()
    }
}

/// Row-major matrix of finite 32-element microscaling blocks.
pub struct PurempMxMatrix(MxMatrix);

/// Release a matrix. Null is ignored.
///
/// # Safety
/// A non-null handle must be live and must not be reused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_free(x: *mut PurempMxMatrix) {
    if !x.is_null() {
        drop(unsafe { Box::from_raw(x) });
    }
}

/// Quantize rows. A null scale pointer and zero count select automatic
/// scaling. Otherwise provide one E8M0 scale per 32-element block.
///
/// # Safety
/// The input handle is null or live. A non-null scale pointer must refer
/// to count readable bytes for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_quantize(
    x: *const PurempFMatrix,
    fmt: c_int,
    scales: *const u8,
    count: usize,
    rounding: c_int,
) -> *mut PurempMxMatrix {
    catch_pointer(|| {
        let x = &unsafe { x.as_ref() }?.0;
        let f = format(fmt)?;
        let m = checked_mode(1, rounding)?;
        let y = if scales.is_null() {
            if count != 0 {
                return None;
            }
            MxMatrix::quantize(f, x, m)
        } else {
            if x.as_slice().len() / 32 != count {
                return None;
            }
            let data = if count == 0 {
                &[][..]
            } else {
                unsafe { borrow_nonempty(scales, count) }?
            };
            MxMatrix::quantize_with_scales(f, data, x, m)
        }
        .ok()?;
        Some(Box::into_raw(Box::new(PurempMxMatrix(y))))
    })
}

/// Read a matrix packed in row-major block order.
///
/// # Safety
/// A non-null input refers to len bytes readable during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_from_bytes(
    fmt: c_int,
    rows: usize,
    cols: usize,
    data: *const u8,
    len: usize,
) -> *mut PurempMxMatrix {
    catch_pointer(|| {
        let bytes = if len == 0 {
            &[][..]
        } else {
            unsafe { borrow_nonempty(data, len) }?
        };
        let x = MxMatrix::from_bytes(format(fmt)?, rows, cols, bytes).ok()?;
        Some(Box::into_raw(Box::new(PurempMxMatrix(x))))
    })
}

/// Write exactly the packed byte count, returning 1 on success or 0
/// on failure. No destination bytes are modified on failure.
///
/// # Safety
/// The handle is null or live. A non-null output must be writable for
/// len bytes, disjoint from the handle and its contents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_to_bytes(
    x: *const PurempMxMatrix,
    out: *mut u8,
    len: usize,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { x.as_ref() }?.0;
        if len != x.byte_len() {
            return None;
        }
        if len != 0 {
            if out.is_null() {
                return None;
            }
            let bytes = x.to_bytes();
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out, len) };
        }
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}

macro_rules! property {
    ($name:ident, $method:ident) => {
        #[doc=concat!("Returns [`MxMatrix::",stringify!($method),"`] or SIZE_MAX on null.")]
        ///
        /// # Safety
        /// The input must be a live handle or null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(x: *const PurempMxMatrix) -> usize {
            unsafe { x.as_ref() }.map_or(usize::MAX, |x| x.0.$method())
        }
    };
}
property!(puremp_mxmatrix_rows, rows);
property!(puremp_mxmatrix_cols, cols);
property!(puremp_mxmatrix_byte_len, byte_len);

/// Element format or −1 on null.
///
/// # Safety
/// The input must be a live handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_format(x: *const PurempMxMatrix) -> c_int {
    unsafe { x.as_ref() }
        .and_then(|x| FORMATS.iter().position(|&f| f == x.0.format()))
        .map_or(-1, |i| i as c_int)
}

operation! {
    /// Recover the scaled entries exactly.
    fn puremp_mxmatrix_decode(x: PurempMxMatrix) -> PurempFMatrix { x.decode().ok() }
}
operation! {
    /// Compute X Wᵀ with one rounding per output entry.
    fn puremp_mxmatrix_matmul_transposed(x: PurempMxMatrix, w: PurempMxMatrix;
        precision: u64, rounding: c_int, threads: usize) -> PurempFMatrix {
        let m = checked_mode(precision, rounding)?;
        if threads == 1 || (!cfg!(feature = "parallel") && threads == 0) {
            x.checked_matmul_transposed(w, precision, m).ok()
        } else {
            #[cfg(feature = "parallel")]
            { crate::parallel::with_threads(threads, || x.checked_matmul_transposed_parallel(w, precision, m).ok()) }
            #[cfg(not(feature = "parallel"))]
            { None }
        }
    }
}
