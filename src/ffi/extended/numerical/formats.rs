//! Fixed-width float conversions and finite microscaling matrices.
use super::*;
use crate::{FloatFormat, FloatOverflow, MxMatrix, MxPacking};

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
    unsafe { quantize(x, fmt, scales, count, rounding, false) }
}

/// Quantize rows of any positive width, padding partial blocks internally.
///
/// # Safety
/// Same pointer requirements as [`puremp_mxmatrix_quantize`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_quantize_padded(
    x: *const PurempFMatrix,
    fmt: c_int,
    scales: *const u8,
    count: usize,
    rounding: c_int,
) -> *mut PurempMxMatrix {
    unsafe { quantize(x, fmt, scales, count, rounding, true) }
}

unsafe fn quantize(
    x: *const PurempFMatrix,
    fmt: c_int,
    scales: *const u8,
    count: usize,
    rounding: c_int,
    padded: bool,
) -> *mut PurempMxMatrix {
    catch_pointer(|| {
        let x = &unsafe { x.as_ref() }?.0;
        if !padded && !x.cols().is_multiple_of(32) {
            return None;
        }
        let f = format(fmt)?;
        let m = checked_mode(1, rounding)?;
        let data = if scales.is_null() {
            if count != 0 {
                return None;
            }
            None
        } else {
            if x.rows().checked_mul(x.cols().div_ceil(32))? != count {
                return None;
            }
            Some(unsafe { input(scales, count) }?)
        };
        let y = MxMatrix::quantize_padded(f, x, data, m).ok()?;
        Some(Box::into_raw(Box::new(PurempMxMatrix(y))))
    })
}

// Safety: Nonempty inputs must meet the requirements of borrow_nonempty.
unsafe fn input<'a>(data: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        Some(&[])
    } else {
        unsafe { borrow_nonempty(data, len) }
    }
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
        let bytes = unsafe { input(data, len) }?;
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
        let dst = unsafe { output(out, len, x.byte_len()) }?;
        x.write_bytes(dst).ok()?;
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

fn packing(code: c_int) -> Option<MxPacking> {
    match code {
        0 => Some(MxPacking::Packed),
        1 => Some(MxPacking::Bytes),
        _ => None,
    }
}

// Safety: A non-null pointer must be writable and exclusive for len bytes.
unsafe fn output<'a>(out: *mut u8, len: usize, expected: usize) -> Option<&'a mut [u8]> {
    if len != expected || len > isize::MAX as usize {
        return None;
    }
    if len == 0 {
        return Some(&mut []);
    }
    if out.is_null() {
        return None;
    }
    // The C caller may provide uninitialized storage.
    unsafe {
        out.write_bytes(0, len);
        Some(core::slice::from_raw_parts_mut(out, len))
    }
}

/// Read separate row-major element and scale planes.
///
/// # Safety
/// Non-null input pointers must be readable for the given byte counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_from_planes(
    fmt: c_int,
    rows: usize,
    cols: usize,
    layout: c_int,
    elements: *const u8,
    len: usize,
    scales: *const u8,
    count: usize,
) -> *mut PurempMxMatrix {
    catch_pointer(|| {
        let x = MxMatrix::from_planes(
            format(fmt)?,
            rows,
            cols,
            packing(layout)?,
            unsafe { input(elements, len) }?,
            unsafe { input(scales, count) }?,
        )
        .ok()?;
        Some(Box::into_raw(Box::new(PurempMxMatrix(x))))
    })
}

/// Number of element bytes for this packing, or SIZE_MAX on error.
///
/// # Safety
/// The input must be live or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_element_byte_len(
    x: *const PurempMxMatrix,
    layout: c_int,
) -> usize {
    match (unsafe { x.as_ref() }, packing(layout)) {
        (Some(x), Some(p)) => x.0.element_byte_len(p),
        _ => usize::MAX,
    }
}

property!(puremp_mxmatrix_blocks_per_row, blocks_per_row);

/// Write the element plane into an exact-size buffer. Returns 1 on success.
///
/// # Safety
/// Same pointer requirements as [`puremp_mxmatrix_to_bytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_write_elements(
    x: *const PurempMxMatrix,
    layout: c_int,
    out: *mut u8,
    len: usize,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { x.as_ref() }?.0;
        let p = packing(layout)?;
        let dst = unsafe { output(out, len, x.element_byte_len(p)) }?;
        x.write_elements(p, dst).ok()?;
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}

/// Write one scale per block into an exact-size buffer. Returns 1 on success.
///
/// # Safety
/// Same pointer requirements as [`puremp_mxmatrix_to_bytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mxmatrix_write_scales(
    x: *const PurempMxMatrix,
    out: *mut u8,
    len: usize,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { x.as_ref() }?.0;
        let dst = unsafe { output(out, len, x.blocks().len()) }?;
        x.write_scales(dst).ok()?;
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}
