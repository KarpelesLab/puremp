//! Immutable plans and owned complex vectors for signal processing.
use super::*;
use crate::{Complex, FftPlan, Matrix, fft};
use alloc::vec::Vec;

type C = Complex<Float>;

/// An owned vector of finite complex values in sample or frequency order.
pub struct PurempCVector(Vec<C>);
/// An immutable FFT plan for a fixed length and precision, in bits.
pub struct PurempFftPlan(FftPlan);

aggregate::release!(puremp_cvector_free, PurempCVector);
aggregate::release!(puremp_fft_plan_free, PurempFftPlan);

/// Copy an array of borrowed complex handles. Empty vectors are valid.
///
/// # Safety
/// A non-null array must contain len readable pointers. Each entry must
/// be null or a live complex handle for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_cvector_new(
    data: *const *const PurempComplex,
    len: usize,
) -> *mut PurempCVector {
    catch_pointer(|| {
        let mut values = Vec::new();
        if len != 0 {
            let handles = unsafe { borrow_nonempty(data, len) }?;
            values.try_reserve_exact(len).ok()?;
            for &ptr in handles {
                values.push(unsafe { ptr.as_ref() }?.0.clone());
            }
        }
        Some(Box::into_raw(Box::new(PurempCVector(values))))
    })
}

/// Copy a vector entry. An invalid index gives null.
///
/// # Safety
/// A non-null vector must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_cvector_get(
    v: *const PurempCVector,
    index: usize,
) -> *mut PurempComplex {
    catch_pointer(|| {
        let z = unsafe { v.as_ref() }?.0.get(index)?;
        Some(Box::into_raw(Box::new(PurempComplex(z.clone()))))
    })
}

/// Number of complex entries or SIZE_MAX on null.
///
/// # Safety
/// A non-null vector must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_cvector_len(v: *const PurempCVector) -> usize {
    unsafe { v.as_ref() }.map_or(usize::MAX, |v| v.0.len())
}

/// Maximum component precision in bits, zero for an empty or null vector.
///
/// # Safety
/// A non-null vector must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_cvector_precision(v: *const PurempCVector) -> u64 {
    unsafe { v.as_ref() }
        .and_then(|v| {
            v.0.iter()
                .map(|z| z.re.precision().max(z.im.precision()))
                .max()
        })
        .unwrap_or(0)
}

/// Create a plan for forward and inverse real or complex transforms.
/// Zero length is valid. See [`FftPlan::new`] for limits.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_fft_plan_new(len: usize, precision: u64) -> *mut PurempFftPlan {
    catch_pointer(|| {
        let plan = FftPlan::new(len, precision).ok()?;
        Some(Box::into_raw(Box::new(PurempFftPlan(plan))))
    })
}

/// Original signal length or SIZE_MAX on null.
///
/// # Safety
/// A non-null plan must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fft_plan_len(plan: *const PurempFftPlan) -> usize {
    unsafe { plan.as_ref() }.map_or(usize::MAX, |plan| plan.0.len())
}

/// Output precision in bits or zero on null.
///
/// # Safety
/// A non-null plan must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fft_plan_precision(plan: *const PurempFftPlan) -> u64 {
    unsafe { plan.as_ref() }.map_or(0, |plan| plan.0.precision())
}

fn real(x: &Matrix<Float>) -> Option<&[Float]> {
    (x.rows() <= 1 || x.cols() <= 1).then(|| x.as_slice())
}

fn column(x: Vec<Float>) -> Option<Matrix<Float>> {
    Matrix::try_new(x.len(), 1, x)
}

// Make every retrieved entry valid as a standalone PurempComplex.
fn vector(x: Vec<C>) -> Option<Vec<C>> {
    let valid = x
        .iter()
        .flat_map(|z| [&z.re, &z.im])
        .all(|v| v.is_finite() && aggregate::within_range(v));
    valid.then_some(x)
}

operation! {
    /// Negative-exponent forward Fourier transform.
    fn puremp_fft_plan_fft(plan: PurempFftPlan, x: PurempCVector) -> PurempCVector {
        vector(plan.fft(x).ok()?)
    }
}
operation! {
    /// Inverse transform normalized by the signal length.
    fn puremp_fft_plan_ifft(plan: PurempFftPlan, x: PurempCVector) -> PurempCVector {
        vector(plan.ifft(x).ok()?)
    }
}
operation! {
    /// Nonnegative frequencies of a real signal.
    fn puremp_fft_plan_rfft(plan: PurempFftPlan, x: PurempFMatrix) -> PurempCVector {
        vector(plan.rfft(real(x)?).ok()?)
    }
}
operation! {
    /// Inverse half spectrum at the plan's original signal length.
    fn puremp_fft_plan_irfft(plan: PurempFftPlan, bins: PurempCVector) -> PurempFMatrix {
        column(plan.irfft(bins).ok()?)
    }
}
operation! {
    /// Periodic Hilbert transform of a real signal.
    fn puremp_fft_plan_hilbert_transform(plan: PurempFftPlan, x: PurempFMatrix) -> PurempFMatrix {
        column(plan.hilbert_transform(real(x)?).ok()?)
    }
}
operation! {
    /// Analytic signal with the Hilbert transform as imaginary part.
    fn puremp_fft_plan_analytic_signal(plan: PurempFftPlan, x: PurempFMatrix) -> PurempCVector {
        vector(plan.analytic_signal(real(x)?).ok()?)
    }
}
operation! {
    /// Fourier resampling over the same period.
    fn puremp_resample_real(x: PurempFMatrix; len: usize, precision: u64) -> PurempFMatrix {
        column(fft::resample_real(real(x)?, len, precision).ok()?)
    }
}

macro_rules! real_transform {
    ($name:ident, $method:ident) => {
        operation! {
            #[doc = concat!("Return a column of samples from [`fft::", stringify!($method), "`].")]
            fn $name(x: PurempFMatrix; precision: u64) -> PurempFMatrix {
                column(fft::$method(real(x)?, precision).ok()?)
            }
        }
    };
}
real_transform!(puremp_dct, dct);
real_transform!(puremp_idct, idct);
real_transform!(puremp_dst_i, dst_i);
real_transform!(puremp_idst_i, idst_i);
real_transform!(puremp_dst_ii, dst_ii);
real_transform!(puremp_idst_ii, idst_ii);
real_transform!(puremp_autocorrelate_real, autocorrelate_real);

operation! {
    /// Full linear convolution of real signals.
    fn puremp_convolve_real(x: PurempFMatrix, y: PurempFMatrix; precision: u64) -> PurempFMatrix {
        column(fft::convolve_real(real(x)?, real(y)?, precision).ok()?)
    }
}
operation! {
    /// Full linear correlation of real signals, negative lags first.
    fn puremp_correlate_real(x: PurempFMatrix, y: PurempFMatrix; precision: u64) -> PurempFMatrix {
        column(fft::correlate_real(real(x)?, real(y)?, precision).ok()?)
    }
}
operation! {
    /// Full linear complex convolution.
    fn puremp_convolve(x: PurempCVector, y: PurempCVector; precision: u64) -> PurempCVector {
        vector(fft::convolve(x, y, precision).ok()?)
    }
}
operation! {
    /// Full linear correlation, conjugating the second input.
    fn puremp_correlate(x: PurempCVector, y: PurempCVector; precision: u64) -> PurempCVector {
        vector(fft::correlate(x, y, precision).ok()?)
    }
}
operation! {
    /// Complex autocorrelation at nonnegative lags.
    fn puremp_autocorrelate(x: PurempCVector; precision: u64) -> PurempCVector {
        vector(fft::autocorrelate(x, precision).ok()?)
    }
}
