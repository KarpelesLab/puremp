//! Fourier transforms on owned real and complex vectors.
use crate::{
    F, Float, FloatVector, JsResult, bits, bounded, complex::ComplexVector, matrix::MAX_ENTRIES,
};
use puremp::{Complex, fft};
use wasm_bindgen::prelude::*;

fn real(values: Vec<F>) -> JsResult<FloatVector> {
    values.iter().try_for_each(Float::validate)?;
    Ok(FloatVector(values))
}

fn complex(values: Vec<Complex<F>>) -> JsResult<ComplexVector> {
    values
        .iter()
        .flat_map(|z| [&z.re, &z.im])
        .try_for_each(Float::validate)?;
    Ok(ComplexVector(values))
}

fn length(n: f64) -> JsResult<usize> {
    Ok(bounded(n, 0, MAX_ENTRIES, "signal length")? as usize)
}

/// Reusable real and complex transforms at the original signal length.
#[wasm_bindgen]
pub struct FftPlan(fft::FftPlan);

#[wasm_bindgen]
impl FftPlan {
    #[wasm_bindgen(constructor)]
    pub fn new(n: f64, precision: f64) -> JsResult<Self> {
        Ok(Self(fft::FftPlan::new(length(n)?, bits(precision)?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }

    /// Forward transform with negative sign in the exponential.
    pub fn fft(&self, signal: &ComplexVector) -> JsResult<ComplexVector> {
        complex(self.0.fft(&signal.0)?)
    }

    /// Inverse transform including division by the signal length.
    pub fn ifft(&self, bins: &ComplexVector) -> JsResult<ComplexVector> {
        complex(self.0.ifft(&bins.0)?)
    }

    /// Nonnegative frequencies of a real signal.
    pub fn rfft(&self, signal: &FloatVector) -> JsResult<ComplexVector> {
        complex(self.0.rfft(&signal.0)?)
    }

    /// Reconstruct real samples using the plan's original signal length.
    pub fn irfft(&self, bins: &ComplexVector) -> JsResult<FloatVector> {
        real(self.0.irfft(&bins.0)?)
    }

    /// Periodic Hilbert transform.
    #[wasm_bindgen(js_name=hilbertTransform)]
    pub fn hilbert_transform(&self, signal: &FloatVector) -> JsResult<FloatVector> {
        real(self.0.hilbert_transform(&signal.0)?)
    }

    /// Real signal plus i times its periodic Hilbert transform.
    #[wasm_bindgen(js_name=analyticSignal)]
    pub fn analytic_signal(&self, signal: &FloatVector) -> JsResult<ComplexVector> {
        complex(self.0.analytic_signal(&signal.0)?)
    }
}

#[wasm_bindgen]
impl FloatVector {
    /// Resample one period at the given number of equally spaced points.
    pub fn resample(&self, n: f64, precision: f64) -> JsResult<Self> {
        real(fft::resample_real(&self.0, length(n)?, bits(precision)?)?)
    }

    /// Type-II cosine transform on a midpoint grid.
    pub fn dct(&self, precision: f64) -> JsResult<Self> {
        real(fft::dct(&self.0, bits(precision)?)?)
    }

    /// Inverse of dct, including normalization.
    pub fn idct(&self, precision: f64) -> JsResult<Self> {
        real(fft::idct(&self.0, bits(precision)?)?)
    }

    /// Type-I sine transform on an interior grid.
    #[wasm_bindgen(js_name=dstI)]
    pub fn dst_i(&self, precision: f64) -> JsResult<Self> {
        real(fft::dst_i(&self.0, bits(precision)?)?)
    }

    /// Inverse of dstI, including normalization.
    #[wasm_bindgen(js_name=idstI)]
    pub fn idst_i(&self, precision: f64) -> JsResult<Self> {
        real(fft::idst_i(&self.0, bits(precision)?)?)
    }

    /// Type-II sine transform on a midpoint grid.
    #[wasm_bindgen(js_name=dstII)]
    pub fn dst_ii(&self, precision: f64) -> JsResult<Self> {
        real(fft::dst_ii(&self.0, bits(precision)?)?)
    }

    /// Inverse of dstII, including normalization.
    #[wasm_bindgen(js_name=idstII)]
    pub fn idst_ii(&self, precision: f64) -> JsResult<Self> {
        real(fft::idst_ii(&self.0, bits(precision)?)?)
    }
}

macro_rules! products {
    ($ty:ident, $wrap:ident, $conv:ident, $corr:ident, $auto:ident) => {
        #[wasm_bindgen]
        impl $ty {
            /// Full linear convolution.
            pub fn convolve(&self, other: &Self, precision: f64) -> JsResult<Self> {
                $wrap(fft::$conv(&self.0, &other.0, bits(precision)?)?)
            }

            /// Cross-correlation starting at lag 1 - other.length.
            /// Complex inputs conjugate the second vector.
            pub fn correlate(&self, other: &Self, precision: f64) -> JsResult<Self> {
                $wrap(fft::$corr(&self.0, &other.0, bits(precision)?)?)
            }

            /// Autocorrelation at nonnegative lags.
            pub fn autocorrelate(&self, precision: f64) -> JsResult<Self> {
                $wrap(fft::$auto(&self.0, bits(precision)?)?)
            }
        }
    };
}
products!(
    FloatVector,
    real,
    convolve_real,
    correlate_real,
    autocorrelate_real
);
products!(ComplexVector, complex, convolve, correlate, autocorrelate);
