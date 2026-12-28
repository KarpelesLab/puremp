//! Real cosine transforms by permutation, a single real FFT and phase rotations.
use super::*;

/// The unscaled type-II discrete cosine transform of a real signal.
///
/// For input length `n`, returns `C[k] = Σ x[j] cos(π (j + ½) k / n)`.
/// In particular, the DC coefficient is the sum of the samples.
/// Empty inputs give empty outputs. Precision and error conventions
/// follow [`rfft`]. For repeated transforms use [`DctPlan`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, fft::{dct, idct}};
/// let samples = [3., 3., 3., 3.].map(|x| Float::from_f64(x, 96, Nearest));
/// let coeffs = dct(&samples, 96)?;
/// assert_eq!(coeffs[0].to_f64(), 12.);
/// assert!(coeffs[1..].iter().all(Float::is_zero));
/// assert_eq!(idct(&coeffs, 96)?, samples);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn dct(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DctPlan::new(input.len(), precision)?.dct(input)
}

/// The normalized type-III transform that inverts [`dct`].
/// For a nonempty vector of coefficients the output sample at index
/// `j` is `(C[0] + 2 Σ C[k] cos(π (j + ½) k / n)) / n`, summing from
/// `k = 1` through `n - 1`. There is no additional normalization.
pub fn idct(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DctPlan::new(input.len(), precision)?.idct(input)
}

/// Parallel [`dct`] with the same rounding order.
#[cfg(feature = "parallel")]
pub fn dct_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DctPlan::new_parallel(input.len(), precision)?.dct_parallel(input)
}

/// Parallel [`idct`] with the same rounding order.
#[cfg(feature = "parallel")]
pub fn idct_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DctPlan::new_parallel(input.len(), precision)?.idct_parallel(input)
}

/// Reusable type-II and normalized type-III cosine transforms.
///
/// Each transform takes O(n log n) operations and O(n) space. The plan
/// stores the real FFT setup and the phases for the cosine basis.
/// A plan is immutable and can be shared across threads.
pub struct DctPlan {
    fft: FftPlan,
    precision: u64,
    phases: Vec<C>,
}

impl DctPlan {
    /// Precomputes both transforms for one length and precision. Zero
    /// length is allowed. See [`FftPlan::new`] for precision limits.
    pub fn new(len: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(len, precision)
    }

    /// As [`Self::new`] with parallel setup of the Bluestein kernel.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(len: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(len, precision)
    }

    fn build<const PAR: bool>(len: usize, precision: u64) -> Result<Self> {
        let mut fft = FftPlan::build::<PAR>(len, precision)?;
        // Keep all the FFT guard bits for the rotation. Only the final
        // cosine coefficients or real samples are rounded to precision.
        let w = fft.working;
        fft.precision = w;
        let mut phases = Vec::with_capacity(len / 2);
        if len > 2 {
            let denominator = Float::from_int(&Int::from(len), w, Nearest).ldexp(1);
            let angle = Float::from_int(&Int::ONE, w, Nearest).div(&denominator, w, Nearest);
            let (sin, cos) = angle.checked_sin_cospi(w, Nearest)?;
            let step = C::new(cos, sin);
            phases.push(step.clone());
            for k in 1..(len - 1) / 2 {
                phases.push(product(&phases[k - 1], &step));
            }
        }
        if len != 0 && len.is_multiple_of(2) {
            // The real Nyquist bin uses angle π/4.
            let c = Float::from_f64(0.5, w, Nearest).sqrt(w, Nearest);
            phases.push(C::new(c.clone(), c));
        }
        Ok(Self {
            fft,
            precision,
            phases,
        })
    }

    /// Number of samples or coefficients transformed by this plan.
    pub fn len(&self) -> usize {
        self.fft.len()
    }

    /// Whether this plan transforms empty vectors.
    pub fn is_empty(&self) -> bool {
        self.fft.is_empty()
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Transforms a real signal into cosine coefficients as in [`dct`].
    /// Returns [`Error::Domain`] on a length mismatch or nonfinite input.
    pub fn dct(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.forward::<false>(input)
    }

    /// Reconstructs the samples from the coefficients as in [`idct`].
    /// Input requirements are the same as for [`Self::dct`].
    pub fn idct(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.inverse::<false>(input)
    }

    /// Parallel [`Self::dct`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.forward::<true>(input)
    }

    /// Parallel [`Self::idct`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.inverse::<true>(input)
    }

    fn check(&self, input: &[Float]) -> Result<()> {
        if input.len() != self.len() {
            return Err(Error::Domain);
        }
        validate_values(input.iter())
    }

    // With the even samples followed by the reversed odd samples,
    // C[k] = Re(exp(-iθ) Y[k]) for θ = πk/(2n) and Y the permuted FFT.
    // Hence C[k] + i C[n-k] = exp(iθ) conj(Y[k]). This map is its own
    // inverse. DC is unchanged. At the Nyquist bin both indices coincide.
    fn rotate<const PAR: bool>(&self, bins: &mut [C], inverse: bool) {
        let n = self.len();
        if n < 2 {
            return;
        }
        let w = self.fft.working;
        let count = (n - 1) / 2;
        batches::<PAR>(&mut bins[1..1 + count], 256, |start, part| {
            let mut op = Butterfly::new(w);
            for (z, phase) in part.iter_mut().zip(&self.phases[start..]) {
                z.im.neg_assign();
                op.product(phase, z);
                core::mem::swap(z, &mut op.temp);
            }
        });
        if n.is_multiple_of(2) {
            let y = &mut bins[n / 2].re;
            *y = y.mul(&self.phases[count].re, w, Nearest);
            if inverse {
                y.checked_ldexp_assign(1).unwrap();
            }
        }
    }

    fn forward<const PAR: bool>(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.check(input)?;
        let even = input.iter().step_by(2);
        let odd = input.iter().skip(1).step_by(2).rev();
        let mut spectrum = Vec::new();
        self.fft
            .forward_samples::<PAR>(even.chain(odd), &mut spectrum, &mut FftWorkspace::new());
        self.rotate::<PAR>(&mut spectrum, false);
        let n = self.len();
        let mut output = vec![Float::zero(self.precision); n];
        for (k, mut z) in spectrum.into_iter().enumerate() {
            round_output(&mut z, self.precision);
            output[k] = z.re;
            if k > 0 && 2 * k < n {
                output[n - k] = z.im;
            }
        }
        Ok(output)
    }

    fn inverse<const PAR: bool>(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.check(input)?;
        let n = self.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let w = self.fft.working;
        let mut spectrum = Vec::with_capacity(n / 2 + 1);
        for k in 0..=n / 2 {
            let re = input[k].round(w, Nearest);
            let im = if k > 0 && 2 * k < n {
                input[n - k].round(w, Nearest)
            } else {
                Float::zero(w)
            };
            spectrum.push(C::new(re, im));
        }
        self.rotate::<PAR>(&mut spectrum, true);
        let mut permuted = Vec::new();
        self.fft
            .inverse_bins::<PAR>(&spectrum, &mut permuted, &mut FftWorkspace::new());
        let mut output = vec![Float::zero(self.precision); n];
        for (k, mut x) in permuted.into_iter().enumerate() {
            let j = if k < n.div_ceil(2) {
                2 * k
            } else {
                2 * (n - 1 - k) + 1
            };
            x.round_assign(self.precision, Nearest)?;
            output[j] = x;
        }
        Ok(output)
    }
}
