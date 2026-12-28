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
        Self::build_at::<PAR>(len, precision, working_precision(precision, len)?)
    }

    pub(super) fn build_at<const PAR: bool>(len: usize, precision: u64, w: u64) -> Result<Self> {
        // Keep all the FFT guard bits for the rotation. Only the final
        // cosine coefficients or real samples are rounded to precision.
        let fft = FftPlan::build_at::<PAR>(len, w, w)?;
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
        self.transform::<false>(input, false)
    }

    /// Reconstructs the samples from the coefficients as in [`idct`].
    /// Input requirements are the same as for [`Self::dct`].
    pub fn idct(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<false>(input, true)
    }

    /// Parallel [`Self::dct`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<true>(input, false)
    }

    /// Parallel [`Self::idct`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<true>(input, true)
    }

    fn transform<const PAR: bool>(&self, input: &[Float], inverse: bool) -> Result<Vec<Float>> {
        if input.len() != self.len() {
            return Err(Error::Domain);
        }
        validate_values(input.iter())?;
        let mut output = vec![Float::zero(self.precision); self.len()];
        self.apply::<PAR>(
            Some(input),
            &mut output,
            &mut LineScratch::default(),
            inverse,
        );
        Ok(output)
    }

    #[cfg(feature = "matrix")]
    pub(super) fn scratch_len(&self) -> usize {
        self.fft.workspace_len().max(self.len())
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

    // Matrix passes can reuse the line buffers and supply the input
    // in the destination itself. Finish reading before writing any entry.
    pub(super) fn apply<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        scratch: &mut LineScratch,
        inverse: bool,
    ) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let input = source.unwrap_or(output);
        let LineScratch {
            fft,
            column: spectrum,
            samples,
        } = scratch;
        if !inverse {
            let even = input.iter().step_by(2);
            let odd = input.iter().skip(1).step_by(2).rev();
            self.fft
                .forward_samples::<PAR>(even.chain(odd), spectrum, fft);
            self.rotate::<PAR>(spectrum, false);
            for (k, mut z) in spectrum.drain(..).enumerate() {
                if self.precision != self.fft.working {
                    round_output(&mut z, self.precision);
                }
                output[k] = z.re;
                if k > 0 && 2 * k < n {
                    output[n - k] = z.im;
                }
            }
            return;
        }

        let w = self.fft.working;
        spectrum.clear();
        spectrum.reserve_exact(n / 2 + 1);
        for k in 0..=n / 2 {
            let re = input[k].round(w, Nearest);
            let im = if k > 0 && 2 * k < n {
                input[n - k].round(w, Nearest)
            } else {
                Float::zero(w)
            };
            spectrum.push(C::new(re, im));
        }
        self.rotate::<PAR>(spectrum, true);
        self.fft.inverse_prepared::<PAR>(spectrum, samples, fft);
        for (k, mut x) in samples.drain(..).enumerate() {
            let j = if k < n.div_ceil(2) {
                2 * k
            } else {
                2 * (n - 1 - k) + 1
            };
            if self.precision != w {
                x.round_assign(self.precision, Nearest).unwrap();
            }
            output[j] = x;
        }
    }
}
