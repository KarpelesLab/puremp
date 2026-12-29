//! Type-I sine transforms on the interior points of a uniform grid.
use super::*;

/// Unscaled type-I discrete sine transform (DST-I).
///
/// For `n` input samples, coefficient `k` is the sum over `j` of
/// `x[j] sin(π (j+1)(k+1)/(n+1))`. The samples are interior values
/// between two implicit zeros. Omit both boundary points. An empty
/// input gives an empty result. Precision and errors follow [`rfft`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, fft::{dst_i, idst_i}};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let x = [1., 0., -1.].map(f);
/// let modes = dst_i(&x, 96)?;
/// assert_eq!(modes, [0., 2., 0.].map(f));
/// assert_eq!(idst_i(&modes, 96)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn dst_i(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DstIPlan::new(input.len(), precision)?.dst_i(input)
}

/// Inverts [`dst_i`] by applying the same sine basis and scaling
/// by `2 / (n + 1)`. The scaling is applied before rounding the output.
pub fn idst_i(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DstIPlan::new(input.len(), precision)?.idst_i(input)
}

/// Parallel [`dst_i`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn dst_i_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DstIPlan::new_parallel(input.len(), precision)?.dst_i_parallel(input)
}

/// Parallel [`idst_i`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn idst_i_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    DstIPlan::new_parallel(input.len(), precision)?.idst_i_parallel(input)
}

/// Reusable type-I sine transforms at a fixed length and precision.
///
/// A length-`n` transform uses one real FFT of length `n + 1`. Both
/// directions take O(n log n) operations and O(n) space. The plan is
/// immutable. Concurrent calls can use separate [`FftWorkspace`] values.
pub struct DstIPlan {
    fft: FftPlan,
    weights: Vec<Float>,
    precision: u64,
    workspace_len: usize,
}

impl DstIPlan {
    /// Precomputes both directions for `len` interior samples, possibly
    /// zero. See [`FftPlan::new`] for precision and storage limits.
    pub fn new(len: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(len, precision)
    }

    /// Parallel setup of any Bluestein kernel for [`Self::new`].
    #[cfg(feature = "parallel")]
    pub fn new_parallel(len: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(len, precision)
    }

    fn build<const PAR: bool>(len: usize, precision: u64) -> Result<Self> {
        Self::build_at::<PAR>(len, precision, working_precision(precision, len)?)
    }

    pub(super) fn build_at<const PAR: bool>(len: usize, precision: u64, w: u64) -> Result<Self> {
        let m = len.checked_add(1).ok_or(Error::Overflow)?;
        let fft = FftPlan::build_at::<PAR>(m, w, w)?;
        let workspace_len = if len == 0 {
            0
        } else if fft.packed_roots().is_some() {
            (m + fft.workspace_len()) / 2
        } else {
            m + fft.workspace_len()
        };
        if workspace_len > isize::MAX as usize / core::mem::size_of::<C>() {
            return Err(Error::Overflow);
        }
        let weights = sine_weights(&fft);
        Ok(Self {
            fft,
            weights,
            precision,
            workspace_len,
        })
    }

    /// Number of interior samples or coefficients.
    pub fn len(&self) -> usize {
        self.fft.len() - 1
    }

    /// Whether this plan transforms empty vectors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Precision in bits of each output entry.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Temporary complex entries for either transform direction.
    pub fn workspace_len(&self) -> usize {
        self.workspace_len
    }

    /// Allocates scratch space for in-place execution.
    pub fn workspace(&self) -> FftWorkspace {
        FftWorkspace {
            buffer: Vec::with_capacity(self.workspace_len),
        }
    }

    /// Transforms interior samples to sine coefficients as in [`dst_i`].
    /// A length mismatch or nonfinite input gives [`Error::Domain`].
    pub fn dst_i(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<false>(input, false)
    }

    /// Reconstructs the interior samples as in [`idst_i`].
    pub fn idst_i(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<false>(input, true)
    }

    /// In-place [`Self::dst_i`]. Validation errors leave the data unchanged.
    pub fn dst_i_in_place(&self, data: &mut [Float], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<false>(data, work, false)
    }

    /// In-place [`Self::idst_i`]. Validation errors leave the data unchanged.
    pub fn idst_i_in_place(&self, data: &mut [Float], work: &mut FftWorkspace) -> Result<()> {
        self.in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::dst_i`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_i_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<true>(input, false)
    }

    /// Parallel [`Self::idst_i`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_i_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.transform::<true>(input, true)
    }

    /// Parallel [`Self::dst_i_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_i_in_place_parallel(
        &self,
        data: &mut [Float],
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::idst_i_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_i_in_place_parallel(
        &self,
        data: &mut [Float],
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, true)
    }

    fn check(&self, input: &[Float]) -> Result<()> {
        if input.len() != self.len() {
            return Err(Error::Domain);
        }
        validate_values(input.iter())
    }

    fn transform<const PAR: bool>(&self, input: &[Float], inverse: bool) -> Result<Vec<Float>> {
        self.check(input)?;
        let mut output = vec![Float::zero(self.precision); self.len()];
        self.apply::<PAR>(Some(input), &mut output, &mut self.workspace(), inverse);
        Ok(output)
    }

    fn in_place<const PAR: bool>(
        &self,
        data: &mut [Float],
        work: &mut FftWorkspace,
        inverse: bool,
    ) -> Result<()> {
        self.check(data)?;
        self.apply::<PAR>(None, data, work, inverse);
        Ok(())
    }

    pub(super) fn apply<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        work: &mut FftWorkspace,
        inverse: bool,
    ) {
        if self.is_empty() {
            return;
        }
        let (m, w) = (self.fft.len, self.fft.working);
        let roots = self.fft.packed_roots();
        let width = if roots.is_some() { m / 2 } else { m };
        work.buffer.clear();
        work.buffer.resize(self.workspace_len, zero(w));
        let (bins, scratch) = work.buffer.split_at_mut(width);
        self.fold(source.unwrap_or(output), bins, roots.is_some());
        self.fft.forward_stage::<PAR>(bins, scratch);
        if let Some(roots) = roots {
            real::split::<PAR, false>(bins, roots, w);
        }

        // Number samples and sine coefficients S from 1. The imaginary
        // part of bin k is -2 S[2k]. Its real part is S[2k+1]-S[2k-1],
        // so the odd coefficients follow by a prefix sum starting at DC.
        let take = |x: &mut Float| core::mem::replace(x, Float::zero(w));
        output[0] = take(&mut bins[0].re);
        for (k, bin) in bins.iter_mut().enumerate().skip(1).take(self.len() / 2) {
            output[2 * k - 1] = -take(&mut bin.im);
            if 2 * k < self.len() {
                bin.re.checked_ldexp_assign(1).unwrap();
                output[2 * k] = output[2 * k - 2].add(&bin.re, w, Nearest);
            }
        }
        // At this point the output is twice the unscaled sine transform.
        if inverse && !m.is_power_of_two() {
            let denominator = Float::from_int(&Int::from(m), u64::from(m.ilog2()) + 1, Nearest);
            for sample in output {
                *sample = sample.div(&denominator, self.precision, Nearest);
            }
        } else {
            let shift = if inverse { -i64::from(m.ilog2()) } else { -1 };
            for sample in output {
                sample.checked_ldexp_assign(shift).unwrap();
                if self.precision != w {
                    sample.round_assign(self.precision, Nearest).unwrap();
                }
            }
        }
    }

    // Encode the sine-weighted symmetric part and the antisymmetric
    // part in one real sequence. Entry 0 is the implicit left endpoint.
    fn fold(&self, input: &[Float], data: &mut [C], packed: bool) {
        let (m, w) = (self.fft.len, self.fft.working);
        let mut sample = |j: usize, value: Float| {
            if !packed {
                data[j].re = value;
            } else if j.is_multiple_of(2) {
                data[j / 2].re = value;
            } else {
                data[j / 2].im = value;
            }
        };
        let mut scratch = FloatScratch::new();
        let (mut sum, mut diff, mut weighted) = (Float::zero(w), Float::zero(w), Float::zero(w));
        for (j, sine) in (1..).zip(&self.weights) {
            let (a, b) = (&input[j - 1], &input[m - j - 1]);
            scratch.add_into(&mut sum, a, b, Nearest).unwrap();
            scratch.sub_into(&mut diff, a, b, Nearest).unwrap();
            scratch
                .mul_into(&mut weighted, &sum, sine, Nearest)
                .unwrap();
            sample(j, weighted.add(&diff, w, Nearest));
            sample(m - j, weighted.sub(&diff, w, Nearest));
        }
        if m.is_multiple_of(2) {
            let mut center = input[m / 2 - 1].round(w, Nearest);
            center.checked_ldexp_assign(1).unwrap();
            sample(m / 2, center);
        }
    }
}

// Recover sin(π/m) and 2cos(π/m) from the existing FFT phases. The
// recurrence produces all required weights without new trigonometry.
fn sine_weights(fft: &FftPlan) -> Vec<Float> {
    let (m, w) = (fft.len, fft.working);
    let count = (m - 1) / 2;
    let mut weights = Vec::with_capacity(count);
    if count == 0 {
        return weights;
    }
    let (sin, two_cos) = match &fft.algorithm {
        Algorithm::Bluestein(c) if c.split.is_empty() => {
            (c.phase[1].im.neg(), c.phase[1].re.ldexp(1))
        }
        algorithm => {
            let root = match algorithm {
                Algorithm::RadixTwo => &fft.roots[1],
                Algorithm::Mixed(mixed) => &mixed.phases[1],
                Algorithm::Bluestein(c) => &c.split[1],
            };
            let two_cos = (&one(w).re + &root.re).ldexp(1).sqrt(w, Nearest);
            (root.im.neg().div(&two_cos, w, Nearest), two_cos)
        }
    };
    weights.push(sin);
    let mut prev = Float::zero(w);
    for j in 1..count {
        weights.push(weights[j - 1].fma(&two_cos, &prev, w, Nearest));
        prev = weights[j - 1].neg();
    }
    weights
}
