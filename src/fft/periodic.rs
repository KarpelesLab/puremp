//! Periodic real signals represented by a Hermitian half spectrum.
use super::*;

mod resample;
#[cfg(feature = "parallel")]
pub use resample::resample_real_parallel;
pub use resample::{FourierResampler, resample_real};

/// Reusable spectrum and transform buffers for periodic signals.
/// May be shared between successive resampling and Hilbert transforms
/// of different lengths or precisions. Concurrent calls need separate
/// workspaces.
#[derive(Default)]
pub struct SignalWorkspace {
    spectrum: Vec<C>,
    fft: FftWorkspace,
}

impl SignalWorkspace {
    /// Creates empty buffers that grow on demand.
    pub const fn new() -> Self {
        Self {
            spectrum: Vec::new(),
            fft: FftWorkspace::new(),
        }
    }

    /// Total capacity of both buffers in complex entries.
    pub fn capacity(&self) -> usize {
        self.spectrum.capacity() + self.fft.capacity()
    }
}

/// Periodic discrete Hilbert transform of a real signal.
/// Multiplies positive frequencies by −i and negative frequencies by i,
/// discarding the DC and any Nyquist component. A cosine at a positive
/// frequency below Nyquist becomes a sine. Precision and input limits
/// are as for [`fft`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, hilbert_transform};
/// let f = |v| Float::from_f64(v, 96, Nearest);
/// let x = [1., 0., -1., 0.].map(f);
/// assert_eq!(hilbert_transform(&x, 96)?, [0., 1., 0., -1.].map(f));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn hilbert_transform(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    FftPlan::new(input.len(), precision)?.hilbert_transform(input)
}

/// Parallel [`hilbert_transform`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn hilbert_transform_parallel(input: &[Float], precision: u64) -> Result<Vec<Float>> {
    FftPlan::new_parallel(input.len(), precision)?.hilbert_transform_parallel(input)
}

/// Returns `x + i H(x)` for a real periodic signal, with H the discrete
/// [`hilbert_transform`]. The real part is rounded directly from the
/// input. The imaginary part is computed with guard bits. The spectrum
/// doubles the strictly positive frequencies below Nyquist and removes
/// negative frequencies, preserving DC and any Nyquist component.
pub fn analytic_signal(input: &[Float], precision: u64) -> Result<Vec<C>> {
    FftPlan::new(input.len(), precision)?.analytic_signal(input)
}

/// Parallel [`analytic_signal`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn analytic_signal_parallel(input: &[Float], precision: u64) -> Result<Vec<C>> {
    FftPlan::new_parallel(input.len(), precision)?.analytic_signal_parallel(input)
}

impl FftPlan {
    /// Computes the periodic [`hilbert_transform`] at this plan's length.
    pub fn hilbert_transform(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.hilbert::<false>(input)
    }

    /// Computes the [`analytic_signal`] at this plan's length.
    pub fn analytic_signal(&self, input: &[Float]) -> Result<Vec<C>> {
        self.analytic::<false>(input)
    }

    /// Writes the Hilbert transform into a reusable vector. A length
    /// mismatch or invalid input leaves the output unchanged.
    pub fn hilbert_transform_into(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        self.hilbert_into::<false>(input, output, work)
    }

    /// Parallel [`Self::hilbert_transform`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn hilbert_transform_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.hilbert::<true>(input)
    }

    /// Parallel [`Self::analytic_signal`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn analytic_signal_parallel(&self, input: &[Float]) -> Result<Vec<C>> {
        self.analytic::<true>(input)
    }

    /// Parallel [`Self::hilbert_transform_into`] with caller-owned storage.
    #[cfg(feature = "parallel")]
    pub fn hilbert_transform_into_parallel(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        self.hilbert_into::<true>(input, output, work)
    }

    fn analytic<const PAR: bool>(&self, input: &[Float]) -> Result<Vec<C>> {
        let h = self.hilbert::<PAR>(input)?;
        Ok(input
            .iter()
            .zip(h)
            .map(|(x, y)| C::new(x.round(self.precision, Nearest), y))
            .collect())
    }

    fn hilbert<const PAR: bool>(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.hilbert_into::<PAR>(input, &mut output, &mut SignalWorkspace::new())?;
        Ok(output)
    }

    fn hilbert_into<const PAR: bool>(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        if input.len() != self.len {
            return Err(Error::Domain);
        }
        validate_values(input.iter())?;
        let n = self.len;
        // A constant, or a constant plus the alternating Nyquist mode,
        // lies entirely in the null space. This covers n = 0, 1 and 2.
        let period = if n.is_multiple_of(2) { 2 } else { 1 };
        if input
            .iter()
            .skip(period)
            .eq(input.iter().take(n.saturating_sub(period)))
        {
            output.clear();
            output.resize(n, Float::zero(self.precision));
            return Ok(());
        }
        let w = self.working;
        let SignalWorkspace { spectrum, fft } = work;
        self.forward_at::<PAR>(input.iter().map(|x| x.round(w, Nearest)), spectrum, fft, w);
        spectrum[0] = zero(w);
        if n.is_multiple_of(2) {
            spectrum[n / 2] = zero(w);
        }
        // Multiplication by -i is a signed swap. The real inverse
        // supplies the opposite phase for the negative frequencies.
        for z in &mut spectrum[1..n.div_ceil(2)] {
            core::mem::swap(&mut z.re, &mut z.im);
            z.im.neg_assign();
        }
        self.inverse_prepared::<PAR>(spectrum, output, fft);
        Ok(())
    }
}
