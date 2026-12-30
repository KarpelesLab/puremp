//! Fourier interpolation and low-pass decimation on the same period.
use super::*;
use alloc::boxed::Box;

/// Changes the number of equally spaced samples of one period of a
/// real signal. Both grids start at the same point, omitting the repeated
/// endpoint. Upsampling splits an even input's Nyquist coefficient into
/// equal positive and negative halves. Downsampling drops frequencies
/// above the new Nyquist limit and merges a pair at that limit.
///
/// A zero output length returns an empty vector. A nonempty output
/// requires a nonempty input. Equal lengths just round the input samples.
/// Other limits and errors are as for [`fft`]. Use [`FourierResampler`]
/// for repeated changes between the same lengths.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, resample_real};
/// let f = |x| Float::from_f64(x, 80, Nearest);
/// let a = [1., -1.].map(f);
/// let b = resample_real(&a, 4, 80)?;
/// assert_eq!(b, [1., 0., -1., 0.].map(f));
/// assert_eq!(resample_real(&b, 2, 80)?, a);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn resample_real(input: &[Float], len: usize, precision: u64) -> Result<Vec<Float>> {
    FourierResampler::new(input.len(), len, precision)?.resample(input)
}

/// Parallel [`resample_real`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn resample_real_parallel(input: &[Float], len: usize, precision: u64) -> Result<Vec<Float>> {
    FourierResampler::new_parallel(input.len(), len, precision)?.resample_parallel(input)
}

/// Reusable plans to resample a periodic real signal. The forward and
/// inverse transforms share one guard precision. A plan is immutable
/// and can be used with different [`SignalWorkspace`] instances.
pub struct FourierResampler {
    input_len: usize,
    output_len: usize,
    precision: u64,
    transforms: Option<Box<Transforms>>,
}

struct Transforms {
    forward: FftPlan,
    inverse: FftPlan,
    scale: Float,
    common: usize,
}

impl FourierResampler {
    /// Prepares the transforms for [`resample_real`].
    pub fn new(input_len: usize, output_len: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(input_len, output_len, precision)
    }

    /// As [`Self::new`], allowing parallel setup of Bluestein kernels.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(input_len: usize, output_len: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(input_len, output_len, precision)
    }

    fn build<const PAR: bool>(input_len: usize, output_len: usize, precision: u64) -> Result<Self> {
        if input_len == 0 && output_len != 0 {
            return Err(Error::Domain);
        }
        let max = input_len.max(output_len);
        let w = working_precision(precision, max)?;
        padded_length(max)?;
        let transforms = if input_len == output_len || input_len <= 1 || output_len <= 1 {
            None
        } else {
            let integer = |n: usize| Float::from_int(&Int::from(n), w, Nearest);
            // The inverse divides by output_len. We need the input
            // length as divisor to reconstruct the Fourier series.
            let scale = integer(output_len).checked_div(&integer(input_len), w, Nearest)?;
            let (mut a, mut b) = (input_len, output_len);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            Some(Box::new(Transforms {
                forward: FftPlan::build_at::<PAR>(input_len, w, w)?,
                inverse: FftPlan::build_at::<PAR>(output_len, w, w)?,
                scale,
                common: a,
            }))
        };
        Ok(Self {
            input_len,
            output_len,
            precision,
            transforms,
        })
    }

    /// Number of samples on the original grid.
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Number of samples on the target grid.
    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// Precision of each returned sample, in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Resamples one period. A mismatched input length gives [`Error::Domain`].
    pub fn resample(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.apply::<false>(input)
    }

    /// Resizes a reusable output vector on success. Invalid input
    /// leaves both the vector and workspace unchanged.
    pub fn resample_into(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        self.write_samples::<false>(input, output, work)
    }

    /// Parallel [`Self::resample`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn resample_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        self.apply::<true>(input)
    }

    /// Parallel [`Self::resample_into`] with caller-owned buffers.
    #[cfg(feature = "parallel")]
    pub fn resample_into_parallel(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        self.write_samples::<true>(input, output, work)
    }

    fn apply<const PAR: bool>(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.write_samples::<PAR>(input, &mut output, &mut SignalWorkspace::new())?;
        Ok(output)
    }

    fn write_samples<const PAR: bool>(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut SignalWorkspace,
    ) -> Result<()> {
        let (n, m, p) = (self.input_len, self.output_len, self.precision);
        if input.len() != n {
            return Err(Error::Domain);
        }
        validate_values(input.iter())?;
        // A single output retains only DC. Avoid making an FFT plan
        // or rounding the sum before dividing by the sample count.
        if m == 1 {
            let mean = crate::float::Average::Mean.reduce::<PAR>(input, p, Nearest)?;
            output.clear();
            output.push(mean);
            return Ok(());
        }
        output.clear();
        if m == 0 {
            return Ok(());
        }
        if m == n {
            output.extend(input.iter().map(|x| x.round(p, Nearest)));
            return Ok(());
        }
        if input[1..].iter().all(|v| v == &input[0]) {
            output.resize(m, input[0].round(p, Nearest));
            return Ok(());
        }
        let t = self.transforms.as_deref().unwrap();
        let w = t.forward.working;
        let SignalWorkspace { spectrum, fft } = work;
        t.forward
            .forward_samples::<PAR>(input.iter(), spectrum, fft);
        spectrum.resize(real::bins(m), zero(w));
        let shared = n.min(m);
        if shared.is_multiple_of(2) {
            // A Nyquist bin is self-conjugate on the shorter grid.
            // It represents a pair on the longer grid. The sum of
            // that pair is twice its real part.
            let nyquist = &mut spectrum[shared / 2];
            nyquist
                .re
                .checked_ldexp_assign(if m > n { -1 } else { 1 })
                .unwrap();
            nyquist.im = Float::zero(w);
        }
        t.inverse.inverse_prepared::<PAR>(spectrum, output, fft);
        batches::<PAR, _>(output, 512, |_, part| {
            for sample in part {
                *sample = sample.mul(&t.scale, p, Nearest);
            }
        });
        if m > n {
            // The grids meet gcd(m,n) times per period. Use the input
            // directly there, even if cancellation loses a tiny sample.
            for (out, x) in output
                .iter_mut()
                .step_by(m / t.common)
                .zip(input.iter().step_by(n / t.common))
            {
                *out = x.round(p, Nearest);
            }
        }
        Ok(())
    }
}
