//! Repeated filtering with one kernel and variable signal lengths.
use super::*;

mod stream;
pub use stream::RealFilterStream;

// Two adjacent parts of a signal. A stream supplies a short prefix of
// saved samples, then a borrowed input chunk. The first output sample
// can be anywhere from the start through the end of the prefix.
#[derive(Clone, Copy)]
struct Samples<'a> {
    saved: &'a [Float],
    chunk: &'a [Float],
    first: usize,
}

impl<'a> Samples<'a> {
    fn starting_at(self, start: usize) -> impl Iterator<Item = &'a Float> {
        let i = start.min(self.saved.len());
        self.saved[i..].iter().chain(&self.chunk[start - i..])
    }
}

/// Linear convolution and cross-correlation with a fixed real kernel.
///
/// The plan owns its kernel and accepts signals of any length. For short
/// kernels [`Self::new`] keeps coefficients in both directions for direct
/// dot products. Otherwise it precomputes roots and a packed real spectrum
/// for overlap-save filtering. [`Self::with_fft_len`] always uses the FFT.
///
/// Each call processes one complete signal, including both edges. Output
/// lengths and lag order follow [`convolve_real`] and [`correlate_real`].
/// FFT roundoff can vary with block size. Serial and parallel execution
/// of the same plan have identical rounding. To process successive
/// chunks of one signal, use [`Self::convolution_stream`] or
/// [`Self::correlation_stream`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, fft::RealConvolutionPlan};
/// let sample = |x| Float::from_f64(x, 96, Nearest);
/// let plan = RealConvolutionPlan::with_fft_len(&[4., 5.].map(sample), 4, 96)?;
/// let x = [1., 2., 3.].map(sample);
/// let mut work = plan.workspace();
/// let mut y = Vec::new();
/// plan.convolve_into(&x, &mut y, &mut work)?;
/// assert_eq!(y, [4., 13., 22., 15.].map(sample));
/// plan.correlate_into(&x, &mut y, &mut work)?;
/// assert_eq!(y, [5., 14., 23., 12.].map(sample));
/// # Ok::<(), puremp::Error>(())
/// ```
pub struct RealConvolutionPlan {
    precision: u64,
    kernel_len: usize,
    kernel: Kernel,
}

enum Kernel {
    Direct {
        original: Vec<Float>,
        reversed: Vec<Float>,
    },
    Spectrum(Filter),
}

pub(super) struct Filter {
    roots: Vec<C>,
    spectrum: Vec<C>,
    overlap: usize,
    working: u64,
    precision: u64,
}

impl RealConvolutionPlan {
    /// Prepares a kernel for repeated filtering, choosing the algorithm
    /// and block size from the kernel length and precision. Empty or
    /// nonfinite kernels and zero precision give [`Error::Domain`]. Other
    /// precision and exponent restrictions are as for [`convolve_real`].
    pub fn new(kernel: &[Float], precision: u64) -> Result<Self> {
        Self::build::<false>(kernel, None, precision)
    }

    /// Precomputes an overlap-save FFT of the kernel. The transform
    /// length must be a power of two, at least two and at least the
    /// kernel length, or the result is [`Error::Domain`]. Other errors
    /// are as for [`Self::new`].
    pub fn with_fft_len(kernel: &[Float], fft_len: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(kernel, Some(fft_len), precision)
    }

    /// As [`Self::new`], using parallel butterflies for FFT setup.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(kernel: &[Float], precision: u64) -> Result<Self> {
        Self::build::<true>(kernel, None, precision)
    }

    /// Parallel setup for [`Self::with_fft_len`].
    #[cfg(feature = "parallel")]
    pub fn with_fft_len_parallel(kernel: &[Float], fft_len: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(kernel, Some(fft_len), precision)
    }

    fn build<const PAR: bool>(
        kernel: &[Float],
        fft_len: Option<usize>,
        precision: u64,
    ) -> Result<Self> {
        let len = kernel.len();
        if len == 0 {
            return Err(Error::Domain);
        }
        validate_values(kernel.iter())?;
        let n = if let Some(n) = fft_len {
            if n < len.max(2) || !n.is_power_of_two() {
                return Err(Error::Domain);
            }
            padded_length(n)?
        } else {
            working_precision(precision, len)?;
            let bits = kernel
                .iter()
                .map(Float::precision)
                .max()
                .unwrap()
                .max(precision);
            if len <= 10 * direct_weight(bits, precision) {
                return Ok(Self {
                    precision,
                    kernel_len: len,
                    kernel: Kernel::Direct {
                        original: kernel.to_vec(),
                        reversed: kernel.iter().rev().cloned().collect(),
                    },
                });
            }
            // A signal as long as the kernel fits in one transform.
            // Longer signals keep at least half of each full block.
            padded_length(len.checked_mul(2).ok_or(Error::Overflow)?)?
        };
        let working = working_precision(precision, n)?;
        Ok(Self {
            precision,
            kernel_len: len,
            kernel: Kernel::Spectrum(Filter::new::<PAR>(kernel, n, precision, working)),
        })
    }

    /// Coefficient count of the supplied kernel.
    pub fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Precision in bits of each output sample.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Transform length per block, or zero for a direct plan.
    pub fn fft_len(&self) -> usize {
        2 * self.workspace_len()
    }

    /// Number of valid output samples per full FFT block, or zero
    /// for a direct plan.
    pub fn block_len(&self) -> usize {
        self.fft_len().saturating_sub(self.kernel_len - 1)
    }

    /// Temporary complex entries per worker. The direct algorithm
    /// needs no FFT storage.
    pub fn workspace_len(&self) -> usize {
        match &self.kernel {
            Kernel::Direct { .. } => 0,
            Kernel::Spectrum(f) => f.spectrum.len(),
        }
    }

    /// Allocates one block of scratch storage. Parallel execution
    /// grows this workspace as needed and retains its capacity.
    pub fn workspace(&self) -> FftWorkspace {
        FftWorkspace {
            buffer: Vec::with_capacity(self.workspace_len()),
        }
    }

    /// Convolves a signal with the kernel. Empty input yields an empty
    /// vector. Signal validation follows [`convolve_real`].
    pub fn convolve(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.convolve_into(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Correlates the input against the kernel. Zero lag has index
    /// `self.kernel_len() - 1` for nonempty input.
    pub fn correlate(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.correlate_into(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Writes [`Self::convolve`] into a reusable vector, resizing it as
    /// needed. Input validation errors leave the output unchanged.
    pub fn convolve_into(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.apply::<false>(input, output, work, false)
    }

    /// Writes [`Self::correlate`] into a reusable vector. Input
    /// validation errors leave the output unchanged.
    pub fn correlate_into(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.apply::<false>(input, output, work, true)
    }

    /// Parallel [`Self::convolve`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn convolve_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.convolve_into_parallel(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Parallel [`Self::correlate`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn correlate_parallel(&self, input: &[Float]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.correlate_into_parallel(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Parallel [`Self::convolve_into`] with caller-owned storage.
    #[cfg(feature = "parallel")]
    pub fn convolve_into_parallel(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.apply::<true>(input, output, work, false)
    }

    /// Parallel [`Self::correlate_into`] with caller-owned storage.
    #[cfg(feature = "parallel")]
    pub fn correlate_into_parallel(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.apply::<true>(input, output, work, true)
    }

    fn apply<const PAR: bool>(
        &self,
        input: &[Float],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
        correlate: bool,
    ) -> Result<()> {
        validate_values(input.iter())?;
        if input.is_empty() {
            output.clear();
            return Ok(());
        }
        let len = input
            .len()
            .checked_add(self.kernel_len - 1)
            .ok_or(Error::Overflow)?;
        if len > isize::MAX as usize / core::mem::size_of::<Float>() {
            return Err(Error::Overflow);
        }
        output.resize(len, Float::zero(self.precision));
        match &self.kernel {
            Kernel::Direct { original, reversed } => {
                let kernel = if correlate { original } else { reversed };
                direct::<PAR>(input, kernel, 0, output, self.precision)
            }
            Kernel::Spectrum(filter) => {
                filter.run::<PAR>(input, output, work, correlate);
                Ok(())
            }
        }
    }
}

impl Filter {
    pub(super) fn new<const PAR: bool>(
        kernel: &[Float],
        n: usize,
        precision: u64,
        working: u64,
    ) -> Self {
        let roots = roots(n, working);
        let spectrum = spectrum::<PAR>(kernel, &roots, working);
        Self {
            roots,
            spectrum,
            overlap: kernel.len() - 1,
            working,
            precision,
        }
    }

    pub(super) fn run<const PAR: bool>(
        &self,
        input: &[Float],
        output: &mut [Float],
        work: &mut FftWorkspace,
        correlate: bool,
    ) {
        self.run_samples::<PAR>(
            Samples {
                saved: &[],
                chunk: input,
                first: 0,
            },
            output,
            work,
            correlate,
        );
    }

    fn run_samples<const PAR: bool>(
        &self,
        input: Samples<'_>,
        output: &mut [Float],
        work: &mut FftWorkspace,
        correlate: bool,
    ) {
        let size = self.spectrum.len();
        #[cfg(feature = "parallel")]
        if PAR && output.len() > 2 * size {
            let step = 2 * size - self.overlap;
            let blocks = output.len().div_ceil(step);
            let capacity = isize::MAX as usize / core::mem::size_of::<C>() / size;
            let jobs = crate::parallel::workers(output.len(), 512)
                .min(blocks)
                .min(capacity);
            if jobs > 1 {
                // Split on block boundaries so workers read overlapping
                // windows but never write the same output sample.
                let stride = blocks.div_ceil(jobs) * step;
                let count = output.len().div_ceil(stride);
                work.buffer.resize(count * size, zero(self.working));
                let mut tasks: Vec<_> = output
                    .chunks_mut(stride)
                    .zip(work.buffer.chunks_mut(size))
                    .collect();
                crate::parallel::for_each_chunk_mut(&mut tasks, 1, |index, task| {
                    let (out, scratch) = &mut task[0];
                    self.blocks::<false>(input, index * stride, out, scratch, correlate);
                });
                return;
            }
        }
        work.buffer.resize(size, zero(self.working));
        self.blocks::<PAR>(input, 0, output, &mut work.buffer, correlate);
    }

    fn blocks<const PAR: bool>(
        &self,
        input: Samples<'_>,
        offset: usize,
        output: &mut [Float],
        x: &mut [C],
        correlate: bool,
    ) {
        // If the full product fits, no sample can wrap. Shift only
        // correlations to bring the negative lags to the front.
        let n = 2 * x.len();
        // Once any samples have been emitted, keep the block grid
        // fixed even if the remaining suffix fits into a single FFT.
        let single = input.first == 0 && input.saved.len() + input.chunk.len() <= n - self.overlap;
        let step = if single { n } else { n - self.overlap };
        let overlap = if single && !correlate {
            0
        } else {
            self.overlap
        };
        let w = self.working;
        for (i, out) in output.chunks_mut(step).enumerate() {
            // To produce output t, start the window at t - (m - 1),
            // extending the signal with zeros at both ends.
            let t = input.first + offset + i * step;
            let start = t.saturating_sub(overlap);
            let pad = overlap.saturating_sub(t);
            let samples = core::iter::repeat_n(Float::zero(w), pad)
                .chain(input.starting_at(start).map(|x| x.round(w, Nearest)))
                .chain(core::iter::repeat(Float::zero(w)));
            for (dest, sample) in x
                .iter_mut()
                .flat_map(|v| [&mut v.re, &mut v.im])
                .zip(samples)
            {
                *dest = sample;
            }
            forward::<PAR>(x, &self.roots, w);
            multiply::<PAR>(x, Some(&self.spectrum), correlate, w);
            real::unpack::<PAR>(x, &self.roots, w);
            // The first m - 1 circular convolution samples wrap.
            // With the conjugate kernel, the wrapped samples come last.
            let skip = if correlate { 0 } else { overlap };
            let valid = x.iter_mut().flat_map(|v| [&mut v.re, &mut v.im]).skip(skip);
            for (dest, sample) in out.iter_mut().zip(valid) {
                sample.round_assign(self.precision, Nearest).unwrap();
                *dest = core::mem::replace(sample, Float::zero(w));
            }
        }
    }
}
