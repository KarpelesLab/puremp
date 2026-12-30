//! Incremental real filtering with bounded signal history.
use super::*;

/// State of one convolution or correlation on a [`RealConvolutionPlan`].
///
/// Pass successive pieces of a signal to [`Self::push`], then call
/// [`Self::finish`] to emit the remaining samples and reset the stream.
/// Each call appends to the supplied vector. You can drain or clear that
/// vector between calls. Concatenating the outputs gives the same rounded
/// samples, in the same order, as filtering the complete signal in one call.
///
/// A direct plan produces one sample per input immediately. An FFT plan
/// produces complete blocks, holding at most one block of unprocessed
/// samples. The first full block may be held until another sample arrives
/// so the plan can use its single-transform path for short signals.
/// Neither the signal history nor the FFT workspace grows with the number
/// of chunks.
///
/// ```
/// use puremp::{Float, RealConvolutionPlan, RoundingMode::Nearest};
/// let sample = |x| Float::from_f64(x, 96, Nearest);
/// let plan = RealConvolutionPlan::new(&[1., -1.].map(sample), 96)?;
/// let mut filter = plan.convolution_stream();
/// let mut out = Vec::new();
/// filter.push(&[2., 5.].map(sample), &mut out)?;
/// filter.push(&[4.].map(sample), &mut out)?;
/// filter.finish(&mut out)?;
/// assert_eq!(out, [2., 3., -1., -4.].map(sample));
/// # Ok::<(), puremp::Error>(())
/// ```
pub struct RealFilterStream<'a> {
    plan: &'a RealConvolutionPlan,
    correlate: bool,
    // At most m - 1 samples of history, followed by the partial FFT block.
    saved: Vec<Float>,
    history: usize,
    work: FftWorkspace,
}

impl RealConvolutionPlan {
    /// Starts an independent stream for [`Self::convolve`].
    pub fn convolution_stream(&self) -> RealFilterStream<'_> {
        RealFilterStream::new(self, false)
    }

    /// Starts an independent stream for [`Self::correlate`]. The first
    /// output is at lag `1 - kernel_len`.
    pub fn correlation_stream(&self) -> RealFilterStream<'_> {
        RealFilterStream::new(self, true)
    }
}

impl<'a> RealFilterStream<'a> {
    fn new(plan: &'a RealConvolutionPlan, correlate: bool) -> Self {
        Self {
            plan,
            correlate,
            saved: Vec::new(),
            history: 0,
            work: FftWorkspace::new(),
        }
    }

    /// Number of input samples still waiting for a complete FFT block.
    /// Excludes the filter tail. Always zero for a direct plan.
    pub fn pending_len(&self) -> usize {
        self.saved.len() - self.history
    }

    /// Discards the signal, including any pending output, but retains
    /// the allocated storage for the next signal.
    pub fn reset(&mut self) {
        self.saved.clear();
        self.history = 0;
    }

    /// Accepts the next chunk and appends available samples to `out`.
    /// Empty chunks have no effect. On validation errors the stream and
    /// output are unchanged. Errors follow [`RealConvolutionPlan::convolve`].
    pub fn push(&mut self, chunk: &[Float], out: &mut Vec<Float>) -> Result<()> {
        self.process::<false>(chunk, out, false)
    }

    /// Appends pending samples and the filter tail, then resets the
    /// stream. Finishing an empty stream has no effect.
    pub fn finish(&mut self, out: &mut Vec<Float>) -> Result<()> {
        self.process::<false>(&[], out, true)
    }

    /// Parallel [`Self::push`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn push_parallel(&mut self, chunk: &[Float], out: &mut Vec<Float>) -> Result<()> {
        self.process::<true>(chunk, out, false)
    }

    /// Parallel [`Self::finish`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn finish_parallel(&mut self, out: &mut Vec<Float>) -> Result<()> {
        self.process::<true>(&[], out, true)
    }

    fn apply_direct<const PAR: bool>(
        &mut self,
        chunk: &[Float],
        kernel: &[Float],
        dest: &mut [Float],
        p: u64,
    ) -> Result<()> {
        if chunk.is_empty() {
            return direct::<PAR>(&self.saved, kernel, self.history, dest, p);
        }
        // Copy only the prefix whose windows cross the chunk boundary.
        // The remaining windows borrow the chunk.
        let overlap = kernel.len() - 1;
        let prefix = if self.history == 0 {
            0
        } else {
            chunk.len().min(overlap)
        };
        let (edge, rest) = dest.split_at_mut(prefix);
        if !edge.is_empty() {
            self.saved.extend_from_slice(&chunk[..prefix]);
            direct::<PAR>(&self.saved, kernel, self.history, edge, p)?;
        }
        if !rest.is_empty() {
            direct::<PAR>(chunk, kernel, prefix, rest, p)?;
            self.saved.clear();
            self.saved
                .extend_from_slice(&chunk[chunk.len().saturating_sub(overlap)..]);
        } else {
            self.saved.drain(..self.saved.len().saturating_sub(overlap));
        }
        self.history = self.saved.len();
        Ok(())
    }

    fn process<const PAR: bool>(
        &mut self,
        chunk: &[Float],
        out: &mut Vec<Float>,
        finish: bool,
    ) -> Result<()> {
        if chunk.is_empty() && (!finish || self.saved.is_empty()) {
            return Ok(());
        }
        validate_values(chunk.iter())?;
        let overlap = self.plan.kernel_len - 1;
        let step = self.plan.block_len();
        let available = self.pending_len() + chunk.len();
        let count = if finish {
            available + overlap
        } else if step == 0 {
            available
        } else if self.history == 0 && available == step && overlap != 0 {
            // The batch algorithm uses a different alignment if the
            // entire convolution fits into one transform.
            0
        } else {
            available / step * step
        };
        if count == 0 {
            self.saved.extend_from_slice(chunk);
            return Ok(());
        }
        let p = self.plan.precision;
        let start = out.len();
        if start + count > isize::MAX as usize / core::mem::size_of::<Float>() {
            return Err(Error::Overflow);
        }
        out.resize(start + count, Float::zero(p));
        let dest = &mut out[start..];
        match &self.plan.kernel {
            Kernel::Direct { original, reversed } => {
                let kernel = if self.correlate { original } else { reversed };
                if let Err(error) = self.apply_direct::<PAR>(chunk, kernel, dest, p) {
                    self.saved.truncate(self.history);
                    out.truncate(start);
                    return Err(error);
                }
            }
            Kernel::Spectrum(filter) => {
                let input = Samples {
                    saved: &self.saved,
                    chunk,
                    first: self.history,
                };
                filter.run_samples::<PAR>(input, dest, &mut self.work, self.correlate);
                if !finish {
                    self.history = (self.history + count).min(overlap);
                    let keep = self.history + (available - count);
                    let old = keep.saturating_sub(chunk.len());
                    self.saved.drain(..self.saved.len() - old);
                    self.saved
                        .extend_from_slice(&chunk[chunk.len() - (keep - old)..]);
                }
            }
        }
        if finish {
            self.reset();
        }
        Ok(())
    }
}
