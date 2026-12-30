//! Hermitian half spectra of real signals.
use super::*;

/// Computes the nonnegative frequencies of a real signal. Returns bins
/// 0 through floor(n/2), or an empty vector for an empty input. The DC
/// and (for even n) Nyquist bins have zero imaginary component.
///
/// Even lengths pack adjacent samples into a half-length FFT, including
/// Bluestein transforms. Odd lengths use a full FFT. Precision
/// and error conventions are those of [`super::fft`].
///
/// ```
/// use puremp::{Float, Int, RoundingMode::Nearest, rfft, irfft};
/// let x = [1, 0, 0, 0].map(|i| Float::from_int(&Int::from(i), 80, Nearest));
/// let bins = rfft(&x, 80)?;
/// assert_eq!(bins.len(), 3);
/// assert_eq!(irfft(&bins, x.len(), 80)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn rfft(input: &[Float], precision: u64) -> Result<Vec<C>> {
    FftPlan::new(input.len(), precision)?.rfft(input)
}

/// Parallel [`rfft`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn rfft_parallel(input: &[Float], precision: u64) -> Result<Vec<C>> {
    FftPlan::new_parallel(input.len(), precision)?.rfft_parallel(input)
}

/// Inverts the nonnegative frequencies returned by [`rfft`], including
/// normalization by the original signal length. Supply the original
/// length to distinguish even and odd signals. Returns [`Error::Domain`]
/// for a mismatched bin count or a nonreal DC or Nyquist bin.
pub fn irfft(input: &[C], len: usize, precision: u64) -> Result<Vec<Float>> {
    check_bins(input, len)?;
    FftPlan::new(len, precision)?.irfft(input)
}

/// Parallel [`irfft`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn irfft_parallel(input: &[C], len: usize, precision: u64) -> Result<Vec<Float>> {
    check_bins(input, len)?;
    FftPlan::new_parallel(len, precision)?.irfft_parallel(input)
}

pub(super) fn bins(n: usize) -> usize {
    n / 2 + usize::from(n != 0)
}

fn check_bins(input: &[C], n: usize) -> Result<()> {
    if input.len() != bins(n)
        || (n != 0
            && (!input[0].im.is_zero() || (n.is_multiple_of(2) && !input[n / 2].im.is_zero())))
    {
        return Err(Error::Domain);
    }
    Ok(())
}

impl FftPlan {
    /// Real forward transform at this plan's length and precision.
    /// Returns nonnegative frequencies as in [`rfft`].
    pub fn rfft(&self, input: &[Float]) -> Result<Vec<C>> {
        let mut output = Vec::new();
        self.rfft_into(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Real inverse transform using the plan's original signal length.
    /// The DC bin and any Nyquist bin must be real. See [`irfft`].
    pub fn irfft(&self, input: &[C]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.irfft_into(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Writes a real signal's half spectrum into a reusable vector.
    /// Resizes the vector on success. Errors leave it unchanged.
    ///
    /// ```
    /// use puremp::{FftPlan, Float, RoundingMode::Nearest};
    /// let plan = FftPlan::new(4, 128)?;
    /// let x = [1., 0., -1., 0.].map(|v| Float::from_f64(v, 128, Nearest));
    /// let mut work = plan.workspace();
    /// let (mut bins, mut samples) = (Vec::new(), Vec::new());
    /// plan.rfft_into(&x, &mut bins, &mut work)?;
    /// assert_eq!(bins.len(), 3);
    /// plan.irfft_into(&bins, &mut samples, &mut work)?;
    /// assert_eq!(samples, x);
    /// # Ok::<(),puremp::Error>(())
    /// ```
    pub fn rfft_into(
        &self,
        input: &[Float],
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.real_forward::<false>(input, output, work)
    }

    /// Writes normalized real samples into a reusable vector. Errors
    /// leave the output unchanged. The vector is resized on success.
    pub fn irfft_into(
        &self,
        input: &[C],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.real_inverse::<false>(input, output, work)
    }

    /// Parallel [`Self::rfft`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn rfft_parallel(&self, input: &[Float]) -> Result<Vec<C>> {
        let mut output = Vec::new();
        self.rfft_into_parallel(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Parallel [`Self::irfft`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn irfft_parallel(&self, input: &[C]) -> Result<Vec<Float>> {
        let mut output = Vec::new();
        self.irfft_into_parallel(input, &mut output, &mut FftWorkspace::new())?;
        Ok(output)
    }

    /// Parallel [`Self::rfft_into`] with caller-owned buffers.
    #[cfg(feature = "parallel")]
    pub fn rfft_into_parallel(
        &self,
        input: &[Float],
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.real_forward::<true>(input, output, work)
    }

    /// Parallel [`Self::irfft_into`] with caller-owned buffers.
    #[cfg(feature = "parallel")]
    pub fn irfft_into_parallel(
        &self,
        input: &[C],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        self.real_inverse::<true>(input, output, work)
    }

    pub(super) fn packed_roots(&self) -> Option<&[C]> {
        if self.len < 2 || !self.len.is_multiple_of(2) {
            return None;
        }
        match &self.algorithm {
            Algorithm::RadixTwo => Some(&self.roots),
            Algorithm::Mixed(mixed) => Some(&mixed.phases),
            Algorithm::Bluestein(c) => Some(&c.split),
        }
    }

    fn real_forward<const PAR: bool>(
        &self,
        input: &[Float],
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        if input.len() != self.len {
            return Err(Error::Domain);
        }
        validate_values(input.iter())?;
        self.forward_samples::<PAR>(input.iter(), output, work);
        Ok(())
    }

    // Also used with a permuted iterator for a cosine transform.
    pub(super) fn forward_samples<'a, const PAR: bool>(
        &self,
        input: impl Iterator<Item = &'a Float>,
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
    ) {
        self.forward_rounded::<PAR>(input.map(|x| x.round(self.working, Nearest)), output, work);
    }

    // The sine and cosine permutations can supply rounded, signed
    // samples directly, including the alternating signs for DST-II.
    pub(super) fn forward_rounded<const PAR: bool>(
        &self,
        input: impl Iterator<Item = Float>,
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
    ) {
        self.forward_at::<PAR>(input, output, work, self.precision);
    }

    // Signals that will be transformed back keep the working precision
    // throughout. Round only bins that are part of the returned spectrum.
    pub(super) fn forward_at<const PAR: bool>(
        &self,
        input: impl Iterator<Item = Float>,
        output: &mut Vec<C>,
        work: &mut FftWorkspace,
        p: u64,
    ) {
        let (n, w) = (self.len, self.working);
        output.clear();
        if n == 0 {
            return;
        }
        if let Some(roots) = self.packed_roots() {
            output.reserve_exact(n / 2 + 1);
            pack_rounded(input, output, w);
            self.forward_with_work::<PAR>(output, work);
            split::<PAR, false>(output, roots, p);
            let nyquist = core::mem::replace(&mut output[0].im, Float::zero(p));
            output.push(C::new(nyquist, Float::zero(p)));
        } else {
            output.extend(input.map(|x| C::new(x, Float::zero(w))));
            self.forward_with_work::<PAR>(output, work);
            output.truncate(bins(n));
            output[0].im = Float::zero(p);
        }
        if p != w {
            for v in output {
                round_output(v, p);
            }
        }
    }

    fn real_inverse<const PAR: bool>(
        &self,
        input: &[C],
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) -> Result<()> {
        check_bins(input, self.len)?;
        validate(input)?;
        let (n, w, p) = (self.len, self.working, self.precision);
        output.clear();
        output.reserve_exact(n);
        let Some(roots) = self.packed_roots() else {
            let mut full = Vec::with_capacity(n);
            full.extend(input.iter().map(|z| rounded(z, w)));
            self.inverse_full::<PAR>(&mut full, output, work);
            return Ok(());
        };
        let z = &mut work.buffer;
        z.clear();
        let size = n / 2 + self.workspace_len() / 2;
        z.reserve_exact(size);
        z.push(C::new(
            input[0].re.round(w, Nearest),
            input[n / 2].re.round(w, Nearest),
        ));
        z.extend(input[1..n / 2].iter().map(|v| rounded(v, w)));
        // Keep the packed bins and their transform scratch in one
        // buffer. The scratch is empty for radix-two transforms.
        split::<PAR, true>(z, roots, w);
        z.resize(size, zero(w));
        let (packed, scratch) = z.split_at_mut(n / 2);
        self.forward_stage::<PAR>(packed, scratch);
        z.truncate(n / 2);
        finish_inverse::<PAR>(z, w);
        for mut v in z.drain(..) {
            round_output(&mut v, p);
            output.extend([v.re, v.im]);
        }
        Ok(())
    }

    // Matrix, signal and cosine inverses already own half spectra at working
    // precision. Consume those bins directly and keep the line buffer.
    pub(super) fn inverse_prepared<const PAR: bool>(
        &self,
        spectrum: &mut Vec<C>,
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) {
        let (n, w) = (self.len, self.working);
        debug_assert_eq!(spectrum.len(), bins(n));
        output.clear();
        output.reserve_exact(n);
        if let Some(roots) = self.packed_roots() {
            let nyquist = spectrum.pop().unwrap();
            spectrum[0].im = nyquist.re;
            split::<PAR, true>(spectrum, roots, w);
            self.forward_with_work::<PAR>(spectrum, work);
            finish_inverse::<PAR>(spectrum, w);
            for mut z in spectrum.drain(..) {
                if self.precision != w {
                    round_output(&mut z, self.precision);
                }
                output.extend([z.re, z.im]);
            }
        } else {
            self.inverse_full::<PAR>(spectrum, output, work);
        }
    }

    fn inverse_full<const PAR: bool>(
        &self,
        spectrum: &mut Vec<C>,
        output: &mut Vec<Float>,
        work: &mut FftWorkspace,
    ) {
        // The complex inverse starts with a conjugation. The reflected
        // half is already in its final orientation after copying.
        let b = spectrum.len();
        spectrum.reserve_exact(self.len - b);
        for k in b..self.len {
            spectrum.push(spectrum[self.len - k].clone());
        }
        for z in &mut spectrum[..b] {
            z.im.neg_assign();
        }
        self.execute::<PAR>(spectrum, work, true);
        output.extend(spectrum.drain(..).map(|z| z.re));
    }
}

pub(super) fn pack<'a>(input: impl Iterator<Item = &'a Float>, data: &mut Vec<C>, w: u64) {
    pack_rounded(input.map(|x| x.round(w, Nearest)), data, w);
}

fn pack_rounded(mut input: impl Iterator<Item = Float>, data: &mut Vec<C>, w: u64) {
    while let Some(a) = input.next() {
        data.push(C::new(a, input.next().unwrap_or_else(|| Float::zero(w))));
    }
}

pub(super) fn unpack<const PAR: bool>(data: &mut [C], roots: &[C], w: u64) {
    split::<PAR, true>(data, roots, w);
    radix_two::<PAR>(data, roots);
    finish_inverse::<PAR>(data, w);
}

fn halve(z: &mut C) {
    z.re.checked_ldexp_assign(-1).unwrap();
    z.im.checked_ldexp_assign(-1).unwrap();
}

// A packed spectrum stores the real DC and Nyquist values together
// in entry zero. The other bins occur in k, m-k pairs, m = n/2.
// In the inverse direction prepare the conjugated packed samples
// required by the normalized inverse transformation.
pub(super) fn split<const PAR: bool, const INVERSE: bool>(z: &mut [C], roots: &[C], axis: u64) {
    let m = z.len();
    let a = &mut z[0];
    let sum = a.re.add(&a.im, axis, Nearest);
    if INVERSE {
        a.im = a.im.sub(&a.re, axis, Nearest);
        a.re = sum;
        halve(a);
    } else {
        a.im = a.re.sub(&a.im, axis, Nearest);
        a.re = sum;
    }
    if m == 1 {
        return;
    }
    if !INVERSE && m.is_multiple_of(2) {
        z[m / 2].im.neg_assign();
    }
    if m == 2 {
        return;
    }
    let (left, right) = z.split_at_mut(m / 2 + 1);
    let left = &mut left[1..m.div_ceil(2)];
    #[cfg(feature = "parallel")]
    if PAR {
        let jobs = crate::parallel::workers(left.len(), 128);
        if jobs > 1 {
            let size = left.len().div_ceil(jobs);
            let mut parts: Vec<_> = left.chunks_mut(size).zip(right.rchunks_mut(size)).collect();
            crate::parallel::for_each_chunk_mut(&mut parts, 1, |j, task| {
                let (low, high) = &mut task[0];
                pairs::<INVERSE>(low, high, &roots[1 + j * size..]);
            });
            return;
        }
    }
    pairs::<INVERSE>(left, right, &roots[1..]);
}

fn pairs<const INVERSE: bool>(left: &mut [C], right: &mut [C], roots: &[C]) {
    let w = left[0].re.precision();
    let mut op = Butterfly::new(w);
    let mut even = zero(w);
    let mut odd = zero(w);
    for ((a, b), root) in left.iter_mut().zip(right.iter_mut().rev()).zip(roots) {
        // E = a + conj(b), D = a - conj(b). In the forward direction
        // T = W·(-iD), giving (E+T)/2 and conj(E-T)/2. For the inverse
        // use T = W·conj(D) and undo the even/odd interleaving.
        let s = &mut op.scratch;
        s.add_into(&mut even.re, &a.re, &b.re, Nearest).unwrap();
        s.sub_into(&mut even.im, &a.im, &b.im, Nearest).unwrap();
        if INVERSE {
            s.sub_into(&mut odd.re, &a.re, &b.re, Nearest).unwrap();
            s.add_into(&mut odd.im, &a.im, &b.im, Nearest).unwrap();
            odd.im.neg_assign();
        } else {
            s.add_into(&mut odd.re, &a.im, &b.im, Nearest).unwrap();
            s.sub_into(&mut odd.im, &b.re, &a.re, Nearest).unwrap();
        }
        op.product(root, &odd);
        let s = &mut op.scratch;
        let t = &op.temp;
        if INVERSE {
            s.add_into(&mut a.re, &even.re, &t.im, Nearest).unwrap();
            s.add_into(&mut a.im, &even.im, &t.re, Nearest).unwrap();
            a.im.neg_assign();
            s.sub_into(&mut b.re, &even.re, &t.im, Nearest).unwrap();
            s.sub_into(&mut b.im, &even.im, &t.re, Nearest).unwrap();
        } else {
            s.add_into(&mut a.re, &even.re, &t.re, Nearest).unwrap();
            s.add_into(&mut a.im, &even.im, &t.im, Nearest).unwrap();
            s.sub_into(&mut b.re, &even.re, &t.re, Nearest).unwrap();
            s.sub_into(&mut b.im, &t.im, &even.im, Nearest).unwrap();
        }
        halve(a);
        halve(b);
    }
}
