//! Real matrix transforms storing the nonnegative last-axis frequencies.
use super::*;
use crate::fft::real::bins;

/// Computes a real matrix's two-dimensional half spectrum.
///
/// For an m by n input with n positive, the result has m rows and
/// floor(n/2) + 1 columns. Column k is column k of the full [`fft2`].
/// A zero-width input keeps zero columns. The omitted values satisfy
/// `X[u,v] = conj(X[−u mod m, −v mod n])`.
///
/// Column zero and the Nyquist column for even n each have exact
/// conjugate symmetry across rows. Within these columns only row zero
/// and the Nyquist row for even m must be real. See [`Fft2Plan`] for
/// precision and error conventions.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, fft::{rfft2, irfft2}};
/// let x = Matrix::new(2, 4, (1..=8).map(|i| Float::from_f64(i as f64, 96, Nearest)).collect());
/// let bins = rfft2(&x, 96)?;
/// assert_eq!((bins.rows(), bins.cols()), (2, 3));
/// assert_eq!(bins.get(0, 0).re.to_f64(), 36.);
/// assert_eq!(irfft2(&bins, x.cols(), 96)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn rfft2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new(input.rows(), input.cols(), precision)?.rfft2(input)
}

/// Inverts [`rfft2`] including normalization on both axes. Supply the
/// original column count to distinguish even and odd lengths.
/// A wrong bin count or broken conjugate symmetry in column zero or
/// the Nyquist column gives [`Error::Domain`].
pub fn irfft2(input: &Matrix<C>, cols: usize, precision: u64) -> Result<Matrix<Float>> {
    if input.cols() != bins(cols) {
        return Err(Error::Domain);
    }
    Fft2Plan::new(input.rows(), cols, precision)?.irfft2(input)
}

/// Parallel [`rfft2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn rfft2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new_parallel(input.rows(), input.cols(), precision)?.rfft2_parallel(input)
}

/// Parallel [`irfft2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn irfft2_parallel(input: &Matrix<C>, cols: usize, precision: u64) -> Result<Matrix<Float>> {
    if input.cols() != bins(cols) {
        return Err(Error::Domain);
    }
    Fft2Plan::new_parallel(input.rows(), cols, precision)?.irfft2_parallel(input)
}

impl Fft2Plan {
    /// Number of columns in the half spectrum of a real matrix.
    pub fn spectrum_cols(&self) -> usize {
        bins(self.cols)
    }

    /// Real forward transform as in [`rfft2`].
    pub fn rfft2(&self, input: &Matrix<Float>) -> Result<Matrix<C>> {
        self.real_transform::<false>(input)
    }

    /// Normalized inverse as in [`irfft2`], using this plan's original width.
    pub fn irfft2(&self, input: &Matrix<C>) -> Result<Matrix<Float>> {
        self.real_reconstruct::<false>(input)
    }

    /// Writes the real forward transform into a matrix with [`Self::rows`]
    /// rows and [`Self::spectrum_cols`] columns. A shape mismatch gives
    /// [`Error::Domain`]. Errors leave the output unchanged.
    pub fn rfft2_into(
        &self,
        input: &Matrix<Float>,
        output: &mut Matrix<C>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.real_forward::<false>(input, output, work)
    }

    /// Writes the normalized real inverse into a matrix with this plan's
    /// original shape. A shape mismatch gives [`Error::Domain`]. Errors
    /// leave the output unchanged.
    pub fn irfft2_into(
        &self,
        input: &Matrix<C>,
        output: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.real_inverse::<false>(input, output, work)
    }

    /// Parallel [`Self::rfft2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn rfft2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<C>> {
        self.real_transform::<true>(input)
    }

    /// Parallel [`Self::irfft2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn irfft2_parallel(&self, input: &Matrix<C>) -> Result<Matrix<Float>> {
        self.real_reconstruct::<true>(input)
    }

    /// Parallel [`Self::rfft2_into`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn rfft2_into_parallel(
        &self,
        input: &Matrix<Float>,
        output: &mut Matrix<C>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.real_forward::<true>(input, output, work)
    }

    /// Parallel [`Self::irfft2_into`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn irfft2_into_parallel(
        &self,
        input: &Matrix<C>,
        output: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.real_inverse::<true>(input, output, work)
    }

    fn real_transform<const PAR: bool>(&self, input: &Matrix<Float>) -> Result<Matrix<C>> {
        let b = self.spectrum_cols();
        if input.rows() != self.rows || input.cols() != self.cols {
            return Err(Error::Domain);
        }
        let mut output = Matrix::new(self.rows, b, vec![zero(self.precision); self.rows * b]);
        self.real_forward::<PAR>(input, &mut output, &mut Fft2Workspace::new())?;
        Ok(output)
    }

    fn real_reconstruct<const PAR: bool>(&self, input: &Matrix<C>) -> Result<Matrix<Float>> {
        if input.rows() != self.rows || input.cols() != self.spectrum_cols() {
            return Err(Error::Domain);
        }
        let mut output = Matrix::new(
            self.rows,
            self.cols,
            vec![Float::zero(self.precision); self.rows * self.cols],
        );
        self.real_inverse::<PAR>(input, &mut output, &mut Fft2Workspace::new())?;
        Ok(output)
    }

    // Nonempty inputs have one or two columns whose negative frequency
    // is itself. Conjugation pairs the row frequencies inside each.
    fn boundaries(&self) -> impl Iterator<Item = usize> {
        let n = self.cols;
        [0, n / 2]
            .into_iter()
            .take(1 + usize::from(n.is_multiple_of(2)))
    }

    fn check_shapes(&self, samples: &Matrix<Float>, spectrum: &Matrix<C>) -> Result<()> {
        if samples.rows() != self.rows
            || samples.cols() != self.cols
            || spectrum.rows() != self.rows
            || spectrum.cols() != self.spectrum_cols()
        {
            return Err(Error::Domain);
        }
        Ok(())
    }

    fn real_forward<const PAR: bool>(
        &self,
        input: &Matrix<Float>,
        output: &mut Matrix<C>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.check_shapes(input, output)?;
        if input.as_slice().is_empty() {
            return Ok(());
        }
        validate_values(input.as_slice().iter())?;
        let b = self.spectrum_cols();
        let workers = work.active::<PAR>(self.rows, self.cols);
        let data = output.as_mut_slice();
        each_row(data, b, workers, |i, row, s| {
            let s = &mut s.line;
            let x = &input.as_slice()[i * self.cols..(i + 1) * self.cols];
            self.row
                .forward_samples::<PAR>(x.iter(), &mut s.column, &mut s.fft);
            row.swap_with_slice(&mut s.column);
            s.column.clear();
        });
        self.forward_columns(data, b, workers);
        for z in &mut *data {
            round_output(z, self.precision);
        }
        // Like rfft, choose the nonnegative frequencies in each real
        // column and reflect them exactly instead of keeping roundoff.
        for k in self.boundaries() {
            data[k].im = Float::zero(self.precision);
            if self.rows.is_multiple_of(2) {
                data[(self.rows / 2) * b + k].im = Float::zero(self.precision);
            }
            for i in 1..self.rows.div_ceil(2) {
                data[(self.rows - i) * b + k] = data[i * b + k].conj();
            }
        }
        Ok(())
    }

    fn real_inverse<const PAR: bool>(
        &self,
        input: &Matrix<C>,
        output: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.check_shapes(output, input)?;
        if input.as_slice().is_empty() {
            return Ok(());
        }
        validate(input.as_slice())?;
        for k in self.boundaries() {
            if !input.get(0, k).im.is_zero() {
                return Err(Error::Domain);
            }
            for i in 1..=self.rows / 2 {
                let a = input.get(i, k);
                let b = input.get(self.rows - i, k);
                if a.re != b.re || a.im != -&b.im {
                    return Err(Error::Domain);
                }
            }
        }

        let (n, b, w) = (self.cols, self.spectrum_cols(), self.row.working);
        let workers = work.active::<PAR>(self.rows, n);
        let data = output.as_mut_slice();
        // After the inverse column pass, each row's DC and any Nyquist
        // bin are real. This lets all its bins fit in the n output slots:
        // DC, Re(1), Im(1), Re(2), Im(2), ..., optional Nyquist.
        let offset = |k: usize| (2 * k).saturating_sub(1).min(n);
        column_groups(data, b, workers, offset, |range, strip, s| {
            let s = &mut s.line;
            let first = offset(range.start);
            for k in range {
                s.column.clear();
                s.column.extend(
                    input.as_slice()[k..]
                        .iter()
                        .step_by(b)
                        .map(|z| self.column().prepare(z, true)),
                );
                self.column()
                    .execute::<false>(&mut s.column, &mut s.fft, true);
                let j = offset(k) - first;
                for (row, z) in strip.iter_mut().zip(s.column.drain(..)) {
                    row[j] = z.re;
                    if k > 0 && 2 * k < n {
                        row[j + 1] = z.im;
                    }
                }
            }
        });
        each_row(data, n, workers, |_, row, s| {
            let s = &mut s.line;
            s.column.clear();
            let mut take = |i: usize| core::mem::replace(&mut row[i], Float::zero(w));
            for k in 0..b {
                let re = take(offset(k));
                let im = if k > 0 && 2 * k < n {
                    take(offset(k) + 1)
                } else {
                    Float::zero(w)
                };
                s.column.push(C::new(re, im));
            }
            self.row
                .inverse_prepared::<PAR>(&mut s.column, &mut s.samples, &mut s.fft);
            for (x, mut v) in row.iter_mut().zip(s.samples.drain(..)) {
                v.round_assign(self.precision, Nearest).unwrap();
                *x = v;
            }
        });
        Ok(())
    }
}
