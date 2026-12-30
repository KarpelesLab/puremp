//! Complex dot products over borrowed rows and columns.
use super::Matrix;
use crate::{Complex, Error, Float, Result, RoundingMode};
use alloc::vec::Vec;

type C = Complex<Float>;

impl Matrix<C> {
    /// Matrix product of finite complex floats. Rounds the exact
    /// real and imaginary parts of each output entry independently
    /// to the requested precision. A zero inner dimension gives zeros.
    ///
    /// Mismatched dimensions, zero precision and nonfinite entries
    /// give [`Error::Domain`]. Precision at least 2³⁰ bits gives
    /// [`Error::ResourceLimit`]. An unrepresentable output exponent
    /// or dimension product gives [`Error::Overflow`].
    pub fn checked_complex_mul(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        self.complex_product::<false, false, false>(rhs, p, mode)
    }

    /// Computes `self* rhs`, where `*` denotes the conjugate transpose.
    /// The inputs must have equal row counts. Computes column inner
    /// products directly, without storing an adjoint matrix. Precision
    /// and errors follow [`Self::checked_complex_mul`].
    ///
    /// Pass the same matrix twice for a Gram matrix. Each component
    /// rounds independently, so rounding toward positive or negative
    /// infinity may lose Hermitian symmetry.
    ///
    /// ```
    /// use puremp::{Matrix, Complex, Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// let a = Matrix::from_rows(vec![vec![
    ///     Complex::new(f(1.), f(2.)), Complex::new(f(3.), f(1.))
    /// ]]);
    /// let gram = a.checked_adjoint_mul(&a, 80, Nearest)?;
    /// assert_eq!(gram.get(0,1), &Complex::new(f(5.), f(-5.)));
    /// assert_eq!(gram, gram.adjoint());
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_adjoint_mul(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        self.complex_product::<true, false, false>(rhs, p, mode)
    }

    /// Computes `self rhs*`, where `*` denotes conjugate transpose.
    /// The inputs must have equal column counts. No transpose is
    /// allocated. Passing the same matrix twice computes a row Gram
    /// matrix. Precision and errors follow [`Self::checked_complex_mul`].
    pub fn checked_mul_adjoint(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        self.complex_product::<false, true, false>(rhs, p, mode)
    }

    /// Parallel [`Self::checked_mul_adjoint`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn checked_mul_adjoint_parallel(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.complex_product::<false, true, true>(rhs, p, mode)
    }

    /// Parallel [`Self::checked_complex_mul`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn checked_complex_mul_parallel(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.complex_product::<false, false, true>(rhs, p, mode)
    }

    /// Parallel [`Self::checked_adjoint_mul`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn checked_adjoint_mul_parallel(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.complex_product::<true, false, true>(rhs, p, mode)
    }

    fn complex_product<const LEFT: bool, const RIGHT: bool, const PAR: bool>(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let (m, k) = if LEFT {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        };
        let (other_k, n) = if RIGHT {
            (rhs.cols, rhs.rows)
        } else {
            (rhs.rows, rhs.cols)
        };
        let same = core::ptr::eq(self, rhs);
        let invalid = |a: &Self| {
            a.data
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        };
        if k != other_k || p == 0 || invalid(self) || (!same && invalid(rhs)) {
            return Err(Error::Domain);
        }
        if p >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let len = m.checked_mul(n).ok_or(Error::Overflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| Error::ResourceLimit)?;
        if len == 0 || k == 0 {
            data.resize_with(len, || C::new(Float::zero(p), Float::zero(p)));
            return Ok(Self::new(m, n, data));
        }
        if (LEFT || RIGHT) && same {
            return self.gram::<RIGHT, PAR>(m, k, p, mode, data);
        }
        let fill = |range: core::ops::Range<usize>, out: &mut Vec<C>| -> Result<()> {
            for index in range {
                let (i, j) = (index / n, index % n);
                let z = if RIGHT {
                    C::checked_inner_product(
                        &rhs.data[j * k..(j + 1) * k],
                        &self.data[i * k..(i + 1) * k],
                        p,
                        mode,
                    )?
                } else {
                    let col = rhs.data[j..].iter().step_by(n);
                    if LEFT {
                        C::dot_pairs::<true>(self.data[i..].iter().step_by(m).zip(col), p, mode)?
                    } else {
                        C::dot_pairs::<false>(
                            self.data[i * k..(i + 1) * k].iter().zip(col),
                            p,
                            mode,
                        )?
                    }
                };
                out.push(z);
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        if PAR {
            let grain = 1024usize.div_ceil(k);
            if crate::parallel::workers(len, grain) > 1 {
                let parts = crate::parallel::chunks(len, grain, |range| {
                    let mut part = Vec::with_capacity(range.len());
                    fill(range, &mut part)?;
                    Ok::<_, Error>(part)
                });
                for part in parts {
                    data.extend(part?);
                }
                return Ok(Self::new(m, n, data));
            }
        }
        fill(0..len, &mut data)?;
        Ok(Self::new(m, n, data))
    }

    // The caller has validated dimensions, inputs, and output capacity.
    // Each job owns the diagonal and both halves of one triangular row.
    fn gram<const ROWS: bool, const PAR: bool>(
        &self,
        n: usize,
        k: usize,
        p: u64,
        mode: RoundingMode,
        mut data: Vec<C>,
    ) -> Result<Self> {
        data.resize_with(n * n, || C::new(Float::zero(p), Float::zero(p)));
        let line = |i: usize| {
            let (start, stride) = if ROWS { (i * k, 1) } else { (i, n) };
            self.data[start..].iter().step_by(stride).take(k)
        };
        let row = |i: usize| -> Result<_> {
            let re = C::norm_iter(line(i), p, mode, false)?;
            // Each imaginary term cancels its opposite, even for zeros.
            let im = if mode == RoundingMode::TowardNegative {
                Float::neg_zero(p)
            } else {
                Float::zero(p)
            };
            let mut pairs = Vec::with_capacity(i);
            for j in 0..i {
                let (left, right) = if ROWS { (j, i) } else { (i, j) };
                pairs.push(C::inner_pair(line(left).zip(line(right)), p, mode)?);
            }
            Ok((i, C::new(re, im), pairs))
        };
        let mut write = |(i, diagonal, pairs): (usize, C, Vec<(C, C)>)| {
            data[i * n + i] = diagonal;
            for (j, (lower, upper)) in pairs.into_iter().enumerate() {
                data[i * n + j] = lower;
                data[j * n + i] = upper;
            }
        };
        #[cfg(feature = "parallel")]
        if PAR {
            let grain = 2048usize.div_ceil(n * k);
            if crate::parallel::workers(n, grain) > 1 {
                // Pair short and long rows to balance per-worker work.
                let parts = crate::parallel::chunks(n, grain, |range| {
                    range
                        .map(|r| row(if r % 2 == 0 { r / 2 } else { n - 1 - r / 2 }))
                        .collect::<Result<Vec<_>>>()
                });
                for part in parts {
                    for completed in part? {
                        write(completed);
                    }
                }
                return Ok(Self::new(n, n, data));
            }
        }
        for i in 0..n {
            write(row(i)?);
        }
        Ok(Self::new(n, n, data))
    }
}
