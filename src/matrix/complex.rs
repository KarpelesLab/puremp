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
        self.complex_product::<false, false>(rhs, p, mode)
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
        self.complex_product::<true, false>(rhs, p, mode)
    }

    /// Parallel [`Self::checked_complex_mul`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn checked_complex_mul_parallel(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.complex_product::<false, true>(rhs, p, mode)
    }

    /// Parallel [`Self::checked_adjoint_mul`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn checked_adjoint_mul_parallel(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.complex_product::<true, true>(rhs, p, mode)
    }

    fn complex_product<const ADJOINT: bool, const PAR: bool>(
        &self,
        rhs: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let (m, k) = if ADJOINT {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        };
        let n = rhs.cols;
        if k != rhs.rows
            || p == 0
            || self
                .data
                .iter()
                .chain(&rhs.data)
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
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
        let fill = |range: core::ops::Range<usize>, out: &mut Vec<C>| -> Result<()> {
            for index in range {
                let (i, j) = (index / n, index % n);
                let col = rhs.data[j..].iter().step_by(n);
                let z = if ADJOINT {
                    C::dot_pairs::<true>(self.data[i..].iter().step_by(m).zip(col), p, mode)?
                } else {
                    C::dot_pairs::<false>(self.data[i * k..(i + 1) * k].iter().zip(col), p, mode)?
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
}
