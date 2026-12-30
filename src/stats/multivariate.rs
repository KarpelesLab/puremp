//! Gaussian densities and sampling with a cached Cholesky factor.
use super::*;
use crate::{
    Matrix,
    linalg::{Cholesky, cholesky},
};
use alloc::borrow::Cow;

/// A nonsingular multivariate normal distribution. Components are in
/// the same order as rows and columns of the covariance matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct MultivariateNormal {
    mean: Vec<Float>,
    covariance: Matrix<Float>,
    factor: Cholesky,
}

impl MultivariateNormal {
    /// Constructs a distribution with at least one component and a
    /// symmetric positive definite covariance. Caches a Cholesky factor
    /// with guard bits. Requests above this precision recompute the factor.
    pub fn new(mean: Vec<Float>, covariance: Matrix<Float>) -> Result<Self> {
        if mean.is_empty() || covariance.rows() != mean.len() || !covariance.is_square() {
            return Err(Error::Domain);
        }
        let w = working(1, mean.iter().chain(covariance.as_slice()))?.max(96);
        let factor = cholesky(&covariance, w + 8)?;
        Ok(Self {
            mean,
            covariance,
            factor,
        })
    }

    /// Expected values of the components.
    pub fn mean(&self) -> &[Float] {
        &self.mean
    }
    /// Stored covariance, before factorization.
    pub fn covariance(&self) -> &Matrix<Float> {
        &self.covariance
    }

    fn factor(&self, w: u64) -> Result<Cow<'_, Cholesky>> {
        if w <= self.factor.l.get(0, 0).precision() {
            Ok(Cow::Borrowed(&self.factor))
        } else {
            Ok(Cow::Owned(cholesky(&self.covariance, w)?))
        }
    }

    fn density(&self, x: &[Float], bits: u64, log: bool) -> Result<Float> {
        if x.len() != self.mean.len() {
            return Err(Error::Domain);
        }
        let w = working(
            bits,
            x.iter().chain(&self.mean).chain(self.covariance.as_slice()),
        )?
        .max(96);
        let factor = self.factor(w)?;
        // z = L^{-1}(x - μ). Its squared norm is the Mahalanobis
        // distance squared. Form neither a determinant nor an inverse.
        let mut z = Vec::with_capacity(x.len());
        let mut terms = Vec::with_capacity(x.len() + 2);
        for (i, xi) in x.iter().enumerate() {
            let mut residual = xi.checked_sub(&self.mean[i], w, Nearest)?;
            for (j, y) in z.iter().enumerate() {
                residual = factor
                    .l
                    .get(i, j)
                    .neg()
                    .checked_fma(y, &residual, w, Nearest)?;
            }
            let diagonal = factor.l.get(i, i);
            z.push(residual.checked_div(diagonal, w, Nearest)?);
            terms.push(diagonal.checked_ln(w, Nearest)?.checked_ldexp(1)?);
        }
        terms.push(Float::checked_dot(&z, &z, w, Nearest)?);
        terms.push(
            num(x.len(), w)
                * Float::checked_pi(w, Nearest)?
                    .checked_ldexp(1)?
                    .checked_ln(w, Nearest)?,
        );
        let value = Float::checked_sum(&terms, w, Nearest)?
            .neg()
            .checked_ldexp(-1)?;
        if log {
            value.checked_round(bits, Nearest)
        } else {
            value.checked_exp(bits, Nearest)
        }
    }

    /// Estimated natural log density via triangular substitution.
    pub fn logpdf(&self, x: &[Float], bits: u64) -> Result<Float> {
        self.density(x, bits, true)
    }
    /// Estimated joint density.
    pub fn pdf(&self, x: &[Float], bits: u64) -> Result<Float> {
        self.density(x, bits, false)
    }

    /// Correlates independent Box–Muller draws using the Cholesky factor.
    pub fn sample(&self, bits: u64, rng: &mut impl crate::RandomSource) -> Result<Vec<Float>> {
        let w = working(bits, self.mean.iter().chain(self.covariance.as_slice()))?.max(96);
        let factor = self.factor(w)?;
        let normal = Normal::standard(w)?;
        let mut z = Vec::with_capacity(self.mean.len());
        while z.len() < self.mean.len() {
            let (a, b) = normal.sample_pair(w, rng)?;
            z.push(a);
            if z.len() < self.mean.len() {
                z.push(b);
            }
        }
        self.mean
            .iter()
            .enumerate()
            .map(|(i, mu)| {
                let mut x = mu.clone();
                for (j, t) in z[..=i].iter().enumerate() {
                    x = t.checked_fma(factor.l.get(i, j), &x, w, Nearest)?;
                }
                x.checked_round(bits, Nearest)
            })
            .collect()
    }

    /// Maximum likelihood estimates from a matrix of independent observation
    /// rows. Uses the population covariance (divisor n). Requires more rows
    /// than columns, full centered column rank and a positive definite
    /// covariance at the requested precision.
    pub fn fit_mle(observations: &Matrix<Float>, bits: u64) -> Result<Self> {
        let (n, d) = (observations.rows(), observations.cols());
        if n <= d || d == 0 {
            return Err(Error::Domain);
        }
        let w = working(bits, observations.as_slice())?.max(96);
        let mut mean = Vec::with_capacity(d);
        let mut columns = Vec::with_capacity(d);
        for j in 0..d {
            let xs: Vec<_> = (0..n).map(|i| observations.get(i, j).clone()).collect();
            mean.push(average(&xs, w)?.checked_round(bits, Nearest)?);
            columns.push(centered(&xs, w)?.collect::<Vec<_>>());
        }
        let mut cov = Matrix::zeros_with_precision(d, d, bits);
        let divisor = num(n, w);
        for i in 0..d {
            for j in 0..=i {
                let c = Float::checked_dot(&columns[i], &columns[j], w, Nearest)?
                    .checked_div(&divisor, bits, Nearest)?;
                cov.set(i, j, c.clone());
                cov.set(j, i, c);
            }
        }
        // A singular sample may appear positive definite after rounding
        // its covariance. Check the centered design before that rounding.
        let centered = Matrix::new(d, n, columns.into_iter().flatten().collect()).into_transpose();
        rank_qr::<false>(&centered, w)?;
        Self::new(mean, cov)
    }
}

// Compare each pivot with its original column scale. This also detects
// a constant predictor after centering without an absolute threshold.
pub(super) fn rank_qr<const PAR: bool>(x: &Matrix<Float>, w: u64) -> Result<crate::linalg::Qr> {
    #[cfg(feature = "parallel")]
    let qr = if PAR {
        crate::linalg::qr_parallel(x, w)?
    } else {
        crate::linalg::qr(x, w)?
    };
    #[cfg(not(feature = "parallel"))]
    let qr = crate::linalg::qr(x, w)?;
    for j in 0..x.cols() {
        let scale = (0..x.rows())
            .map(|i| x.get(i, j).abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .ok_or(Error::Domain)?;
        if qr.r.get(j, j).abs() <= scale.checked_ldexp(12 - w as i64)? {
            return Err(Error::Domain);
        }
    }
    Ok(qr)
}
