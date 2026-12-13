//! Adapters for solvers that request both a value and its Jacobian.
use super::{
    Evaluation, Float, Int, Nearest,
    optimize::{check, round},
};
use crate::{Dual, Error, Matrix, Result, dual};
use alloc::vec::Vec;
type Values = (Vec<Float>, Matrix<Float>);

/// Turn a dual-valued residual function into a callback for
/// [`super::solve_nonlinear`] or [`super::levenberg_marquardt`]. Each
/// solver evaluation costs one forward pass per input coordinate.
/// See [`dual::jacobian`] for input, output and determinism requirements.
pub fn automatic_jacobian(
    mut f: impl FnMut(&[Dual<Float>]) -> Vec<Dual<Float>>,
) -> impl FnMut(&[Float]) -> Result<Values> {
    move |x| dual::jacobian(&mut f, x)
}

/// As [`automatic_jacobian`], propagating independent forward seeds
/// concurrently through a shared, deterministic callback.
#[cfg(feature = "parallel")]
pub fn automatic_jacobian_parallel(
    f: impl Fn(&[Dual<Float>]) -> Vec<Dual<Float>> + Sync,
) -> impl Fn(&[Float]) -> Result<Values> {
    move |x| dual::jacobian_parallel(&f, x)
}

struct Differences {
    x: Vec<Float>,
    p: u64,
    w: u64,
}

impl Differences {
    fn new(x: &[Float], p: u64) -> Result<Self> {
        if p == 0 {
            return Err(Error::Domain);
        }
        x.iter().try_for_each(check)?;
        let w = p
            .max(x.iter().map(Float::precision).max().unwrap_or(0))
            .checked_add(p.div_ceil(2))
            .and_then(|v| v.checked_add(48))
            .ok_or(Error::Overflow)?;
        if w >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        Ok(Self {
            x: round(x, w),
            w,
            p,
        })
    }
    fn center<T: Evaluation<Vec<Float>>>(
        &self,
        mut f: impl FnMut(&[Float]) -> T,
    ) -> Result<Vec<Float>> {
        let y = f(&self.x).evaluate()?;
        y.iter().try_for_each(check)?;
        Ok(round(&y, self.p))
    }
    fn column<T: Evaluation<Vec<Float>>>(
        &self,
        i: usize,
        m: usize,
        mut f: impl FnMut(&[Float]) -> T,
    ) -> Result<Vec<Float>> {
        let mut x = self.x.clone();
        let mut scale = x[i].abs();
        let one = Float::from_int(&Int::ONE, self.w, Nearest);
        if scale < one {
            scale = one;
        }
        let delta = scale.checked_ldexp(-i128::from(self.p.div_ceil(2)) - 12)?;
        x[i] = &self.x[i] + &delta;
        let plus = x[i].clone();
        let upper = f(&x).evaluate()?;
        x[i] = &self.x[i] - &delta;
        let lower = f(&x).evaluate()?;
        if lower.len() != m || upper.len() != m {
            return Err(Error::Domain);
        }
        let width = plus - &x[i];
        upper
            .iter()
            .zip(lower)
            .map(|(a, b)| {
                check(a)?;
                check(&b)?;
                a.checked_sub(&b, self.w, Nearest)?
                    .checked_div(&width, self.p, Nearest)
            })
            .collect()
    }
    fn finish(&self, y: Vec<Float>, cols: Vec<Vec<Float>>) -> Result<Values> {
        let (n, m) = (self.x.len(), y.len());
        let mut data = Vec::new();
        data.try_reserve_exact(n.checked_mul(m).ok_or(Error::Overflow)?)
            .map_err(|_| Error::ResourceLimit)?;
        let mut cols = cols.into_iter().map(Vec::into_iter).collect::<Vec<_>>();
        for _ in 0..m {
            data.extend(cols.iter_mut().map(|c| c.next().unwrap()));
        }
        Ok((y, Matrix::new(m, n, data)))
    }
}

/// Estimate a function and Jacobian from `2n+1` calls using symmetric
/// differences. The step for column i is
/// `max(1, |xᵢ|) × 2^(-ceil(p/2)-12)`. Compute callback values at the
/// supplied input precision to retain guard bits through cancellation.
///
/// Assumes smoothness near x. This is an approximation sensitive to
/// scaling, numerical noise and singularities. Nonfinite outputs and
/// inconsistent row counts yield [`Error::Domain`].
pub fn finite_difference_jacobian<T: Evaluation<Vec<Float>>>(
    mut f: impl FnMut(&[Float]) -> T,
    x: &[Float],
    p: u64,
) -> Result<Values> {
    let d = Differences::new(x, p)?;
    let y = d.center(&mut f)?;
    let cols = (0..x.len())
        .map(|i| d.column(i, y.len(), &mut f))
        .collect::<Result<_>>()?;
    d.finish(y, cols)
}

/// As [`finite_difference_jacobian`], with parallel column evaluations.
/// The function must be deterministic. Callback errors are returned in
/// column order after all workers finish.
#[cfg(feature = "parallel")]
pub fn finite_difference_jacobian_parallel<T: Evaluation<Vec<Float>>>(
    f: impl Fn(&[Float]) -> T + Sync,
    x: &[Float],
    p: u64,
) -> Result<Values> {
    let d = Differences::new(x, p)?;
    let y = d.center(&f)?;
    let cols = crate::parallel::map_indices(x.len(), 1, |i| d.column(i, y.len(), &f))
        .into_iter()
        .collect::<Result<_>>()?;
    d.finish(y, cols)
}
