//! Adaptive interpolation using nested Chebyshev–Lobatto grids.
use super::*;
use crate::{FftPlan, RoundingMode::TowardPositive, numerics::Estimate};

impl ChebyshevSeries {
    /// Approximate a smooth function on a finite interval, doubling the
    /// degree until the estimated uniform error meets an absolute tolerance.
    /// Start with nine Lobatto nodes (including both endpoints) and two
    /// off-grid probes. Each refinement samples only the new nodes, in
    /// ascending order. On success `evaluations` equals `value.order() + 2`.
    ///
    /// The estimate uses the change from the half-degree interpolant,
    /// residuals at the two probes and a rounding allowance based on the
    /// coefficient sum. It can miss unresolved oscillations or narrow
    /// features. It does not bound the error of a derivative.
    ///
    /// Requires positive finite tolerance and the inputs of
    /// [`Self::interpolate`]. [`Error::ResourceLimit`] means the next
    /// complete grid would exceed the budget, including when the initial
    /// budget is below eleven. Increase precision if rounding dominates.
    ///
    /// ```
    /// use puremp::{ChebyshevSeries, Float, RoundingMode::Nearest};
    /// let one = Float::from_f64(1., 128, Nearest);
    /// let fit = ChebyshevSeries::interpolate_adaptive(
    ///     &(-&one), &one, 128, &one.ldexp(-90), 131,
    ///     |x| x.checked_exp(x.precision(), Nearest),
    /// )?;
    /// assert_eq!(fit.evaluations, fit.value.order() + 2);
    /// assert!((fit.value.eval(&Float::zero(128))? - &one).abs() < one.ldexp(-90));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn interpolate_adaptive<T: Evaluation<Float>>(
        a: &Float,
        b: &Float,
        precision: u64,
        tolerance: &Float,
        max_evaluations: usize,
        mut f: impl FnMut(&Float) -> T,
    ) -> Result<Estimate<Self>> {
        adaptive::<false>(a, b, precision, tolerance, max_evaluations, |xs| {
            xs.iter().map(|x| sample(f(x))).collect()
        })
    }

    /// Parallel version of [`Self::interpolate_adaptive`]. Deterministic
    /// callbacks yield the same series and evaluation count. Callbacks
    /// in the current batch can continue after one returns an error.
    #[cfg(feature = "parallel")]
    pub fn interpolate_adaptive_parallel<T: Evaluation<Float>>(
        a: &Float,
        b: &Float,
        precision: u64,
        tolerance: &Float,
        max_evaluations: usize,
        f: impl Fn(&Float) -> T + Sync,
    ) -> Result<Estimate<Self>> {
        adaptive::<true>(a, b, precision, tolerance, max_evaluations, |xs| {
            crate::parallel::try_map(xs, |x| sample(f(x)))
        })
    }

    fn estimate(&self, probes: &[Float], samples: &[Float]) -> Result<Float> {
        let w = self.domain.half.precision();
        let magnitudes: Vec<_> = self.coefficients.iter().map(Float::abs).collect();
        // On a grid with half as many intervals, each T_k above the
        // cutoff aliases to T_(n-k). Both have magnitude at most one.
        let tail = &magnitudes[self.order() / 2 + 1..];
        let mut change = Float::checked_sum(tail, w, TowardPositive)?.ldexp(1);
        for (x, y) in probes.iter().zip(samples) {
            let residual = self.eval(x)?.checked_sub(y, w, Nearest)?.abs();
            if residual > change {
                change = residual;
            }
        }
        let roundoff = Float::checked_sum(&magnitudes, w, TowardPositive)?
            .checked_ldexp(-i128::from(self.precision()))?;
        change.checked_add(&roundoff, self.precision(), TowardPositive)
    }
}

fn adaptive<const PAR: bool>(
    a: &Float,
    b: &Float,
    precision: u64,
    tol: &Float,
    budget: usize,
    mut evaluate: impl FnMut(&[Float]) -> Result<Vec<Float>>,
) -> Result<Estimate<ChebyshevSeries>> {
    check(tol)?;
    if tol.is_zero() || tol.is_sign_negative() {
        return Err(Error::Domain);
    }
    let bits = mapping_bits(a, b, precision)?;
    if budget < 11 {
        return Err(Error::ResourceLimit);
    }
    // Fix the callback precision across levels, including reused samples.
    let w = working(budget, bits, 0)?;
    let domain = Domain::new(a, b, precision, w)?;
    let mut points = vec![a.checked_round(w, Nearest)?];
    for t in cosine_nodes(7, w, true)? {
        points.push(domain.map(&t)?);
    }
    points.push(b.checked_round(w, Nearest)?);
    let mut values = evaluate(&points)?;
    let num = |n| Float::from_f64(n, w, Nearest);
    // These normalized abscissas are outside every dyadic cosine grid.
    let probes = [
        domain.map(&(num(-1.) / num(3.)))?,
        domain.map(&(num(2.) / num(5.)))?,
    ];
    let probe_values = evaluate(&probes)?;
    loop {
        let n = values.len() - 1;
        let twice = n.checked_mul(2).ok_or(Error::ResourceLimit)?;
        let plan = FftPlan::new(twice, w)?;
        let mut c = plan::dct_one::<PAR>(&plan, values.iter().rev().cloned().collect())?;
        let shift = -i64::from(n.trailing_zeros());
        for (i, x) in c.iter_mut().enumerate() {
            x.checked_ldexp_assign(shift - i64::from(i == 0 || i == n))?;
        }
        let series = ChebyshevSeries {
            domain: domain.clone(),
            coefficients: c,
        };
        let error = series.estimate(&probes, &probe_values)?;
        if &error <= tol {
            return Ok(Estimate {
                value: series,
                error,
                evaluations: n + 3,
            });
        }
        if twice > budget - 3 {
            return Err(Error::ResourceLimit);
        }
        // The odd-index extrema on the finer grid are the roots of T_n.
        let mut added = cosine_nodes(n, w, false)?;
        for x in &mut added {
            *x = domain.map(x)?;
        }
        let new = evaluate(&added)?;
        let mut merged = buffer(twice + 1)?;
        let mut old = values.into_iter();
        for v in new {
            merged.push(old.next().unwrap());
            merged.push(v);
        }
        merged.push(old.next().unwrap());
        values = merged;
    }
}
