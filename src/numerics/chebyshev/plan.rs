//! Reusable cosine grids and transforms.
use super::*;
use crate::{DctPlan, FftPlan};

enum Transform {
    Roots(DctPlan),
    Lobatto(FftPlan),
}

/// Reusable Chebyshev grid on a finite interval. The nodes and transform
/// phases are computed once. [`Self::new`] uses interior nodes and
/// [`Self::lobatto`] includes both endpoints. Analysis and synthesis
/// take O(n log n) work and linear space for n nodes.
///
/// ```
/// use puremp::{ChebyshevPlan, Float, RoundingMode::Nearest};
/// let f = |v| Float::from_f64(v, 128, Nearest);
/// let plan = ChebyshevPlan::lobatto(9, &f(-1.), &f(1.), 128)?;
/// let values: Vec<_> = plan.nodes().iter().map(|x| x * x).collect();
/// let s = plan.interpolate_values(&values)?;
/// let slopes = plan.values(&s.derivative()?)?;
/// assert_eq!(slopes[8], f(2.));
/// let weights = plan.quadrature_weights()?;
/// assert_eq!(Float::checked_dot(&values, &weights, 128, Nearest)?, s.integral()?);
/// # Ok::<(), puremp::Error>(())
/// ```
pub struct ChebyshevPlan {
    domain: Domain,
    nodes: Vec<Float>,
    transform: Transform,
}

impl ChebyshevPlan {
    /// Interior roots of Tₙ. See [`ChebyshevSeries::interpolate`] for
    /// precision and domain requirements.
    pub fn new(order: usize, a: &Float, b: &Float, precision: u64) -> Result<Self> {
        Self::build(order, a, b, precision, false)
    }

    /// Chebyshev–Lobatto nodes (the extrema of Tₙ₋₁), with both endpoints
    /// represented exactly. The order must be at least two. These nodes
    /// also give the Clenshaw–Curtis quadrature rule.
    pub fn lobatto(order: usize, a: &Float, b: &Float, precision: u64) -> Result<Self> {
        Self::build(order, a, b, precision, true)
    }

    fn build(n: usize, a: &Float, b: &Float, p: u64, lobatto: bool) -> Result<Self> {
        if lobatto && n < 2 {
            return Err(Error::Domain);
        }
        let w = working(n, mapping_bits(a, b, p)?, 0)?;
        let domain = Domain::new(a, b, p, w)?;
        let mut nodes = buffer(n)?;
        if lobatto {
            nodes.push(a.checked_round(w, Nearest)?);
        }
        for t in cosine_nodes(if lobatto { n - 2 } else { n }, w, lobatto)? {
            let x = domain.map(&t)?;
            if nodes.last().is_some_and(|prev| prev >= &x) {
                return Err(Error::NoConvergence);
            }
            nodes.push(x);
        }
        let transform = if lobatto {
            nodes.push(b.checked_round(w, Nearest)?);
            Transform::Lobatto(FftPlan::new(2 * (n - 1), w)?)
        } else {
            Transform::Roots(DctPlan::new(n, w)?)
        };
        Ok(Self {
            domain,
            nodes,
            transform,
        })
    }

    /// Number of grid points, including both endpoints on a Lobatto grid.
    pub fn order(&self) -> usize {
        self.nodes.len()
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.domain.precision
    }

    /// The interpolation interval in ascending order.
    pub fn interval(&self) -> (&Float, &Float) {
        (&self.domain.a, &self.domain.b)
    }

    /// Grid points in ascending order, including guard bits.
    pub fn nodes(&self) -> &[Float] {
        &self.nodes
    }

    /// Sample a function at each node in order, stopping on the first error.
    pub fn interpolate<T: Evaluation<Float>>(
        &self,
        mut f: impl FnMut(&Float) -> T,
    ) -> Result<ChebyshevSeries> {
        self.analyze::<false>(
            self.nodes
                .iter()
                .map(|x| sample(f(x)))
                .collect::<Result<_>>()?,
        )
    }

    /// As [`Self::interpolate`], with parallel sampling and transform.
    /// Errors are reported in node order. Later callbacks may run after an error.
    #[cfg(feature = "parallel")]
    pub fn interpolate_parallel<T: Evaluation<Float>>(
        &self,
        f: impl Fn(&Float) -> T + Sync,
    ) -> Result<ChebyshevSeries> {
        self.analyze::<true>(crate::parallel::try_map(&self.nodes, |x| sample(f(x)))?)
    }

    /// Interpolate one finite value per node in ascending node order.
    /// A length mismatch gives [`Error::Domain`].
    pub fn interpolate_values(&self, values: &[Float]) -> Result<ChebyshevSeries> {
        if values.len() != self.order() {
            return Err(Error::Domain);
        }
        for x in values {
            check(x)?;
        }
        self.analyze::<false>(values.to_vec())
    }

    fn analyze<const PAR: bool>(&self, mut values: Vec<Float>) -> Result<ChebyshevSeries> {
        values.reverse();
        let w = self.domain.half.precision();
        let mut coefficients = match &self.transform {
            Transform::Roots(plan) => {
                #[cfg(feature = "parallel")]
                if PAR {
                    plan.dct_parallel(&values)?
                } else {
                    plan.dct(&values)?
                }
                #[cfg(not(feature = "parallel"))]
                plan.dct(&values)?
            }
            Transform::Lobatto(plan) => dct_one::<PAR>(plan, values)?,
        };
        let n = self.order();
        // The type-I cosine sum counts each interior sample twice.
        let lobatto = matches!(self.transform, Transform::Lobatto(_));
        let scale = Float::from_int(&Int::from(n - usize::from(lobatto)), w, Nearest);
        let (edge, inner) = if lobatto {
            (scale.ldexp(1), scale)
        } else {
            (scale.clone(), scale.ldexp(-1))
        };
        for (k, c) in coefficients.iter_mut().enumerate() {
            let divisor = if k == 0 || (lobatto && k + 1 == n) {
                &edge
            } else {
                &inner
            };
            *c = c.checked_div(divisor, w, Nearest)?;
        }
        Ok(ChebyshevSeries {
            domain: self.domain.clone(),
            coefficients,
        })
    }

    /// Evaluate a polynomial on the entire grid at the plan's precision.
    /// The series must use the same interval and have at most as many
    /// coefficients as grid points. Shorter series are zero-padded.
    pub fn values(&self, series: &ChebyshevSeries) -> Result<Vec<Float>> {
        if series.interval() != self.interval() || series.order() > self.order() {
            return Err(Error::Domain);
        }
        let mut c = series.coefficients.clone();
        c.resize(self.order(), Float::zero(self.domain.half.precision()));
        let mut values = self.synthesize(c)?;
        for x in &mut values {
            x.round_assign(self.precision(), Nearest)?;
        }
        Ok(values)
    }

    // Invert the coefficient scaling before applying the cosine transform.
    fn synthesize(&self, mut c: Vec<Float>) -> Result<Vec<Float>> {
        let n = self.order();
        let w = self.domain.half.precision();
        let mut out = match &self.transform {
            Transform::Roots(plan) => {
                let m = Float::from_int(&Int::from(n), w, Nearest);
                let half = m.ldexp(-1);
                for (k, x) in c.iter_mut().enumerate() {
                    *x = x.checked_mul(if k == 0 { &m } else { &half }, w, Nearest)?;
                }
                plan.idct(&c)?
            }
            Transform::Lobatto(plan) => {
                for x in &mut c[1..n - 1] {
                    x.checked_ldexp_assign(-1)?;
                }
                dct_one::<false>(plan, c)?
            }
        };
        out.reverse();
        Ok(out)
    }

    /// Weights for the ordinary integral on the interpolation interval.
    /// Gives Fejér's first rule on an interior grid and Clenshaw–Curtis
    /// weights on a Lobatto grid. Pair them with [`Self::nodes`] in order.
    /// The weights retain guard bits for repeated [`Float::checked_dot`] calls.
    pub fn quadrature_weights(&self) -> Result<Vec<Float>> {
        let n = self.order();
        let w = self.domain.half.precision();
        let closed = matches!(self.transform, Transform::Lobatto(_));
        let m = Float::from_int(&Int::from(n - usize::from(closed)), w, Nearest);
        let factor = self.domain.half.ldexp(1).checked_div(&m, w, Nearest)?;
        // Transpose the analysis map and apply it to the exact moments
        // of Tₖ. The endpoint rows of DCT-I have half weight.
        let mut c = vec![Float::zero(w); n];
        c[0] = factor.clone();
        for k in (2..n).step_by(2) {
            let den = Float::from_int(&Int::from_u128((k as u128).pow(2) - 1), w, Nearest);
            c[k] = -factor.checked_div(&den, w, Nearest)?;
            if !closed || k + 1 != n {
                c[k].checked_ldexp_assign(1)?;
            }
        }
        let mut weights = self.synthesize(c)?;
        if closed {
            weights[0].checked_ldexp_assign(-1)?;
            weights[n - 1].checked_ldexp_assign(-1)?;
        }
        for i in 0..n / 2 {
            let avg = (&weights[i] + &weights[n - 1 - i]).ldexp(-1);
            weights[i] = avg.clone();
            weights[n - 1 - i] = avg;
        }
        Ok(weights)
    }
}

// Unscaled DCT-I via the real transform of an even extension. The two
// endpoints occur once and all intervening samples occur twice.
pub(super) fn dct_one<const PAR: bool>(
    plan: &FftPlan,
    mut values: Vec<Float>,
) -> Result<Vec<Float>> {
    let n = values.len();
    values
        .try_reserve_exact(n - 2)
        .map_err(|_| Error::ResourceLimit)?;
    for i in (1..n - 1).rev() {
        values.push(values[i].clone());
    }
    #[cfg(feature = "parallel")]
    let bins = if PAR {
        plan.rfft_parallel(&values)?
    } else {
        plan.rfft(&values)?
    };
    #[cfg(not(feature = "parallel"))]
    let bins = plan.rfft(&values)?;
    Ok(bins.into_iter().map(|z| z.re).collect())
}
