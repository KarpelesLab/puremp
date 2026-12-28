//! Polynomial interpolation in the Chebyshev basis.
use super::{
    Evaluation,
    gaussian::{buffer, cosine_nodes, mapping_bits, working},
    optimize::check,
};
use crate::{Error, Float, FloatScratch, Int, Result, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};

mod adaptive;
mod calculus;
mod plan;
pub use plan::ChebyshevPlan;

#[derive(Clone, Debug, PartialEq)]
struct Domain {
    a: Float,
    b: Float,
    center: Float,
    half: Float,
    precision: u64,
}

impl Domain {
    fn new(a: &Float, b: &Float, precision: u64, w: u64) -> Result<Self> {
        let half = b.checked_sub(a, w, Nearest)?.checked_ldexp(-1)?;
        let center = a.checked_add(&half, w, Nearest)?;
        Ok(Self {
            a: a.clone(),
            b: b.clone(),
            center,
            half,
            precision,
        })
    }

    fn coordinate(&self, x: &Float) -> Result<Float> {
        check(x)?;
        if x < &self.a || x > &self.b {
            return Err(Error::Domain);
        }
        let w = self.half.precision();
        if x == &self.a || x == &self.b {
            return Ok(Float::from_f64(
                if x == &self.a { -1. } else { 1. },
                w,
                Nearest,
            ));
        }
        x.checked_sub(&self.center, w, Nearest)?
            .checked_div(&self.half, w, Nearest)
    }

    fn map(&self, t: &Float) -> Result<Float> {
        let w = self.half.precision();
        let x = t.checked_fma(&self.half, &self.center, w, Nearest)?;
        if x <= self.a || x >= self.b {
            return Err(Error::NoConvergence);
        }
        Ok(x)
    }
}

/// A real polynomial interpolant on a finite interval `[a, b]`.
///
/// With `t = (2x − a − b)/(b − a)` the polynomial is
/// `Σ c[k] Tₖ(t)`, where `Tₖ(cos θ) = cos(kθ)`. The constant term
/// is `c[0]` in full. An order of n means n coefficients and degree at
/// most n−1. Coefficients retain guard bits. Evaluation, differentiation
/// and integration each take linear time and use no further samples.
///
/// The series approximates the sampled function. Increase the order to
/// check interpolation error, especially when differentiating, and the
/// precision to check roundoff. Neither error is certified.
///
/// ```
/// use puremp::{ChebyshevSeries, Float, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let p = ChebyshevSeries::interpolate(8, &f(0.), &f(3.), 96, |x| x * x)?;
/// assert_eq!(p.eval(&f(2.))?, f(4.));
/// assert_eq!(p.derivative()?.eval(&f(1.5))?, f(3.));
/// assert_eq!(p.integral()?, f(9.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevSeries {
    domain: Domain,
    coefficients: Vec<Float>,
}

fn sample(value: impl Evaluation<Float>) -> Result<Float> {
    let value = value.evaluate()?;
    check(&value)?;
    Ok(value)
}

impl ChebyshevSeries {
    /// Samples `f` in ascending order at the `order` interior roots of
    /// Tₙ mapped onto `[a, b]`. Use `x.precision()` in the callback to
    /// preserve guard bits. The callback can return a [`Float`] or a
    /// [`crate::Result`]. The first error stops sampling.
    ///
    /// Requires positive order and precision and finite endpoints with
    /// `a < b`. Invalid inputs and nonfinite samples give [`Error::Domain`].
    /// As in other numerical routines, a stored binary exponent of
    /// magnitude 2⁵⁶ or more gives [`Error::Overflow`]. Precision and storage
    /// limits follow [`crate::GaussRule::chebyshev_first`] and [`crate::dct`].
    /// Indistinguishable nodes give [`Error::NoConvergence`].
    pub fn interpolate<T: Evaluation<Float>>(
        order: usize,
        a: &Float,
        b: &Float,
        precision: u64,
        f: impl FnMut(&Float) -> T,
    ) -> Result<Self> {
        ChebyshevPlan::new(order, a, b, precision)?.interpolate(f)
    }

    /// Interpolates at both endpoints and the interior extrema of
    /// Tₙ₋₁. Requires at least two samples. See [`ChebyshevPlan::lobatto`].
    pub fn interpolate_lobatto<T: Evaluation<Float>>(
        order: usize,
        a: &Float,
        b: &Float,
        precision: u64,
        f: impl FnMut(&Float) -> T,
    ) -> Result<Self> {
        ChebyshevPlan::lobatto(order, a, b, precision)?.interpolate(f)
    }

    /// As [`Self::interpolate`], with parallel sampling and transform.
    /// Deterministic callbacks give the same coefficients. Later callbacks
    /// may run after an error. Errors are reported in ascending node order.
    #[cfg(feature = "parallel")]
    pub fn interpolate_parallel<T: Evaluation<Float>>(
        order: usize,
        a: &Float,
        b: &Float,
        precision: u64,
        f: impl Fn(&Float) -> T + Sync,
    ) -> Result<Self> {
        ChebyshevPlan::new(order, a, b, precision)?.interpolate_parallel(f)
    }

    /// Constructs a series directly from coefficients of T₀, T₁, …
    /// in increasing order, with a full constant term. The input must
    /// be nonempty and finite. Trailing zeros are retained.
    pub fn from_coefficients(
        coefficients: &[Float],
        a: &Float,
        b: &Float,
        precision: u64,
    ) -> Result<Self> {
        let mut bits = mapping_bits(a, b, precision)?;
        for c in coefficients {
            check(c)?;
            bits = bits.max(c.precision());
        }
        let w = working(coefficients.len(), bits, 0)?;
        let domain = Domain::new(a, b, precision, w)?;
        let coefficients = coefficients
            .iter()
            .map(|x| x.checked_round(w, Nearest))
            .collect::<Result<_>>()?;
        Ok(Self {
            domain,
            coefficients,
        })
    }

    /// Number of coefficients, including any trailing zeros.
    pub fn order(&self) -> usize {
        self.coefficients.len()
    }

    /// Output precision of [`Self::eval`] and [`Self::integral`] in bits.
    pub fn precision(&self) -> u64 {
        self.domain.precision
    }

    /// The closed interpolation interval, in ascending order.
    pub fn interval(&self) -> (&Float, &Float) {
        (&self.domain.a, &self.domain.b)
    }

    /// Coefficients in increasing degree order, including guard bits.
    pub fn coefficients(&self) -> &[Float] {
        &self.coefficients
    }

    /// Evaluates the series by Clenshaw's recurrence. Nonfinite arguments
    /// and arguments outside the interpolation interval give [`Error::Domain`].
    pub fn eval(&self, x: &Float) -> Result<Float> {
        let t = self.domain.coordinate(x)?;
        let w = self.domain.half.precision();
        if self.order() == 1 {
            return self.coefficients[0].checked_round(self.precision(), Nearest);
        }
        if x == &self.domain.b {
            return Float::checked_sum(&self.coefficients, self.precision(), Nearest);
        }
        if x == &self.domain.a {
            let mut terms = self.coefficients.clone();
            for x in terms.iter_mut().skip(1).step_by(2) {
                x.neg_assign();
            }
            return Float::checked_sum(&terms, self.precision(), Nearest);
        }
        let twice = t.checked_ldexp(1)?;
        let (mut b1, mut b2) = (Float::zero(w), Float::zero(w));
        let mut diff = Float::zero(w);
        let mut scratch = FloatScratch::new();
        for c in self.coefficients[1..].iter().rev() {
            scratch.sub_into(&mut diff, c, &b2, Nearest)?;
            scratch.fma_into(&mut b2, &twice, &b1, &diff, Nearest)?;
            core::mem::swap(&mut b1, &mut b2);
        }
        let constant = self.coefficients[0].checked_sub(&b2, w, Nearest)?;
        t.checked_fma(&b1, &constant, self.domain.precision, Nearest)
    }

    /// Differentiates with respect to `x`, preserving the interval and
    /// output precision. A constant gives an order-one zero series.
    pub fn derivative(&self) -> Result<Self> {
        let w = self.domain.half.precision();
        let zero = Float::zero(w);
        let mut coefficients = vec![zero.clone(); (self.order() - 1).max(1)];
        // d[k-1] = d[k+1] + 2k c[k], with the final d[0] halved.
        for k in (1..self.order()).rev() {
            let twice = Float::from_int(&Int::from(2 * k), w, Nearest);
            let tail = coefficients.get(k + 1).unwrap_or(&zero);
            coefficients[k - 1] = twice.checked_fma(&self.coefficients[k], tail, w, Nearest)?;
        }
        coefficients[0].checked_ldexp_assign(-1)?;
        for c in &mut coefficients {
            *c = c.checked_div(&self.domain.half, w, Nearest)?;
        }
        Ok(Self {
            coefficients,
            domain: self.domain.clone(),
        })
    }

    /// Computes the ordinary, unweighted definite integral of the polynomial
    /// from `a` to `b`. Only even-degree coefficients contribute.
    pub fn integral(&self) -> Result<Float> {
        let w = self.domain.half.precision();
        let mut terms = Vec::with_capacity(self.order().div_ceil(2));
        terms.push(self.coefficients[0].clone());
        for k in (2..self.order()).step_by(2) {
            // The mean of T_k on [-1,1] for even k is 1/(1-k²).
            let den = Float::from_int(&Int::from_u128((k as u128).pow(2) - 1), w, Nearest);
            terms.push(-self.coefficients[k].checked_div(&den, w, Nearest)?);
        }
        let mean = Float::checked_sum(&terms, w, Nearest)?;
        mean.checked_mul(
            &self.domain.half.checked_ldexp(1)?,
            self.domain.precision,
            Nearest,
        )
    }
}
