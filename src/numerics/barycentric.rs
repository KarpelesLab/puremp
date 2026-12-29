//! Polynomial and rational barycentric interpolation on real grids.
use super::{
    difference::{irregular_denominators, uniform_grid},
    gaussian::{buffer, working},
    optimize::check,
};
use crate::{Error, Float, FloatScratch, Int, Result, Ring, RoundingMode::Nearest};
use alloc::vec::Vec;

/// Interpolation on a strictly increasing grid by a single polynomial or
/// a Floater–Hormann blend of local polynomials. The domain is the closed
/// interval between the first and last nodes.
///
/// Both forms reproduce polynomials up to the chosen degree in exact
/// arithmetic. High degrees, uneven spacing and differentiation can all
/// amplify errors. In particular, raising the degree on an equally spaced
/// grid can cause large oscillations near the endpoints.
///
/// ```
/// use puremp::{BarycentricInterpolator, Float, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let x = [-2., -1., 0., 1.5, 3.].map(f);
/// let y = x.each_ref().map(|x| x * x);
/// let r = BarycentricInterpolator::floater_hormann(&x, &y, 2, 96)?;
/// assert_eq!(r.eval_with_derivative(&f(0.5))?, (f(0.25), f(1.)));
/// assert_eq!(r.derivative(&x[3])?, f(3.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BarycentricInterpolator {
    nodes: Vec<Float>,
    values: Vec<Float>,
    weights: Vec<Float>,
    degree: usize,
    precision: u64,
}

impl BarycentricInterpolator {
    /// Fit the polynomial of degree at most n−1 through n samples.
    /// Setup takes O(n²) operations, or O(n) on an equally spaced grid.
    /// Input requirements are as for [`Self::floater_hormann`].
    pub fn polynomial(nodes: &[Float], values: &[Float], precision: u64) -> Result<Self> {
        Self::floater_hormann(nodes, values, nodes.len().saturating_sub(1), precision)
    }

    /// Blend polynomials on consecutive windows of `degree + 1` nodes
    /// into a rational interpolant with no real poles in exact arithmetic.
    /// Setup takes O(n·(degree + 1)) operations and O(n) storage.
    /// On an equally spaced grid setup takes O(n) operations for any degree.
    ///
    /// Requires at least two strictly increasing nodes, one finite value
    /// per node, degree below the node count and positive output precision.
    /// Invalid inputs give [`Error::Domain`]. Stored binary exponents with
    /// magnitude at least 2⁵⁶ or unrepresentable products give [`Error::Overflow`].
    pub fn floater_hormann(
        nodes: &[Float],
        values: &[Float],
        degree: usize,
        precision: u64,
    ) -> Result<Self> {
        let n = nodes.len();
        if n < 2 || n != values.len() || degree >= n {
            return Err(Error::Domain);
        }
        let mut bits = precision;
        for x in nodes.iter().chain(values) {
            check(x)?;
            bits = bits.max(x.precision());
        }
        if nodes.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::Domain);
        }
        let w = working(n, precision, bits)?;
        let nodes = nodes
            .iter()
            .map(|x| x.checked_round(w, Nearest))
            .collect::<Result<Vec<_>>>()?;
        let weights = weights(&nodes, degree, w)?;
        Ok(Self {
            nodes,
            values: values.to_vec(),
            weights,
            degree,
            precision,
        })
    }

    /// Grid in ascending order, including the working precision guard bits.
    pub fn nodes(&self) -> &[Float] {
        &self.nodes
    }

    /// Degree of each polynomial in the blend.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Fit new sample values on the same grid without recomputing weights.
    /// The working precision stays fixed. Invalid input leaves the fit unchanged.
    pub fn set_values(&mut self, values: &[Float]) -> Result<()> {
        if values.len() != self.nodes.len() {
            return Err(Error::Domain);
        }
        for v in values {
            check(v)?;
        }
        self.values.clone_from_slice(values);
        Ok(())
    }

    /// Interpolate in O(n) work, or O(log n) at a grid node. An
    /// out-of-range point gives [`Error::Domain`]. A zero or wrongly
    /// signed denominator due to rounding gives [`Error::NoConvergence`].
    pub fn eval(&self, x: &Float) -> Result<Float> {
        Work::default().value(self, x)
    }

    /// First derivative in the original coordinate, including at nodes.
    pub fn derivative(&self, x: &Float) -> Result<Float> {
        Ok(self.eval_with_derivative(x)?.1)
    }

    /// Compute the interpolated value and its first derivative together.
    pub fn eval_with_derivative(&self, x: &Float) -> Result<(Float, Float)> {
        Work::default().compute::<true>(self, x, self.nearest(x)?)
    }

    /// Interpolate a batch in input order, sharing temporary storage.
    pub fn eval_many(&self, xs: &[Float]) -> Result<Vec<Float>> {
        let mut work = Work::default();
        xs.iter().map(|x| work.value(self, x)).collect()
    }

    /// As [`Self::eval_many`], with one workspace per parallel chunk.
    #[cfg(feature = "parallel")]
    pub fn eval_many_parallel(&self, xs: &[Float]) -> Result<Vec<Float>> {
        crate::parallel::map_init(xs, 8, Work::default, |work, x| work.value(self, x))
            .into_iter()
            .collect()
    }

    fn nearest(&self, x: &Float) -> Result<usize> {
        check(x)?;
        let i = self.nodes.partition_point(|node| node < x);
        if i == self.nodes.len() {
            return Err(Error::Domain);
        }
        if self.nodes[i] == *x {
            return Ok(i);
        }
        if i == 0 {
            return Err(Error::Domain);
        }
        let left = x.checked_sub(&self.nodes[i - 1], 64, Nearest)?;
        let right = self.nodes[i].checked_sub(x, 64, Nearest)?;
        Ok(if left <= right { i - 1 } else { i })
    }
}

// On a uniform grid, each window contributes binomial(d, j-i) up to a
// common factor. Sum a sliding window of n-d coefficients. Use symmetry
// to stop before the sum decreases and subtraction could lose accuracy.
fn uniform_weights(n: usize, d: usize, w: u64) -> Result<Vec<Float>> {
    let half = n.div_ceil(2);
    let mut weights = buffer(n)?;
    let mut coefficients = buffer(half.min(d + 1))?;
    let number = |k| Float::from_int(&Int::from(k), w, Nearest);
    let mut sum = Float::zero(w);
    for j in 0..half {
        if j <= d {
            let next = if j == 0 {
                number(1)
            } else {
                coefficients[j - 1]
                    .checked_mul(&number(d + 1 - j), w, Nearest)?
                    .checked_div(&number(j), w, Nearest)?
            };
            if n - d == 1 {
                sum = next.clone();
            } else {
                sum = sum.checked_add(&next, w, Nearest)?;
                if j >= n - d {
                    sum = sum.checked_sub(&coefficients[j - (n - d)], w, Nearest)?;
                }
            }
            coefficients.push(next);
        }
        weights.push(sum.clone());
    }
    for j in half..n {
        weights.push(weights[n - 1 - j].clone());
    }
    for value in weights.iter_mut().skip(1).step_by(2) {
        value.neg_assign();
    }
    Ok(weights)
}

// Remove a common binary scale before forming products. Subtract first
// so that translation of a narrow grid preserves the gaps between nodes.
fn weights(x: &[Float], d: usize, w: u64) -> Result<Vec<Float>> {
    let n = x.len();
    if d == 0 || uniform_grid(x, |a, b| a.checked_sub(b, w, Nearest))? {
        return uniform_weights(n, d, w);
    }
    let span = x[n - 1].checked_sub(&x[0], w, Nearest)?;
    let scale = i128::from(span.exponent().unwrap()) + i128::from(w);
    let gap = |a: &Float, b: &Float| a.checked_sub(b, w, Nearest)?.checked_ldexp(-scale);
    let one = x[0].one();
    if d == n - 1 {
        let mut weights = irregular_denominators(x, gap)?;
        for v in &mut weights {
            *v = one.checked_div(v, w, Nearest)?;
        }
        return Ok(weights);
    }

    // Each window containing j contributes a reciprocal product with
    // the same sign. Split that product at j and reuse both sides.
    let mut weights = buffer(n)?;
    let mut left = buffer(d + 1)?;
    for j in 0..n {
        left.clear();
        left.push(one.clone());
        for k in 1..=d.min(j) {
            left.push(left[k - 1].checked_mul(&gap(&x[j], &x[j - k])?, w, Nearest)?);
        }
        let mut right = one.clone();
        let mut sum = Float::zero(w);
        for k in 0..=d.min(n - 1 - j) {
            if k > 0 {
                right = right.checked_mul(&gap(&x[j + k], &x[j])?, w, Nearest)?;
            }
            if d - k <= j {
                let product = right.checked_mul(&left[d - k], w, Nearest)?;
                sum = sum.checked_add(&one.checked_div(&product, w, Nearest)?, w, Nearest)?;
            }
        }
        if j % 2 != 0 {
            sum.neg_assign();
        }
        weights.push(sum);
    }
    Ok(weights)
}

#[derive(Default)]
struct Work {
    scratch: FloatScratch,
    terms: Vec<Float>,
    offsets: Vec<Float>,
}

impl Work {
    fn value(&mut self, fit: &BarycentricInterpolator, x: &Float) -> Result<Float> {
        let j = fit.nearest(x)?;
        if x == &fit.nodes[j] {
            return fit.values[j].checked_round(fit.precision, Nearest);
        }
        Ok(self.compute::<false>(fit, x, j)?.0)
    }

    fn compute<const DERIV: bool>(
        &mut self,
        fit: &BarycentricInterpolator,
        x: &Float,
        j: usize,
    ) -> Result<(Float, Float)> {
        let n = fit.nodes.len();
        let w = fit.nodes[j].precision();
        let p = fit.precision;
        let base = &fit.values[j];
        let t = x.checked_sub(&fit.nodes[j], w, Nearest)?;
        // Multiply both barycentric sums by t = x - x_j and center
        // samples on y_j. The nearest term is now constant and the
        // formula stays regular even when x coincides with x_j.
        self.terms.resize(n, Float::zero(w));
        self.offsets.resize(n, Float::zero(w));
        let mut slopes = if DERIV && !t.is_zero() {
            buffer(n)?
        } else {
            Vec::new()
        };
        let mut distance = Float::zero(w);
        for i in 0..n {
            if i == j {
                self.terms[i] = Float::zero(w);
                self.offsets[i] = Float::zero(w);
                if DERIV && !t.is_zero() {
                    slopes.push(Float::zero(w));
                }
                continue;
            }
            let s = &mut self.scratch;
            s.sub_into(&mut distance, x, &fit.nodes[i], Nearest)?;
            s.div_into(&mut self.terms[i], &fit.weights[i], &distance, Nearest)?;
            s.sub_into(&mut self.offsets[i], &fit.values[i], base, Nearest)?;
            if DERIV && !t.is_zero() {
                // (t w_i / (x - x_i))' = w_i (x_j - x_i) / (x - x_i)².
                let delta = fit.nodes[j].checked_sub(&fit.nodes[i], w, Nearest)?;
                let ratio = delta.checked_div(&distance, w, Nearest)?;
                slopes.push(self.terms[i].checked_mul(&ratio, w, Nearest)?);
            }
        }
        let mut numerator = Float::zero(w);
        self.scratch
            .dot_into(&mut numerator, &self.terms, &self.offsets, Nearest)?;
        let anchor = &fit.weights[j];
        if t.is_zero() {
            return Ok((
                base.checked_round(p, Nearest)?,
                numerator.checked_div(anchor, p, Nearest)?,
            ));
        }
        let mut sum = Float::zero(w);
        self.scratch.sum_into(&mut sum, &self.terms, Nearest)?;
        let den = t.checked_fma(&sum, anchor, w, Nearest)?;
        if den.is_zero() || den.is_sign_negative() != anchor.is_sign_negative() {
            return Err(Error::NoConvergence);
        }
        let quotient = numerator.checked_div(&den, w, Nearest)?;
        let value = t.checked_fma(&quotient, base, p, Nearest)?;
        if !DERIV {
            return Ok((value, Float::zero(p)));
        }
        // Differentiate the quotient using r - y_j before rounding r.
        self.scratch
            .dot_into(&mut numerator, &slopes, &self.offsets, Nearest)?;
        self.scratch.sum_into(&mut sum, &slopes, Nearest)?;
        let delta = t.checked_mul(&quotient, w, Nearest)?;
        let derivative = delta.neg().checked_fma(&sum, &numerator, w, Nearest)?;
        Ok((value, derivative.checked_div(&den, p, Nearest)?))
    }
}
