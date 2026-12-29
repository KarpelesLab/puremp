//! Differentiation on arbitrary nodes by truncated Lagrange products.
use super::{
    Evaluation,
    gaussian::{buffer, working},
    optimize::check,
};
use crate::{Error, Float, Int, Rational, Result, Ring, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};

/// A reusable finite-difference stencil at one point on distinct, possibly
/// irregularly spaced nodes. The derivative is taken with respect to the
/// original coordinate. The point may be on or off the grid.
///
/// An n-point stencil differentiates the polynomial interpolant of
/// degree at most n−1. This reproduces polynomials of that degree in exact
/// arithmetic. High orders and tightly clustered nodes amplify noise
/// and rounding errors. Check by varying the spacing and precision.
///
/// ```
/// use puremp::{FiniteDifference, Float, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 128, Nearest);
/// let nodes = [-2., -0.5, 0., 1., 3.].map(f);
/// let d = FiniteDifference::new(&nodes, &f(1.), 2, 128)?;
/// let samples = nodes.each_ref().map(|x| x * x * x);
/// assert_eq!(d.apply(&samples)?, f(6.));
/// assert_eq!(d.differentiate(|x| x * x)?, f(2.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifference {
    nodes: Vec<Float>,
    point: Float,
    weights: Vec<Float>,
    derivative: usize,
    precision: u64,
    anchor: usize,
}

impl FiniteDifference {
    /// Prepare weights for the derivative of order `derivative` at
    /// `point`. Order zero gives polynomial interpolation. Nodes may be
    /// in any order, including one-sided or descending grids.
    ///
    /// Returns [`Error::Domain`] for nonfinite input, duplicate nodes,
    /// an order greater than or equal to the node count, or zero precision.
    /// Precision and exponent limits follow [`crate::GaussRule`].
    pub fn new(nodes: &[Float], point: &Float, derivative: usize, precision: u64) -> Result<Self> {
        if derivative >= nodes.len() {
            return Err(Error::Domain);
        }
        let mut bits = point.precision();
        for x in nodes.iter().chain([point]) {
            check(x)?;
            bits = bits.max(x.precision());
        }
        let w = working(nodes.len(), precision, bits)?;
        let nodes = nodes
            .iter()
            .map(|x| x.checked_round(w, Nearest))
            .collect::<Result<Vec<_>>>()?;
        let point = point.checked_round(w, Nearest)?;
        // A common binary scale keeps high powers of tiny spacings in
        // range. Subtract the original coordinates before scaling so
        // close pairs on a translated mesh retain their separation.
        let mut distances = buffer(nodes.len())?;
        let mut anchor = 0;
        let mut scale = None;
        for (i, x) in nodes.iter().enumerate() {
            let v = point.checked_sub(x, w, Nearest)?;
            if i != 0 && v.cmp_abs(&distances[anchor]).is_some_and(|ord| ord.is_lt()) {
                anchor = i;
            }
            scale = scale.max(v.exponent());
            distances.push(v);
        }
        let scale = scale.map_or(0, |e| i128::from(e) + i128::from(w));
        for v in &mut distances {
            v.checked_ldexp_assign(-scale)?;
        }
        let mut weights = stencil(&nodes, &distances, derivative, |a, b| {
            a.checked_sub(b, w, Nearest)?.checked_ldexp(-scale)
        })?;
        for v in &mut weights {
            v.checked_ldexp_assign(-scale * derivative as i128)?;
        }
        Ok(Self {
            nodes,
            point,
            weights,
            derivative,
            precision,
            anchor,
        })
    }

    /// Nodes in input order with guard bits for callback evaluation.
    pub fn nodes(&self) -> &[Float] {
        &self.nodes
    }

    /// Coordinate at which the derivative is approximated.
    pub fn point(&self) -> &Float {
        &self.point
    }

    /// Order of the derivative. Zero means interpolation.
    pub fn derivative_order(&self) -> usize {
        self.derivative
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Coefficients in node order, including guard bits and the
    /// derivative factorial. See also [`finite_difference_weights_exact`].
    pub fn weights(&self) -> &[Float] {
        &self.weights
    }

    /// Apply the stencil to one finite value per node. For a positive
    /// derivative order subtract a common sample before taking the dot
    /// product. This removes constant offsets, including very large ones.
    pub fn apply(&self, values: &[Float]) -> Result<Float> {
        if values.len() != self.nodes.len() {
            return Err(Error::Domain);
        }
        for v in values {
            check(v)?;
        }
        if self.derivative == 0 {
            return Float::checked_dot(&self.weights, values, self.precision, Nearest);
        }
        let base = &values[self.anchor];
        let w = self.point.precision();
        let diff = values
            .iter()
            .map(|x| x.checked_sub(base, w, Nearest))
            .collect::<Result<Vec<_>>>()?;
        Float::checked_dot(&self.weights, &diff, self.precision, Nearest)
    }

    /// Sample each node once in input order and apply the stencil.
    /// Use the argument precision in the callback to preserve guard bits.
    pub fn differentiate<T: Evaluation<Float>>(
        &self,
        mut f: impl FnMut(&Float) -> T,
    ) -> Result<Float> {
        let samples = self
            .nodes
            .iter()
            .map(|x| sample(f(x)))
            .collect::<Result<Vec<_>>>()?;
        self.apply(&samples)
    }

    /// As [`Self::differentiate`], with parallel sampling. Errors are
    /// reported in node order. Later callbacks may run after an error.
    #[cfg(feature = "parallel")]
    pub fn differentiate_parallel<T: Evaluation<Float>>(
        &self,
        f: impl Fn(&Float) -> T + Sync,
    ) -> Result<Float> {
        self.apply(&crate::parallel::try_map(&self.nodes, |x| sample(f(x)))?)
    }
}

fn sample(y: impl Evaluation<Float>) -> Result<Float> {
    let y = y.evaluate()?;
    check(&y)?;
    Ok(y)
}

/// Exact finite-difference coefficients on rational nodes, in input
/// order. The weighted sum gives the derivative of the interpolating
/// polynomial at `point`, including the factorial. Order zero gives
/// its value. Duplicate nodes or an order at least the node count give
/// [`Error::Domain`].
///
/// ```
/// use puremp::{Rational, finite_difference_weights_exact};
/// let nodes = [0, 1, 2].map(Rational::from);
/// let w = finite_difference_weights_exact(&nodes, &Rational::ZERO, 1)?;
/// assert_eq!(w, ["-3/2".parse()?, Rational::from(2), "-1/2".parse()?]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn finite_difference_weights_exact(
    nodes: &[Rational],
    point: &Rational,
    derivative: usize,
) -> Result<Vec<Rational>> {
    if derivative >= nodes.len() {
        return Err(Error::Domain);
    }
    let distances = nodes.iter().map(|x| point - x).collect::<Vec<_>>();
    stencil(nodes, &distances, derivative, |a, b| Ok(a - b))
}

// Keep the same coefficient recurrence in exact and rounded arithmetic.
// Intermediate products can exceed the exponent range on uneven grids.
pub(super) trait Coeff: Ring {
    fn times(&self, b: &Self) -> Result<Self>;
    fn plus_product(&self, a: &Self, b: &Self) -> Result<Self>;
    fn over(&self, b: &Self) -> Result<Self>;
    fn integer(&self, k: usize) -> Self;
}
impl Coeff for Rational {
    fn times(&self, b: &Self) -> Result<Self> {
        Ok(self * b)
    }
    fn plus_product(&self, a: &Self, b: &Self) -> Result<Self> {
        Ok(self + &(a * b))
    }
    fn over(&self, b: &Self) -> Result<Self> {
        Ok(self / b)
    }
    fn integer(&self, k: usize) -> Self {
        Self::from(Int::from(k))
    }
}
impl Coeff for Float {
    fn times(&self, b: &Self) -> Result<Self> {
        self.checked_mul(b, self.precision(), Nearest)
    }
    fn plus_product(&self, a: &Self, b: &Self) -> Result<Self> {
        a.checked_fma(b, self, self.precision(), Nearest)
    }
    fn over(&self, b: &Self) -> Result<Self> {
        self.checked_div(b, self.precision(), Nearest)
    }
    fn integer(&self, k: usize) -> Self {
        Self::from_int(&Int::from(k), self.precision(), Nearest)
    }
}

pub(super) fn uniform_grid<T: Coeff>(
    x: &[T],
    difference: impl Fn(&T, &T) -> Result<T>,
) -> Result<bool> {
    if x.len() < 2 {
        return Ok(true);
    }
    let step = difference(&x[1], &x[0])?;
    if step.is_zero() {
        return Err(Error::Domain);
    }
    for pair in x[1..].windows(2) {
        if difference(&pair[1], &pair[0])? != step {
            return Ok(false);
        }
    }
    Ok(true)
}

// D_j = product_{k != j}(x_j - x_k). Accumulate each gap once.
pub(super) fn irregular_denominators<T: Coeff>(
    x: &[T],
    difference: impl Fn(&T, &T) -> Result<T>,
) -> Result<Vec<T>> {
    let mut d = vec![x[0].one(); x.len()];
    for j in 1..x.len() {
        for i in 0..j {
            let delta = difference(&x[j], &x[i])?;
            if delta.is_zero() {
                return Err(Error::Domain);
            }
            d[j] = d[j].times(&delta)?;
            d[i] = d[i].times(&-delta)?;
        }
    }
    Ok(d)
}

fn denominators<T: Coeff>(x: &[T], difference: impl Fn(&T, &T) -> Result<T>) -> Result<Vec<T>> {
    if !uniform_grid(x, &difference)? {
        return irregular_denominators(x, difference);
    }
    // On a uniform mesh the two sides are prefix products, reversed
    // and signed on the right.
    let n = x.len();
    let mut d = vec![x[0].one(); n];
    for j in 1..n {
        d[j] = d[j - 1].times(&difference(&x[j], &x[0])?)?;
    }
    for i in 0..n.div_ceil(2) {
        let j = n - 1 - i;
        let t = d[i].times(&d[j])?;
        d[i] = if j % 2 == 0 { t.clone() } else { -t.clone() };
        d[j] = if i % 2 == 0 { t } else { -t };
    }
    Ok(d)
}

// Multiply by z+c, keeping only the coefficients through degree m.
fn extend<T: Coeff>(a: &mut [T], c: &T) -> Result<()> {
    for k in (1..a.len()).rev() {
        a[k] = a[k - 1].plus_product(&a[k], c)?;
    }
    a[0] = a[0].times(c)?;
    Ok(())
}

// Partial products of (z + point - x_i) on each side of j give
// the numerator of the jth Lagrange basis polynomial. We need just
// the coefficient of z^m in their product. O(n*m) after denominators.
fn stencil<T: Coeff>(
    nodes: &[T],
    distances: &[T],
    m: usize,
    difference: impl Fn(&T, &T) -> Result<T>,
) -> Result<Vec<T>> {
    let n = nodes.len();
    let mut weights = denominators(nodes, difference)?;
    let one = nodes[0].one();
    let mut factorial = one.clone();
    for k in 2..=m {
        factorial = factorial.times(&one.integer(k))?;
    }
    let width = m + 1;
    let mut prefix = Vec::new();
    prefix
        .try_reserve_exact(n.checked_mul(width).ok_or(Error::Overflow)?)
        .map_err(|_| Error::ResourceLimit)?;
    let mut poly = vec![one.zero(); width];
    poly[0] = one;
    for c in distances.iter().take(n - 1) {
        prefix.extend_from_slice(&poly);
        extend(&mut poly, c)?;
    }
    prefix.extend_from_slice(&poly);
    poly[0] = nodes[0].one();
    poly[1..].fill(nodes[0].zero());
    for j in (0..n).rev() {
        let left = &prefix[j * width..][..width];
        let mut c = nodes[0].zero();
        for k in m.saturating_sub(n - 1 - j)..=j.min(m) {
            c = c.plus_product(&left[k], &poly[m - k])?;
        }
        weights[j] = c.times(&factorial)?.over(&weights[j])?;
        if j != 0 {
            extend(&mut poly, &distances[j])?;
        }
    }
    Ok(weights)
}
