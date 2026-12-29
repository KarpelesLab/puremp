//! Piecewise cubic interpolation on irregular grids.

use super::optimize::check;
use crate::{Error, Float, FloatScratch, Result, RoundingMode::Nearest, tridiagonal_lu};
use alloc::{vec, vec::Vec};

/// A piecewise cubic interpolant on strictly increasing real knots.
///
/// [`Self::natural`], [`Self::clamped`], [`Self::periodic`] and [`Self::not_a_knot`]
/// match both first and second derivatives across adjacent pieces.
/// [`Self::pchip`] preserves local monotonicity, [`Self::akima`] and
/// [`Self::makima`] blend local secants and [`Self::hermite`] uses supplied
/// slopes. The domain is closed and extrapolation is rejected.
/// Construction uses linear work and storage. A point query takes a binary
/// search and a constant number of operations at the working precision.
///
/// Constructors require at least two knots, one finite value per knot
/// and positive output precision. Invalid inputs give [`Error::Domain`].
/// Stored binary exponents with magnitude at least 2⁵⁶ give
/// [`Error::Overflow`]. Results are numerical approximations. Increase
/// precision to check sensitivity to rounding, particularly on uneven grids.
///
/// ```
/// use puremp::{CubicSpline, Float, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 128, Nearest);
/// let x = [0., 1., 3.].map(f);
/// let y = [0., 1., 27.].map(f);
/// let s = CubicSpline::clamped(&x, &y, &f(0.), &f(27.), 128)?;
/// assert_eq!(s.eval(&f(2.))?, f(8.));
/// assert_eq!(s.derivative(&f(2.))?, f(12.));
/// assert_eq!(s.integral(&f(0.), &f(2.))?, f(4.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CubicSpline {
    x: Vec<Float>,
    y: Vec<Float>,
    slopes: Vec<Float>,
    pieces: Vec<Piece>,
    precision: u64,
}

// In local coordinates u measured from the nearer knot, use
// y + u·(m + u·(a + u·b)). The cubic term is translation invariant.
// Storing both quadratics avoids cancellation near the right endpoint.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    left: Float,
    right: Float,
    cubic: Float,
}

// Evaluate around the nearer knot. All three quantities share the
// search, coordinate subtraction and choice of local coefficients.
struct Local<'a> {
    t: Float,
    y: &'a Float,
    slope: &'a Float,
    a: &'a Float,
    b: &'a Float,
}

impl Local<'_> {
    fn value(&self, p: u64) -> Result<Float> {
        if self.t.is_zero() {
            return self.y.checked_round(p, Nearest);
        }
        let w = self.b.precision();
        let v = self.b.checked_fma(&self.t, self.a, w, Nearest)?;
        let v = v.checked_fma(&self.t, self.slope, w, Nearest)?;
        v.checked_fma(&self.t, self.y, p, Nearest)
    }

    fn derivative(&self, p: u64) -> Result<Float> {
        if self.t.is_zero() {
            return self.slope.checked_round(p, Nearest);
        }
        let w = self.b.precision();
        let v = (number(3, 2) * self.b).checked_fma(&self.t, &self.a.ldexp(1), w, Nearest)?;
        v.checked_fma(&self.t, self.slope, p, Nearest)
    }

    fn second(&self, p: u64) -> Result<Float> {
        (number(6, 3) * self.b).checked_fma(&self.t, &self.a.ldexp(1), p, Nearest)
    }
}

enum Boundary<'a> {
    Natural,
    Clamped(&'a Float, &'a Float),
    NotAKnot,
}

struct Grid<'a> {
    x: &'a [Float],
    y: &'a [Float],
    h: Vec<Float>,
    secant: Vec<Float>,
    w: u64,
    p: u64,
}

fn number(value: i32, w: u64) -> Float {
    Float::from_f64(f64::from(value), w, Nearest)
}

impl<'a> Grid<'a> {
    fn new(x: &'a [Float], y: &'a [Float], extra: &[Float], p: u64) -> Result<Self> {
        if p == 0 || x.len() < 2 || x.len() != y.len() {
            return Err(Error::Domain);
        }
        let mut bits = p;
        for v in x.iter().chain(y).chain(extra) {
            check(v)?;
            bits = bits.max(v.precision());
        }
        if x.windows(2).any(|xs| xs[0] >= xs[1]) {
            return Err(Error::Domain);
        }
        let w = bits
            .checked_add(48 + u64::from(usize::BITS - x.len().leading_zeros()))
            .ok_or(Error::Overflow)?;
        if w >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let mut h = Vec::with_capacity(x.len() - 1);
        let mut secant = Vec::with_capacity(x.len() - 1);
        for (xs, ys) in x.windows(2).zip(y.windows(2)) {
            let width = xs[1].checked_sub(&xs[0], w, Nearest)?;
            let dy = ys[1].checked_sub(&ys[0], w, Nearest)?;
            secant.push(dy.checked_div(&width, w, Nearest)?);
            h.push(width);
        }
        Ok(Self {
            x,
            y,
            h,
            secant,
            w,
            p,
        })
    }

    // Matching the two second derivatives gives a tridiagonal system
    // in the knot slopes. Scale each interior row to have diagonal 2.
    fn interior(&self, prev: usize, next: usize) -> (Float, Float, Float) {
        let width = &self.h[prev] + &self.h[next];
        let a = &self.h[next] / &width;
        let b = &self.h[prev] / width;
        let rhs = (&a * &self.secant[prev] + &b * &self.secant[next]) * number(3, self.w);
        (a, b, rhs)
    }

    // Equate the cubic terms on both sides of the first interior
    // knot and eliminate the third slope using the interior equation.
    // Reverse interval order for the other end.
    fn not_a_knot(&self, i: usize, j: usize) -> (Float, Float, Float) {
        let width = &self.h[i] + &self.h[j];
        let a = &self.h[i] / &width;
        let b = &self.h[j] / width;
        let rhs = (number(2, self.w) + &a) * &b * &self.secant[i] + &a * &a * &self.secant[j];
        (b, number(1, self.w), rhs)
    }

    fn smooth(self, ends: Boundary<'_>) -> Result<CubicSpline> {
        let n = self.x.len();
        let w = self.w;
        let mut lower = vec![Float::zero(w); n - 1];
        let mut upper = lower.clone();
        let mut diag = vec![number(2, w); n];
        let mut rhs = vec![Float::zero(w); n];
        for i in 1..n - 1 {
            (lower[i - 1], upper[i], rhs[i]) = self.interior(i - 1, i);
        }
        match ends {
            Boundary::Clamped(left, right) => {
                diag[0] = number(1, w);
                diag[n - 1] = number(1, w);
                rhs[0] = left.clone();
                rhs[n - 1] = right.clone();
            }
            Boundary::Natural => {
                upper[0] = number(1, w);
                lower[n - 2] = number(1, w);
                rhs[0] = number(3, w) * &self.secant[0];
                rhs[n - 1] = number(3, w) * &self.secant[n - 2];
            }
            Boundary::NotAKnot => {
                (diag[0], upper[0], rhs[0]) = self.not_a_knot(0, 1);
                (diag[n - 1], lower[n - 2], rhs[n - 1]) = self.not_a_knot(n - 2, n - 3);
            }
        }
        let slopes = tridiagonal_lu(&lower, &diag, &upper, w)?.solve(&rhs)?;
        Ok(self.finish(slopes))
    }

    fn pchip_endpoint(&self, i: usize, j: usize) -> Float {
        let d = &self.secant[i];
        let e = &self.secant[j];
        let alpha = &self.h[i] / (&self.h[i] + &self.h[j]);
        let slope = d + alpha * (d - e);
        if d.is_zero() || slope.is_sign_negative() != d.is_sign_negative() {
            return Float::zero(self.w);
        }
        let limit = number(3, self.w) * d;
        if slope.cmp_abs(&limit).is_some_and(|v| v.is_gt()) {
            limit
        } else {
            slope
        }
    }

    fn pchip_interior(&self, i: usize) -> Float {
        let a = &self.secant[i - 1];
        let b = &self.secant[i];
        if a.is_zero() || b.is_zero() || a.is_sign_negative() != b.is_sign_negative() {
            return Float::zero(self.w);
        }
        // Fritsch–Butland weighted harmonic mean.
        let l = &self.h[i - 1];
        let r = &self.h[i];
        let u = l + r.ldexp(1);
        let v = l.ldexp(1) + r;
        (&u + &v) / (u / a + v / b)
    }

    fn akima(self, modified: bool) -> CubicSpline {
        if self.secant.len() == 1 {
            let d = self.secant[0].clone();
            return self.finish(vec![d; 2]);
        }
        // Extend the secants by linear extrapolation at each end.
        let d = &self.secant;
        let n = d.len();
        let left = d[0].ldexp(1) - &d[1];
        let right = d[n - 1].ldexp(1) - &d[n - 2];
        let mut padded = Vec::with_capacity(n + 4);
        padded.extend([left.ldexp(1) - &d[0], left]);
        padded.extend(d.iter().cloned());
        padded.extend([right.clone(), right.ldexp(1) - &d[n - 1]]);
        let variation = |a: &Float, b: &Float| {
            let diff = (a - b).abs();
            if modified {
                diff + (a + b).abs().ldexp(-1)
            } else {
                diff
            }
        };
        let slopes = padded
            .windows(4)
            .map(|s| {
                let (l, r) = (&s[1], &s[2]);
                if l == r {
                    return l.clone();
                }
                // Weight each secant by the variation on the opposite side.
                let u = variation(r, &s[3]);
                let v = variation(&s[0], l);
                if u.is_zero() && v.is_zero() {
                    return (l + r).ldexp(-1);
                }
                let sum = &u + &v;
                Float::dot(&[u, v], &s[1..3], self.w, Nearest) / sum
            })
            .collect();
        self.finish(slopes)
    }

    fn finish(self, slopes: Vec<Float>) -> CubicSpline {
        let mut pieces = Vec::with_capacity(self.h.len());
        for (i, (h, d)) in self.h.iter().zip(&self.secant).enumerate() {
            let a = d - &slopes[i];
            let b = &slopes[i + 1] - d;
            let left = (a.ldexp(1) - &b) / h;
            let right = (b.ldexp(1) - &a) / h;
            let cubic = ((b - a) / h) / h;
            pieces.push(Piece { left, right, cubic });
        }
        CubicSpline {
            x: self.x.to_vec(),
            y: self.y.to_vec(),
            slopes,
            pieces,
            precision: self.p,
        }
    }
}

impl CubicSpline {
    /// Natural cubic spline with zero second derivatives at both ends.
    pub fn natural(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        Grid::new(x, y, &[], precision)?.smooth(Boundary::Natural)
    }

    /// Cubic spline with prescribed first derivatives at the two endpoints.
    pub fn clamped(
        x: &[Float],
        y: &[Float],
        left: &Float,
        right: &Float,
        precision: u64,
    ) -> Result<Self> {
        Grid::new(x, y, &[left.clone(), right.clone()], precision)?
            .smooth(Boundary::Clamped(left, right))
    }

    /// Makes the first two pieces a single cubic, and likewise the last
    /// two. For two or three knots uses a line or a parabola respectively.
    pub fn not_a_knot(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        let g = Grid::new(x, y, &[], precision)?;
        match g.h.len() {
            1 => {
                let d = g.secant[0].clone();
                Ok(g.finish(vec![d; 2]))
            }
            2 => {
                let c = (&g.secant[1] - &g.secant[0]) / (&g.h[0] + &g.h[1]);
                let a = &g.h[0] * &c;
                let slopes = vec![
                    &g.secant[0] - &a,
                    &g.secant[0] + a,
                    &g.secant[1] + &g.h[1] * c,
                ];
                Ok(g.finish(slopes))
            }
            _ => g.smooth(Boundary::NotAKnot),
        }
    }

    /// Periodic spline with matching values, slopes and second derivatives
    /// at the endpoints. The final value must repeat the first. Queries
    /// must still lie inside this single period.
    pub fn periodic(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        let g = Grid::new(x, y, &[], precision)?;
        if y.first() != y.last() {
            return Err(Error::Domain);
        }
        let w = g.w;
        let r = g.h.len() - 1;
        if r == 0 {
            return Ok(g.finish(vec![Float::zero(w); 2]));
        }
        // Remove the last distinct knot from the cycle. For its unknown
        // slope t the remaining system is tridiagonal, T*s = rhs - v*t.
        let mut lower = vec![Float::zero(w); r - 1];
        let mut upper = lower.clone();
        let diag = vec![number(2, w); r];
        let mut v = vec![Float::zero(w); r];
        let mut rhs = Vec::with_capacity(r);
        for i in 0..r {
            let (a, b, c) = g.interior(if i == 0 { r } else { i - 1 }, i);
            if i == 0 {
                v[0] = a
            } else {
                lower[i - 1] = a
            }
            if i == r - 1 {
                v[i] = &v[i] + b
            } else {
                upper[i] = b
            }
            rhs.push(c);
        }
        let lu = tridiagonal_lu(&lower, &diag, &upper, w)?;
        let mut s = lu.solve(&rhs)?;
        let z = lu.solve(&v)?;
        let (a, b, c) = g.interior(r - 1, r);
        let border = |x: &[Float]| &a * &x[r - 1] + &b * &x[0];
        let t = (c - border(&s)) / (number(2, w) - border(&z));
        let minus = -&t;
        for (m, z) in s.iter_mut().zip(z) {
            *m = minus.checked_fma(&z, m, w, Nearest)?;
        }
        s.push(t);
        s.push(s[0].clone());
        Ok(g.finish(s))
    }

    /// Shape-preserving piecewise cubic Hermite interpolation (PCHIP).
    /// Uses weighted harmonic means on monotone sections, zero slopes at
    /// interior extrema and limited one-sided slopes at the ends.
    /// Second derivatives need not be continuous.
    pub fn pchip(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        let g = Grid::new(x, y, &[], precision)?;
        let m = g.h.len();
        if m == 1 {
            let d = g.secant[0].clone();
            return Ok(g.finish(vec![d; 2]));
        }
        let mut slopes = Vec::with_capacity(m + 1);
        slopes.push(g.pchip_endpoint(0, 1));
        slopes.extend((1..m).map(|i| g.pchip_interior(i)));
        slopes.push(g.pchip_endpoint(m - 1, m - 2));
        Ok(g.finish(slopes))
    }

    /// Akima interpolation. Each slope uses up to five neighboring
    /// values. Weight the two adjacent secants by the absolute change
    /// in secant slope on the opposite side. If both weights vanish,
    /// take the arithmetic mean. Two points give a line.
    ///
    /// Like [`Self::makima`], this gives a continuous first derivative
    /// but can overshoot. Use [`Self::pchip`] for monotone data.
    pub fn akima(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        Ok(Grid::new(x, y, &[], precision)?.akima(false))
    }

    /// Modified Akima interpolation. For adjacent secants a, b, the
    /// weight is `|a−b| + |a+b|/2`. This suppresses the overshoot of
    /// ordinary Akima interpolation next to constant regions.
    ///
    /// ```
    /// use puremp::{CubicSpline, Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// let x = [-3., -2., -1., 0., 1., 2., 3.].map(f);
    /// let y = [-1., -1., -1., 0., 1., 1., 1.].map(f);
    /// let s = CubicSpline::makima(&x, &y, 96)?;
    /// assert_eq!(s.eval(&f(1.5))?, f(1.));
    /// assert_eq!(s.derivative(&f(1.))?, f(0.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn makima(x: &[Float], y: &[Float], precision: u64) -> Result<Self> {
        Ok(Grid::new(x, y, &[], precision)?.akima(true))
    }

    /// Cubic Hermite interpolation with one prescribed first derivative
    /// per knot. Second derivatives can jump at interior knots.
    pub fn hermite(x: &[Float], y: &[Float], slopes: &[Float], precision: u64) -> Result<Self> {
        if slopes.len() != x.len() {
            return Err(Error::Domain);
        }
        let g = Grid::new(x, y, slopes, precision)?;
        let slopes = slopes
            .iter()
            .map(|m| m.checked_round(g.w, Nearest))
            .collect::<Result<_>>()?;
        Ok(g.finish(slopes))
    }

    /// The input coordinates in increasing order.
    pub fn knots(&self) -> &[Float] {
        &self.x
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    fn locate(&self, x: &Float) -> Result<usize> {
        check(x)?;
        if x < &self.x[0] || x > self.x.last().unwrap() {
            return Err(Error::Domain);
        }
        Ok((self.x.partition_point(|v| v <= x) - 1).min(self.pieces.len() - 1))
    }

    fn local(&self, i: usize, x: &Float) -> Result<Local<'_>> {
        let piece = &self.pieces[i];
        let w = piece.cubic.precision();
        let l = x.checked_sub(&self.x[i], w, Nearest)?;
        let r = x.checked_sub(&self.x[i + 1], w, Nearest)?;
        let (k, t, a) = if l.cmp_abs(&r).is_some_and(|v| v.is_le()) {
            (i, l, &piece.left)
        } else {
            (i + 1, r, &piece.right)
        };
        Ok(Local {
            t,
            a,
            b: &piece.cubic,
            y: &self.y[k],
            slope: &self.slopes[k],
        })
    }

    /// Return the value, first derivative and second derivative from
    /// one piece lookup. At interior knots use the right-hand curvature,
    /// as in [`Self::second_derivative`].
    pub fn eval_with_derivatives(&self, x: &Float) -> Result<(Float, Float, Float)> {
        let t = self.local(self.locate(x)?, x)?;
        let p = self.precision;
        Ok((t.value(p)?, t.derivative(p)?, t.second(p)?))
    }

    /// Interpolated value. Out-of-range points give [`Error::Domain`].
    pub fn eval(&self, x: &Float) -> Result<Float> {
        self.local(self.locate(x)?, x)?.value(self.precision)
    }

    // Reuse the last piece for nearby queries, including a single step
    // in either direction. Large jumps fall back to a binary search.
    fn nearby(&self, i: &mut usize, x: &Float) -> Result<Float> {
        check(x)?;
        if x >= &self.x[*i + 1] && *i + 1 < self.pieces.len() {
            *i += 1;
        } else if x < &self.x[*i] && *i > 0 {
            *i -= 1;
        }
        match x.partial_cmp(&self.x[*i]) {
            Some(core::cmp::Ordering::Equal) => {
                return self.y[*i].checked_round(self.precision, Nearest);
            }
            Some(core::cmp::Ordering::Greater) if x < &self.x[*i + 1] => {}
            _ => *i = self.locate(x)?,
        }
        self.local(*i, x)?.value(self.precision)
    }

    /// Evaluates a batch in input order. Sorted, closely spaced queries
    /// reuse the previous interval without repeating the binary search.
    pub fn eval_many(&self, xs: &[Float]) -> Result<Vec<Float>> {
        let mut i = 0;
        xs.iter().map(|x| self.nearby(&mut i, x)).collect()
    }

    /// Like [`Self::eval_many`], with independent chunks run in parallel.
    #[cfg(feature = "parallel")]
    pub fn eval_many_parallel(&self, xs: &[Float]) -> Result<Vec<Float>> {
        crate::parallel::map_init(xs, 128, || 0, |i, x| self.nearby(i, x))
            .into_iter()
            .collect()
    }

    /// First derivative in the original coordinate.
    pub fn derivative(&self, x: &Float) -> Result<Float> {
        self.local(self.locate(x)?, x)?.derivative(self.precision)
    }

    /// Second derivative. Uses the right piece at interior knots and
    /// the left piece at the upper endpoint.
    pub fn second_derivative(&self, x: &Float) -> Result<Float> {
        self.local(self.locate(x)?, x)?.second(self.precision)
    }

    /// Definite integral of the interpolant. Both limits must lie in
    /// the domain. Reversing the limits reverses the sign. The work is
    /// linear in the number of pieces crossed after locating the bounds.
    pub fn integral(&self, a: &Float, b: &Float) -> Result<Float> {
        if a > b {
            return Ok(-self.integral(b, a)?);
        }
        let start = self.locate(a)?;
        let end = self.locate(b)?;
        if a == b {
            return Ok(Float::zero(self.precision));
        }
        let w = self.slopes[0].precision();
        let six = number(6, 3);
        let mut scratch = FloatScratch::new();
        let [mut h, mut y, mut delta, mut v] = core::array::from_fn(|_| Float::zero(w));
        let mut areas = Vec::with_capacity(end - start + 1);
        for i in start..=end {
            let lo = if i == start { a } else { &self.x[i] };
            let hi = if i == end { b } else { &self.x[i + 1] };
            if lo == hi {
                continue;
            }
            // On each cubic the endpoint-corrected trapezoid formula
            // is exact. Keep h outside the sums, avoiding cancellation
            // between distant primitive values for a short subinterval.
            let edge = |k: usize, x: &Float| -> Result<_> {
                if x == &self.x[k] {
                    Ok(None)
                } else {
                    let local = self.local(i, x)?;
                    Ok(Some((local.value(w)?, local.derivative(w)?)))
                }
            };
            let l = edge(i, lo)?;
            let r = edge(i + 1, hi)?;
            let (yl, ml) = l
                .as_ref()
                .map_or((&self.y[i], &self.slopes[i]), |(y, m)| (y, m));
            let (yr, mr) = r
                .as_ref()
                .map_or((&self.y[i + 1], &self.slopes[i + 1]), |(y, m)| (y, m));
            scratch.sub_into(&mut h, hi, lo, Nearest)?;
            scratch.add_into(&mut y, yl, yr, Nearest)?;
            scratch.sub_into(&mut delta, ml, mr, Nearest)?;
            scratch.mul_into(&mut v, &y, &six, Nearest)?;
            scratch.fma_into(&mut y, &delta, &h, &v, Nearest)?;
            scratch.mul_into(&mut v, &y, &h, Nearest)?;
            areas.push(v.checked_div(&six, w, Nearest)?.checked_ldexp(-1)?);
        }
        Float::checked_sum(&areas, self.precision, Nearest)
    }
}
