//! Piecewise cubic interpolation on irregular grids.

use super::optimize::check;
use crate::{Error, Float, Result, RoundingMode::Nearest, tridiagonal_lu};
use alloc::{vec, vec::Vec};

/// A piecewise cubic interpolant on strictly increasing real knots.
///
/// [`Self::natural`] and [`Self::clamped`] match both first and second
/// derivatives across adjacent pieces. [`Self::hermite`] uses the supplied
/// slope at each knot. The domain is closed and extrapolation is rejected.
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

    fn smooth(self, ends: Option<(&Float, &Float)>) -> Result<CubicSpline> {
        let n = self.x.len();
        let w = self.w;
        let mut lower = vec![Float::zero(w); n - 1];
        let mut upper = lower.clone();
        let mut diag = vec![number(2, w); n];
        let mut rhs = vec![Float::zero(w); n];
        for i in 1..n - 1 {
            (lower[i - 1], upper[i], rhs[i]) = self.interior(i - 1, i);
        }
        if let Some((left, right)) = ends {
            diag[0] = number(1, w);
            diag[n - 1] = number(1, w);
            rhs[0] = left.clone();
            rhs[n - 1] = right.clone();
        } else {
            upper[0] = number(1, w);
            lower[n - 2] = number(1, w);
            rhs[0] = number(3, w) * &self.secant[0];
            rhs[n - 1] = number(3, w) * &self.secant[n - 2];
        }
        let slopes = tridiagonal_lu(&lower, &diag, &upper, w)?.solve(&rhs)?;
        Ok(self.finish(slopes))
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
        Grid::new(x, y, &[], precision)?.smooth(None)
    }

    /// Cubic spline with prescribed first derivatives at the two endpoints.
    pub fn clamped(
        x: &[Float],
        y: &[Float],
        left: &Float,
        right: &Float,
        precision: u64,
    ) -> Result<Self> {
        Grid::new(x, y, &[left.clone(), right.clone()], precision)?.smooth(Some((left, right)))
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

    fn at(&self, i: usize, x: &Float, order: u8, p: u64) -> Result<Float> {
        let piece = &self.pieces[i];
        let w = piece.cubic.precision();
        let l = x.checked_sub(&self.x[i], w, Nearest)?;
        let r = x.checked_sub(&self.x[i + 1], w, Nearest)?;
        let (k, t, a) = if l <= r.abs() {
            (i, l, &piece.left)
        } else {
            (i + 1, r, &piece.right)
        };
        if t.is_zero() && order < 2 {
            return if order == 0 {
                &self.y[k]
            } else {
                &self.slopes[k]
            }
            .checked_round(p, Nearest);
        }
        match order {
            0 => {
                let v = piece.cubic.checked_fma(&t, a, w, Nearest)?;
                let v = v.checked_fma(&t, &self.slopes[k], w, Nearest)?;
                v.checked_fma(&t, &self.y[k], p, Nearest)
            }
            1 => {
                let v = (number(3, w) * &piece.cubic).checked_fma(&t, &a.ldexp(1), w, Nearest)?;
                v.checked_fma(&t, &self.slopes[k], p, Nearest)
            }
            _ => (number(6, w) * &piece.cubic).checked_fma(&t, &a.ldexp(1), p, Nearest),
        }
    }

    /// Interpolated value. Out-of-range points give [`Error::Domain`].
    pub fn eval(&self, x: &Float) -> Result<Float> {
        self.at(self.locate(x)?, x, 0, self.precision)
    }

    /// First derivative in the original coordinate.
    pub fn derivative(&self, x: &Float) -> Result<Float> {
        self.at(self.locate(x)?, x, 1, self.precision)
    }

    /// Second derivative. Uses the right piece at interior knots and
    /// the left piece at the upper endpoint.
    pub fn second_derivative(&self, x: &Float) -> Result<Float> {
        self.at(self.locate(x)?, x, 2, self.precision)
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
        let six = number(6, w);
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
            let h = hi.checked_sub(lo, w, Nearest)?;
            let y = self.at(i, lo, 0, w)? + self.at(i, hi, 0, w)?;
            let delta = self.at(i, lo, 1, w)? - self.at(i, hi, 1, w)?;
            let sum = delta.checked_fma(&h, &(y * &six), w, Nearest)?;
            areas.push((sum * h / &six).ldexp(-1));
        }
        Float::checked_sum(&areas, self.precision, Nearest)
    }
}
