//! Scalar Brent iterations with safeguarded interpolation.
use super::{
    Estimate, Evaluation, Float, Nearest,
    optimize::{check, start},
};
use crate::{Error, Result};

struct Samples<F> {
    f: F,
    evaluations: usize,
    limit: usize,
    bits: u64,
}

impl<T: Evaluation<Float>, F: FnMut(&Float) -> T> Samples<F> {
    fn at(&mut self, x: &Float) -> Result<Float> {
        if self.evaluations == self.limit {
            return Err(Error::ResourceLimit);
        }
        self.evaluations += 1;
        check(x)?;
        let y = (self.f)(x).evaluate()?;
        check(&y)?;
        y.checked_round(self.bits, Nearest)
    }

    fn finish(&self, x: &Float, radius: Float, p: u64, tol: &Float) -> Result<Estimate<Float>> {
        let value = x.checked_round(p, Nearest)?;
        let error = radius + (x - &value).abs();
        if error > *tol {
            return Err(Error::NoConvergence);
        }
        Ok(Estimate {
            value,
            error,
            evaluations: self.evaluations,
        })
    }
}

fn between(x: &Float, a: &Float, b: &Float) -> bool {
    (a < x && x < b) || (b < x && x < a)
}

/// Locate a zero of a continuous function with Brent's bracketed method.
/// The endpoints may be reversed. The callback can return a finite value
/// or a [`crate::Result`] containing it. An exact callback zero terminates
/// immediately. Otherwise opposite endpoint signs are required.
///
/// The absolute tolerance controls the coordinate error including rounding.
/// The sign tests use numerical callback values. For a rigorous existence
/// test enable `interval` and use `Interval::bisect_root`.
/// Invalid input or signs give [`Error::Domain`], a spent callback budget
/// gives [`Error::ResourceLimit`] and unresolved rounding or stagnation
/// gives [`Error::NoConvergence`].
pub fn brent_root<T: Evaluation<Float>>(
    f: impl FnMut(&Float) -> T,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>> {
    let (mut x, w) = start(&[a.clone(), b.clone()], precision, tolerance)?;
    let mut b = x.pop().unwrap();
    let mut a = x.pop().unwrap();
    let mut samples = Samples {
        f,
        evaluations: 0,
        limit: max_evaluations,
        bits: w,
    };
    let mut fa = samples.at(&a)?;
    if fa.is_zero() {
        return samples.finish(&a, Float::zero(w), precision, tolerance);
    }
    let mut fb = samples.at(&b)?;
    if !fb.is_zero() && fa.is_sign_negative() == fb.is_sign_negative() {
        return Err(Error::Domain);
    }
    if fa.cmp_abs(&fb).is_some_and(|v| v.is_lt()) {
        core::mem::swap(&mut a, &mut b);
        core::mem::swap(&mut fa, &mut fb);
    }
    let (mut c, mut fc) = (a.clone(), fa.clone());
    let mut d = c.clone();
    let mut bisected = true;
    loop {
        if fb.is_zero() {
            return samples.finish(&b, Float::zero(w), precision, tolerance);
        }
        let gap = &a - &b;
        let mid = &b + gap.ldexp(-1);
        if gap.abs() <= *tolerance {
            return samples.finish(&mid, gap.abs().ldexp(-1), precision, tolerance);
        }
        // Inverse quadratic interpolation, reducing to a secant step
        // when two interpolation ordinates coincide.
        let mut s = if fa != fc && fb != fc {
            &a * (&fb / (&fa - &fb)) * (&fc / (&fa - &fc))
                + &b * (&fa / (&fb - &fa)) * (&fc / (&fb - &fc))
                + &c * (&fa / (&fc - &fa)) * (&fb / (&fc - &fb))
        } else {
            &b - &gap * (&fb / (&fa - &fb))
        };
        let prior = if bisected {
            (&b - &c).abs()
        } else {
            (&c - &d).abs()
        };
        bisected = !s.is_finite()
            || !between(&s, &(&a - gap.ldexp(-2)), &b)
            || prior <= *tolerance
            || (&s - &b).abs() >= prior.ldexp(-1);
        if bisected {
            s = mid;
        }
        if !between(&s, &a, &b) {
            return Err(Error::NoConvergence);
        }
        let fs = samples.at(&s)?;
        d = c;
        c = b.clone();
        fc = fb.clone();
        if fa.is_sign_negative() != fs.is_sign_negative() || fs.is_zero() {
            (b, fb) = (s, fs);
        } else {
            (a, fa) = (s, fs);
        }
        if fa.cmp_abs(&fb).is_some_and(|v| v.is_lt()) {
            core::mem::swap(&mut a, &mut b);
            core::mem::swap(&mut fa, &mut fb);
        }
    }
}

/// Find a minimizer of a continuous unimodal function on the closed
/// interval with endpoints `a` and `b`. Brent's method alternates parabolic
/// interpolation with golden-section steps. The endpoints are included,
/// and may be supplied in either order. The callback may return a finite
/// value or a [`crate::Result`] containing one.
///
/// The returned value is the minimizing coordinate. Its estimated absolute
/// error includes the distance to the farther bracket endpoint and the
/// final rounding error. Flat minima and numerical ties may select any
/// minimizer. Error conditions are as for [`brent_root`] except that no
/// sign change is needed.
pub fn minimize_brent<T: Evaluation<Float>>(
    f: impl FnMut(&Float) -> T,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>> {
    let (mut coords, w) = start(&[a.clone(), b.clone()], precision, tolerance)?;
    let mut b = coords.pop().unwrap();
    let mut a = coords.pop().unwrap();
    if b < a {
        core::mem::swap(&mut a, &mut b);
    }
    let mut samples = Samples {
        f,
        evaluations: 0,
        limit: max_evaluations,
        bits: w,
    };
    let mut x = a.clone();
    let mut fx = samples.at(&x)?;
    if a == b {
        return samples.finish(&x, Float::zero(w), precision, tolerance);
    }
    let fb = samples.at(&b)?;
    if fb < fx {
        x = b.clone();
        fx = fb;
    }
    let (mut y, mut z) = (x.clone(), x.clone());
    let (mut fy, mut fz) = (fx.clone(), fx.clone());
    let golden = (Float::from_f64(3., w, Nearest)
        - Float::from_f64(5., w, Nearest).checked_sqrt(w, Nearest)?)
    .ldexp(-1);
    let step_min = tolerance.checked_round(w, Nearest)?.ldexp(-3);
    let mut previous = Float::zero(w);
    let mut step = previous.clone();
    loop {
        let left = &x - &a;
        let right = &b - &x;
        let radius = if left > right {
            left.clone()
        } else {
            right.clone()
        };
        if radius <= tolerance.ldexp(-1) {
            return samples.finish(&x, radius, precision, tolerance);
        }
        let toward = |m: &Float| if right > left { m.clone() } else { -m };
        let r = (&x - &y) * (&fx - &fz);
        let q = (&x - &z) * (&fx - &fy);
        let denom = (&q - &r).ldexp(1);
        let mut interpolate = false;
        if !denom.is_zero() {
            let offset = ((&x - &y) * r - (&x - &z) * q) / denom;
            let candidate = &x + &offset;
            if offset.abs() < previous.abs().ldexp(-1) && between(&candidate, &a, &b) {
                interpolate = true;
                previous = step;
                step = if &candidate - &a <= step_min || &b - &candidate <= step_min {
                    toward(&step_min)
                } else {
                    offset
                };
            }
        }
        if !interpolate {
            previous = toward(&radius);
            step = &golden * &previous;
        }
        if step.abs() < step_min {
            step = if step.is_zero() {
                toward(&step_min)
            } else if step.is_sign_negative() {
                -&step_min
            } else {
                step_min.clone()
            };
        }
        let u = &x + &step;
        if !between(&u, &a, &b) || u == x {
            return Err(Error::NoConvergence);
        }
        let fu = samples.at(&u)?;
        if fu <= fx {
            if u < x {
                b = x.clone();
            } else {
                a = x.clone();
            }
            (z, fz) = (y, fy);
            (y, fy) = (x, fx);
            (x, fx) = (u, fu);
        } else {
            if u < x {
                a = u.clone();
            } else {
                b = u.clone();
            }
            if fu <= fy || y == x {
                (z, fz) = (y, fy);
                (y, fy) = (u, fu);
            } else if fu <= fz || z == x || z == y {
                (z, fz) = (u, fu);
            }
        }
    }
}
