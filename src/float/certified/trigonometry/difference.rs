//! Evaluate cos(t) − 1 without subtracting nearly equal numbers.
//! Reduce first, then use −2 sin²(t/2) near the zeros.

use super::*;

impl Float {
    checked_function!(
        checked_cosm1,
        checked_cosm1_with_limit,
        Cosm1,
        "Correctly rounded cos(x) − 1 for a finite input in radians."
    );
    checked_function!(
        checked_cospi_m1,
        checked_cospi_m1_with_limit,
        CospiM1,
        "Correctly rounded cos(πx) − 1 for finite x."
    );

    /// Returns cos(x) − 1 in radians with one rounding. Either signed
    /// zero gives +0 and nonfinite inputs give NaN. See [`Self::checked_cosm1`].
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// assert_eq!(x.cosm1(64, Nearest),
    ///            Float::from_int_exp(&Int::MINUS_ONE, -1001, 64, Nearest));
    /// ```
    pub fn cosm1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_cosm1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("cosm1 evaluation failed")
    }

    /// Returns cos(πx) − 1 with one rounding. Even integers give +0,
    /// odd integers give −2 and half-integers give −1. Nonfinite inputs
    /// give NaN. See [`Self::checked_cospi_m1`] for fallible evaluation.
    pub fn cospi_m1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_cospi_m1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("cospi_m1 evaluation failed")
    }
}

// If sin(t/2) lies in (mid ± radius)·2^exp with known sign,
// square its magnitude bounds exactly before the final rounding.
fn square(mid: Int, radius: Int, exp: i128, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    let m = mid.abs();
    if m <= radius {
        return Ok(None);
    }
    agree_bounds(
        -m.add(&radius).square(),
        -m.sub(&radius).square(),
        2 * exp + 1,
        p,
        mode,
    )
}

fn reduced(
    q: u64,
    r: Int,
    error: Int,
    w: u64,
    j: u64,
    p: u64,
    mode: RoundingMode,
) -> Result<Option<Float>> {
    let scale = -i128::from(w);
    if q == 0 {
        // One unit for truncating the angle, one for its error bound.
        let half = r.div_2k_trunc(1);
        let error = error.div_2k_trunc(1).add_u64(2);
        let (s, radius) = component(half, error, w, j, true);
        return square(s, radius, scale, p, mode);
    }
    if q == 2 {
        // The exact residual is nonzero. Near a minimum even a
        // coarse argument bound can prove 0 < 1−cos(r) < r²/2.
        let bits = i128::from(r.abs().add(&error).bit_len());
        if 2 * (bits + scale) <= -i128::from(p) {
            return perturb(&iflt(-2, 1), false, p, mode).map(Some);
        }
    }
    let (v, radius) = component(r, error, w, j, q % 2 != 0);
    let v = if q == 3 { v } else { -v };
    agree(v.sub(&Int::ONE.mul_2k(w)), radius, scale, p, mode)
}

pub(in crate::float::certified) fn cosm1(
    x: &Float,
    scaled: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    if !scaled {
        let e = top(x);
        if e < -2 {
            // 0 < cos(x)−1+x²/2 < x⁴/24.
            if let Some(answer) = relative::half_square(x, Function::Cosm1, p, mode) {
                return answer;
            }
            if e < -16 || p < 192 {
                return refine(p, limit, |w| {
                    let (s, radius) = tiny_sine(x.significand().unwrap(), false, e - 1, w, None)?;
                    square(s, radius, e - 1 - i128::from(w), p, mode)
                });
            }
        }
        return radians(x, p, limit, |q, r, error, w, j| {
            reduced(q, r, error, w, j, p, mode)
        });
    }

    let (q, f, neg, d) = turns(x);
    if f.is_zero() {
        return Ok(match q {
            0 => Float::zero(p),
            2 => iflt(-2, p),
            _ => iflt(-1, p),
        });
    }
    // |t| < 2^(e+2) for the reduced angle t = ±(π/2) f·2^−d.
    let e = i128::from(f.bit_len()) - 1 - i128::from(d);
    if q % 2 == 1 && e + 2 < -i128::from(p) {
        // The correction to −1 is ±sin(t), smaller than half the
        // narrower spacing. The exact residual determines its sign.
        return perturb(&iflt(-1, 1), (q == 1) ^ neg, p, mode);
    }
    if q == 2 && 2 * (e + 2) <= -i128::from(p) {
        return perturb(&iflt(-2, 1), false, p, mode);
    }
    if q == 0 && e < -16 {
        return refine(p, limit, |w| {
            let (s, radius) = tiny_sine(&f, false, e - 1, w, Some(&constant(true, w)))?;
            square(s, radius, e - 1 - i128::from(w), p, mode)
        });
    }
    let j = steps(p, 0, limit);
    refine(p + 2 * j, limit, |w| {
        let (r, error) = phase(&f, neg, d, w, &constant(true, w))?;
        reduced(q, r, error, w, j, p, mode)
    })
}
