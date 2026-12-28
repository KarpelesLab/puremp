//! Logistic probabilities, their logarithms and the inverse log odds.
//! Keep the exponential's binary scale separate throughout the tails.

use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

impl Float {
    checked_function!(
        checked_sigmoid,
        checked_sigmoid_with_limit,
        Sigmoid,
        "Correctly rounded logistic sigmoid 1/(1 + exp(−x)) for finite x."
    );
    checked_function!(
        checked_softplus,
        checked_softplus_with_limit,
        Softplus,
        "Correctly rounded softplus ln(1 + exp(x)) for finite x."
    );
    checked_function!(
        checked_log_sigmoid,
        checked_log_sigmoid_with_limit,
        LogSigmoid,
        "Correctly rounded logarithm of the logistic sigmoid for finite x."
    );
    checked_function!(
        checked_logit,
        checked_logit_with_limit,
        Logit,
        "Correctly rounded log odds ln(x/(1 − x)) for 0 < x < 1."
    );

    /// Logistic sigmoid 1/(1 + exp(−x)). At ±0 the result is 1/2.
    /// Negative and positive infinity give +0 and 1, respectively.
    /// See [`Self::checked_sigmoid`] for fallible evaluation.
    pub fn sigmoid(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return if self.is_sign_negative() {
                Self::zero(p)
            } else {
                iflt(1, p)
            };
        }
        self.checked_sigmoid_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sigmoid evaluation failed")
    }

    /// Softplus ln(1 + exp(x)), rounded once without forming a large
    /// exponential. Negative infinity gives +0 and positive infinity
    /// gives +∞. See [`Self::checked_softplus`].
    pub fn softplus(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.exp(p, mode);
        }
        self.checked_softplus_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("softplus evaluation failed")
    }

    /// Logarithm of the logistic sigmoid, −ln(1 + exp(−x)). Negative
    /// infinity gives −∞ and positive infinity gives −0. A finite
    /// positive x retains the negative tail even if the sigmoid rounds
    /// to one. See [`Self::checked_log_sigmoid`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = Float::from_f64(1000., 53, Nearest);
    /// assert_eq!(x.sigmoid(53, Nearest).to_f64(), 1.);
    /// assert!(x.log_sigmoid(53, Nearest) < Float::zero(53));
    /// ```
    pub fn log_sigmoid(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return if self.is_infinite() && !self.is_sign_negative() {
                Self::neg_zero(p)
            } else {
                self.round(p, mode)
            };
        }
        self.checked_log_sigmoid_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log_sigmoid evaluation failed")
    }

    /// Log odds ln(x/(1 − x)), the inverse of [`Self::sigmoid`]. Zero
    /// gives −∞, one gives +∞, and values outside [0, 1] give NaN.
    /// See [`Self::checked_logit`] for finite results on (0, 1).
    pub fn logit(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_zero() {
            return Self::neg_infinity(p);
        }
        if self == &iflt(1, 1) {
            return Self::infinity(p);
        }
        if !self.is_finite() || self.is_sign_negative() || top(self) >= 0 {
            return Self::nan(p);
        }
        self.checked_logit_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("logit evaluation failed")
    }
}

fn logit(x: &Float, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if x.is_zero() || x.is_sign_negative() || top(x) >= 0 {
        return Err(Error::Domain);
    }
    let e = top(x);
    let one = iflt(1, 1);
    if e >= -2 {
        // 1/2 ≤ 2x < 2. The exact difference preserves arbitrarily
        // close neighbours of 1/2. Scaling the rounded atanh by two
        // preserves the rounding direction, including at a midpoint.
        let t = x.ldexp(1).sub(&one, x.precision(), Nearest);
        return t.checked_atanh_with_limit(p, mode, limit)?.checked_ldexp(1);
    }
    refine(p, limit, |w| {
        let (mid, radius) = if e < -i128::from(w) {
            // −ln(1−x) < 2x < 2·2^−w. Avoid forming the quotient
            // when its exponent would underflow at working precision.
            let (mid, radius) = logarithm(x, w)?;
            (mid, radius.add_u64(2))
        } else {
            // Round the denominator up and the quotient down. Both
            // relative errors are below u=2^(1−w). For w≥2 the log
            // error is bounded by ln(1+u)−ln(1−u) ≤ 3u.
            if w < 2 {
                return Ok(None);
            }
            let ratio = x.checked_div(&one.checked_sub(x, w, Up)?, w, Down)?;
            let (mid, radius) = logarithm(&ratio, w)?;
            (mid, radius.add_u64(6))
        };
        agree(mid, radius, -i128::from(w), p, mode)
    })
}

// Near 1/2 use σ(x)=1/2+tanh(x/2)/2. The slope is at most
// 1/4 and the first correction to 1/2+x/4 is opposite in sign
// to x with magnitude below |x|³ (integrate tanh²(t) ≤ t²).
fn small_sigmoid(x: &Float, p: u64, mode: RoundingMode) -> Option<Result<Float>> {
    let e = top(x);
    let neg = x.is_sign_negative();
    if e < -i128::from(p) {
        return Some(perturb(&iflt(1, 1).ldexp(-1), !neg, p, mode));
    }
    let sig = x.significand().unwrap();
    let tz = sig.trailing_zeros();
    let m = i128::from(x.precision() - tz);
    // The linear approximation lies on the grid of 2^(e−m−1).
    // All nearby breakpoints lie on the grid of 2^(−p−2).
    let scale = e - m - 1;
    if 3 * (e + 1) > scale.min(-i128::from(p) - 2) {
        return None;
    }
    let half = Nat::one().shl((m - e) as u64);
    let delta = sig.shr(tz);
    let linear = if neg {
        half.checked_sub(&delta).unwrap()
    } else {
        half.add(&delta)
    };
    Some(perturb_sig(false, &linear, scale, neg, p, mode))
}

// Truncate a nonnegative integer times a power of two, including
// shifts beyond the range of the Float exponent type.
fn scaled(n: &Int, shift: i128) -> Int {
    if shift >= 0 {
        n.mul_2k(shift as u64)
    } else if -shift >= i128::from(n.bit_len()) {
        Int::ZERO
    } else {
        n.div_2k_trunc((-shift) as u64)
    }
}

pub(super) fn transform(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    if op == Function::Logit {
        return logit(x, p, mode, limit);
    }
    let sigmoid = op == Function::Sigmoid;
    let negative = op == Function::LogSigmoid;
    // log_sigmoid(x) = −softplus(−x). Apply the sign to each
    // enclosure before the final rounding, including at signed zero.
    if x.is_zero() {
        if sigmoid {
            return Ok(iflt(1, p).ldexp(-1));
        }
        return refine(p, limit, |w| {
            let c = constant(false, w);
            agree(
                if negative { -c } else { c },
                Int::from(2),
                -i128::from(w),
                p,
                mode,
            )
        });
    }
    let e = top(x);
    let tail = x.is_sign_negative() != negative;
    if sigmoid {
        if e < -1
            && let Some(y) = small_sigmoid(x, p, mode)
        {
            return y;
        }
        // 0 < 1−σ(x) < exp(−x) < 2^−x.
        if !tail && e >= 0 && x >= &iflt(p as i64 + 1, 64) {
            return perturb(&iflt(1, 1), false, p, mode);
        }
    } else if !tail && e >= 0 {
        // Softplus(a) = a + ln(1+exp(−a)), a=|x|. When the
        // strictly positive correction is below the common grid
        // of a and all p-bit breakpoints, only its sign matters.
        let sig = x.significand().unwrap();
        let bits = x.precision() - sig.trailing_zeros();
        let cutoff = i128::from(bits.max(p + 2)) - e - 1;
        if cutoff <= 1
            || x.cmp_abs(&Float::from_int(&Int::from_i128(cutoff), 128, Nearest))
                .unwrap()
                .is_ge()
        {
            return perturb_sig(
                negative,
                sig,
                i128::from(x.exponent().unwrap()),
                true,
                p,
                mode,
            );
        }
    }
    if e >= 63 {
        return Err(Error::Overflow);
    }
    let a = if x.is_sign_negative() {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x.neg())
    };
    let extra = e.max(0) as u64;
    let j = halvings(p, extra, limit, true);
    refine(p + extra + 2 * j, limit, |w| {
        let local = w - extra;
        let bits = i128::from(local);
        if !sigmoid && e < -bits {
            // Both logarithmic transforms are 1-Lipschitz and have
            // magnitude ln(2) at zero. The constant costs two units.
            let c = constant(false, local);
            return agree(if negative { -c } else { c }, Int::from(3), -bits, p, mode);
        }
        let Some((lo, hi, k)) = elementary::exp_bounds(&a, false, w, extra, j)? else {
            return Ok(None);
        };
        if !lo.is_positive() {
            return Ok(None);
        }
        let span = hi.sub(&lo);
        // t=exp(−|x|) lies in [lo,hi]·2^k. Both t/(1+t) and ln(1+t)
        // are below t by less than t². If t² < 2^k the entire nonlinear
        // correction costs one unit, even outside the Float exponent range.
        let (mid, radius, scale) = if tail && 2 * i128::from(hi.bit_len()) + k <= 0 {
            (lo, span.add_u64(1), k)
        } else if sigmoid {
            // At t0=lo·2^k, truncate 1+t0 in units of 2^−local.
            // The derivatives of both rational functions are bounded
            // by one, so the input uncertainty costs at most the span.
            let den = Int::ONE.mul_2k(local).add(&scaled(&lo, k + bits));
            if tail {
                let mid = lo.mul_2k(local).div_trunc(&den);
                // The denominator truncation costs ≤ lo·2^−local
                // in units of 2^k. Charge both floors as well.
                let radius = span.add(&lo.div_2k_trunc(local)).add_u64(2);
                (mid, radius, k)
            } else {
                let mid = Int::ONE.mul_2k(2 * local).div_trunc(&den);
                (mid, scaled(&span, k + bits).add_u64(3), -bits)
            }
        } else if !tail && i128::from(hi.bit_len()) + k <= -bits {
            // The correction and the truncation of |x| cost ≤ 1 each.
            let shift = i128::from(x.exponent().unwrap()) + bits;
            let m = shifted_magnitude(x.significand().unwrap(), shift)?;
            (Int::from(m), Int::from(2), -bits)
        } else {
            // The tail tests above bound |k| by a small multiple of
            // the working precision. ln(1+t) has slope at most one.
            let t = Float::from_int_exp(&lo, k as i64, u64::from(lo.bit_len()), Nearest);
            let (mid, radius, scale) = elementary::log_one_plus(&t, local)?;
            let radius = radius.add(&scaled(&span, k + bits - scale)).add_u64(1);
            if tail {
                (mid, radius, scale - bits)
            } else {
                let shift = i128::from(x.exponent().unwrap()) + bits;
                let m = shifted_magnitude(x.significand().unwrap(), shift)?;
                // One unit each for rescaling the center and radius,
                // and for truncating the positive linear term.
                (
                    Int::from(m).add(&scaled(&mid, scale)),
                    scaled(&radius, scale).add_u64(3),
                    -bits,
                )
            }
        };
        agree(if negative { -mid } else { mid }, radius, scale, p, mode)
    })
}
