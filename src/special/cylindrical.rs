//! Integer-order Bessel functions. Use the real ascending series from
//! DLMF 10.2.2, 10.8.1, 10.25.2 and 10.31.1. The normal and harmonic-
//! weighted sums share the same term recurrence and tail estimate.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::TowardPositive as Up;

#[derive(Clone, Copy)]
enum Kind {
    J,
    I,
    Y,
    K,
}

fn large(x: &Float, n: u64, w: u64, kind: Kind) -> Result<B> {
    use super::asymptotic::{Series, expansion, sin_cos, sqrt};
    let x = B::point(&x.round(w, Nearest));
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let two = B::integer(2, w);
    match kind {
        Kind::J | Kind::Y => {
            let (a, b) = expansion(&x, Some(n), Series::Oscillatory)?;
            let shift = pi.mul(&B::integer(2 * n + 1, w))?.div(&B::integer(4, w))?;
            let (s, c) = sin_cos(&x.sub(&shift))?;
            let y = if matches!(kind, Kind::J) {
                c.mul(&a)?.sub(&s.mul(&b)?)
            } else {
                s.mul(&a)?.add(&c.mul(&b)?)
            };
            y.mul(&sqrt(&two.div(&pi.mul(&x)?)?)?)
        }
        Kind::I => {
            let a = expansion(&x, Some(n), Series::Alternating)?.0;
            a.mul(&x.exp()?)?.div(&sqrt(&two.mul(&pi)?.mul(&x)?)?)
        }
        Kind::K => {
            let a = expansion(&x, Some(n), Series::Plain)?.0;
            a.mul(&x.neg().exp()?)?.mul(&sqrt(&pi.div(&two.mul(&x)?)?)?)
        }
    }
}

// When n² exceeds x the remainder for the order-n asymptotic
// expansion can be too large. Start instead with orders 0 and 1,
// where the same remainder bound applies, and enclose the recurrence.
fn recur(x: &Float, n: u64, w: u64, kind: Kind) -> Result<B> {
    let mut u = large(x, 0, w, kind)?;
    let mut v = large(x, 1, w, kind)?;
    let x = B::point(&x.round(w, Nearest));
    for k in 1..n {
        let term = B::integer(2 * k, w).mul(&v)?.div(&x)?;
        let next = match kind {
            Kind::J | Kind::Y => term.sub(&u),
            Kind::I => u.sub(&term),
            Kind::K => u.add(&term),
        };
        (u, v) = (v, next);
    }
    Ok(v)
}

fn evaluate(x: &Float, order: i64, p: u64, mode: RoundingMode, kind: Kind) -> Result<Float> {
    let alternate = matches!(kind, Kind::J | Kind::Y);
    let second = matches!(kind, Kind::Y | Kind::K);
    let n = order.unsigned_abs();
    let base = work(p, &[], x)?;
    if second && (x.is_sign_negative() || x.is_zero()) {
        return Err(Error::Domain);
    }
    if x.is_zero() {
        return Ok(if n == 0 { num(1, p) } else { Float::zero(p) });
    }
    let negative = n % 2 == 1 && (x.is_sign_negative() ^ (order < 0 && alternate));
    let x = x.abs();
    let max_exp = if alternate { 1024 } else { 60 };
    if n > 65536 || x > num(1, 1).checked_ldexp(max_exp)? {
        return Err(Error::ResourceLimit);
    }
    if x >= num(n * n, 64) && (x > num(16384, 32) || x >= num(base, 64)) {
        return certify(base, p, mode, |w| {
            let value = large(&x, n, w, kind)?;
            Ok(Some(if negative { value.neg() } else { value }))
        });
    }
    if x > num(16384, 32) {
        if x.checked_ldexp(7)? < num(n * n, 64) {
            return Err(Error::ResourceLimit);
        }
        // The direct expansion above handles x >= n², so x fits
        // into u64 here. Extra guard bits absorb the amplification
        // of the initial enclosure along the three-term recurrence.
        let guard = 4 * (n * n).div_ceil(x.trunc().unwrap().to_u64().unwrap());
        return certify(base + guard, p, mode, |w| {
            let value = recur(&x, n, w, kind)?;
            Ok(Some(if negative { value.neg() } else { value }))
        });
    }
    // K loses about 2 log₂(e)·x bits. Extra working bits accelerate
    // the proof, but the final endpoint test alone decides the result.
    let guard = if alternate || second {
        3 * x.trunc().unwrap().to_u64().unwrap()
    } else {
        0
    };
    let factorial = Int::factorial(n);
    certify(base + guard, p, mode, |w| {
        let one = B::integer(1, w);
        let two = B::integer(2, w);
        let z = x.checked_div(&two.lo, w, Nearest)?;
        let z2 = B::at(|m| z.checked_mul(&z, w, m))?;
        let power = B::at(|m| z.checked_pow(&num(n, w), w, m))?;
        let fact = B::at(|m| Ok(Float::from_int(&factorial, w, m)))?;
        let factor = power.div(&fact)?;
        if !second && factor.lo == factor.hi && z2.hi < one.lo.checked_ldexp(-i128::from(w) - 3)? {
            // Every successive magnitude ratio is at most z², so
            // the correction is nonzero with relative magnitude below
            // 2 z². An adjacent (w+1)-bit value on the same side of
            // the exact factor has the same p-bit rounding in all modes.
            let exact = factor.lo.round(w + 1, Nearest);
            let witness = if alternate {
                exact.next_down()
            } else {
                exact.next_up()
            };
            return Ok(Some(B::point(&if negative {
                witness.neg()
            } else {
                witness
            })));
        }
        let mut t = one.clone();
        let mut sum = t.clone();
        let mut h = B::integer(0, w);
        if second {
            let euler = B::at(|m| Float::checked_euler_gamma(w, m))?;
            h = two.mul(&euler)?.neg();
            for k in 1..=n {
                h = h.add(&one.div(&B::integer(k, w))?);
            }
        }
        let mut weighted = h.clone();
        let half = Float::from_f64(0.5, w, Nearest);
        let eps = one.hi.ulp();
        for k in 1..=8 * w + 128 {
            let ratio = z2.div(&B::integer(k * (k + n), w))?;
            t = t.mul(&ratio)?;
            if second {
                h = h
                    .add(&one.div(&B::integer(k, w))?)
                    .add(&one.div(&B::integer(k + n, w))?);
            }
            if ratio.hi <= half && t.hi <= eps {
                // Subsequent terms shrink by at least ½. The harmonic
                // weight h grows by at most 2 per term in absolute value.
                // Σ 2^(-j) (|h| + 2j) = 2|h| + 4.
                let r = t.hi.checked_mul(&two.hi, w, Up)?;
                sum = sum.widen(&r);
                if second {
                    let size = h.magnitude().add(&two.hi, w, Up);
                    weighted = weighted.widen(&r.checked_mul(&size, w, Up)?);
                }
                let primary = sum.mul(&factor)?;
                let value = if !second {
                    primary
                } else {
                    let mut finite = B::integer(0, w);
                    if n != 0 {
                        // First term (n−1)! / z^n.
                        let mut t = fact.div(&B::integer(n, w))?.div(&power)?;
                        finite = t.clone();
                        for j in 1..n {
                            t = t.mul(&z2)?.div(&B::integer(j * (n - j), w))?;
                            finite = if !alternate && j % 2 == 1 {
                                finite.sub(&t)
                            } else {
                                finite.add(&t)
                            };
                        }
                    }
                    let log = B::at(|m| z.checked_ln(w, m))?;
                    let part = weighted.mul(&factor)?.sub(&two.mul(&log)?.mul(&primary)?);
                    if alternate {
                        part.neg()
                            .sub(&finite)
                            .div(&B::at(|m| Float::checked_pi(w, m))?)?
                    } else {
                        let total = if n % 2 == 1 {
                            finite.sub(&part)
                        } else {
                            finite.add(&part)
                        };
                        total.div(&two)?
                    }
                };
                return Ok(Some(if negative { value.neg() } else { value }));
            }
            let signed = if alternate && k % 2 == 1 {
                t.neg()
            } else {
                t.clone()
            };
            sum = sum.add(&signed);
            if second {
                weighted = weighted.add(&signed.mul(&h)?);
            }
        }
        Err(Error::NoConvergence)
    })
}

macro_rules! cylindrical {
    ($name:ident, $kind:ident, $description:literal) => {
        #[doc=$description]
        ///
        /// Supports |n| ≤ 65,536 and |x| ≤ 2¹⁰²⁴ for J, Y or
        /// |x| ≤ 2⁶⁰ for I, K. Beyond |x| = 16,384, the expansion
        /// and recurrence require n² ≤ 128 |x|.
        /// Unsupported inputs and unresolved high precisions return
        /// [`Error::ResourceLimit`]. See [`crate::special`] for other errors.
        pub fn $name(&self, n: i64, p: u64, mode: RoundingMode) -> Result<Float> {
            evaluate(self, n, p, mode, Kind::$kind)
        }
    };
}

impl Float {
    cylindrical!(
        checked_bessel_j,
        J,
        "Correctly rounded Bessel Jₙ(x) for finite real x."
    );
    cylindrical!(
        checked_bessel_i,
        I,
        "Correctly rounded modified Bessel Iₙ(x) for finite real x."
    );
    cylindrical!(
        checked_bessel_y,
        Y,
        "Correctly rounded Bessel Yₙ(x) for finite x > 0."
    );
    cylindrical!(
        checked_bessel_k,
        K,
        "Correctly rounded modified Bessel Kₙ(x) for finite x > 0."
    );
}
