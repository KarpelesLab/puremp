//! Sine and cosine integrals. The ascending series retain the binary
//! scale of the first term. The two oscillatory tails share their phase.

mod hyperbolic;

use super::bounds::Bounds as B;
use super::*;
use crate::{ArithmeticScratch, Nat};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

const MAX_WORK: u64 = 1 << 24;
const MAX_DEGREE: u64 = 1 << 20;
const SERIES_LIMIT: u64 = 16384;

#[derive(Clone, Copy, PartialEq)]
enum Integral {
    Si,
    Ci,
    Cin,
    Pair,
}

impl Float {
    /// Correctly rounded sine integral Si(x) = ∫₀ˣ sin(t)/t dt.
    /// Preserves signed zero. See [`crate::special`] for limits.
    pub fn checked_si(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        circular(self, Integral::Si, p, mode).map(|v| v.0)
    }

    /// Correctly rounded cosine integral Ci(x) = −∫ₓ^∞ cos(t)/t dt
    /// for positive x. See [`crate::special`] for limits.
    pub fn checked_ci(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        circular(self, Integral::Ci, p, mode).map(|v| v.0)
    }

    /// Correctly rounded entire cosine integral Cin(x) = ∫₀ˣ (1−cos(t))/t dt.
    /// This even function has value +0 at either zero. Computing the
    /// series directly avoids cancellation in γ + ln|x| − Ci(|x|).
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// assert_eq!(x.checked_cin(64, Nearest)?, x.ldexp(-502));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_cin(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        circular(self, Integral::Cin, p, mode).map(|v| v.0)
    }

    /// Correctly rounded (Si(x), Ci(x)) for positive x. Both components
    /// use the requested rounding mode and share the phase and asymptotic
    /// sums at large x. See [`crate::special`] for limits.
    pub fn checked_si_ci(&self, p: u64, mode: RoundingMode) -> Result<(Float, Float)> {
        circular(self, Integral::Pair, p, mode).map(|(s, c)| (s, c.unwrap()))
    }
}

fn top(x: &Float) -> i64 {
    // work() has checked both the input precision and leading exponent.
    x.exponent().unwrap() + (x.precision() - 1) as i64
}

fn rounded(b: B, p: u64, mode: RoundingMode) -> Option<Float> {
    let lo = b.lo.round(p, mode);
    let hi = b.hi.round(p, mode);
    (lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo)
}

// The neighbours of a correctly rounded nonzero result enclose the exact value.
fn neighbours(x: Float) -> B {
    B {
        lo: x.next_down(),
        hi: x.next_up(),
    }
}

fn gamma_log(x: &Float, w: u64) -> Result<B> {
    let g = neighbours(Float::checked_euler_gamma(w, Nearest)?);
    let l = x.checked_ln(w, Nearest)?;
    Ok(if l.is_zero() {
        g
    } else {
        g.add(&neighbours(l))
    })
}

fn half_pi(w: u64) -> Result<B> {
    Ok(neighbours(
        Float::checked_pi(w, Nearest)?.checked_ldexp(-1)?,
    ))
}

// Enclose an integer centre ± a radius in units of 2^scale.
// At small x an exact partial sum can sit on a rounding boundary.
// strict gives the sign of a tail smaller than the rounding grid.
struct Series {
    mid: Int,
    radius: Int,
    scale: i64,
    strict: Option<bool>,
}

impl Series {
    fn bounds(&self, w: u64) -> B {
        B {
            lo: Float::from_int_exp(&self.mid.sub(&self.radius), self.scale, w, Down),
            hi: Float::from_int_exp(&self.mid.add(&self.radius), self.scale, w, Up),
        }
    }

    fn round(mut self, negative: bool, p: u64, mode: RoundingMode) -> Option<Float> {
        if let Some(positive) = self.strict {
            // For 0 < x < 1 the scaled results are ≥ 1/8 before
            // multiplication by 2^w. All p-bit breakpoints, including
            // midpoints, are thus even integer units as w ≥ p+48.
            let m = self.mid.mul_2k(1);
            let m = if positive { m.add_u64(1) } else { m.sub_u64(1) };
            let y = if negative { -m } else { m };
            return Some(Float::from_int_exp(&y, self.scale - 1, p, mode));
        }
        if negative {
            self.mid = -self.mid;
        }
        let lo = Float::from_int_exp(&self.mid.sub(&self.radius), self.scale, p, mode);
        let hi = Float::from_int_exp(&self.mid.add(&self.radius), self.scale, p, mode);
        (lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo)
    }
}

struct Ascending {
    mantissa: Nat,
    square: Nat,
    shift: u64,
    exponent: i64,
    loss: u64,
}

impl Ascending {
    fn new(x: &Float) -> Result<Self> {
        if x > &num(SERIES_LIMIT, 64) {
            return Err(Error::ResourceLimit);
        }
        let ceil = x.ceil().unwrap().to_u64().unwrap();
        let sig = x.significand().unwrap();
        let tz = sig.trailing_zeros();
        let mantissa = sig.shr(tz);
        let shift = 2 * (x.exponent().unwrap() + tz as i64);
        let square = mantissa.square().shl(shift.max(0) as u64);
        Ok(Self {
            mantissa,
            square,
            shift: (-shift).max(0) as u64,
            exponent: top(x),
            loss: (3 * ceil).div_ceil(2),
        })
    }

    // Use the odd terms for Si(x), the even terms for Cin(x).
    // With no alternating signs these give Shi(x) and Chi(x)−γ−ln x.
    // t_j = x^j/(j j!), t_{j+2}/t_j = j x² / ((j+1)(j+2)²).
    // The exact dyadic x² is stored as square·2^(−shift). Both floors
    // in the update compose into one, costing less than one unit.
    // Each unit lost, including at the first zero, affects this and
    // all later terms by at most Σ x^(2k)/(2k)! ≤ exp(x) ≤ 2^loss.
    // This also bounds the omitted tail, even before the peak.
    fn sum(&self, odd: bool, alternating: bool, w: u64) -> Result<Series> {
        let scale = self.exponent * if odd { 1 } else { 2 } - w as i64;
        let bits = self.mantissa.bit_len() as i64 - 1;
        let (first, shift) = if odd {
            (&self.mantissa, w as i64 - bits)
        } else {
            // Cin starts at x²/4. The integer square already includes
            // a left shift when x has a positive stored power of two.
            (&self.square, -scale - 2 - self.shift as i64)
        };
        let mut term = if shift >= 0 {
            first.shl(shift as u64)
        } else {
            first.shr((-shift) as u64)
        };
        let mut exact = self.exponent < 0 && shift >= 0;
        let mut pos = term.clone();
        let mut neg = Nat::zero();
        let mut scratch = ArithmeticScratch::new();
        let mut product = Nat::zero();
        let mut j = if odd { 1u64 } else { 2 };
        let mut positive = !alternating;
        while j + 2 <= MAX_DEGREE {
            let d = (j + 1) * (j + 2).pow(2);
            term.mul_assign_u64(j);
            let shifted_exactly = exact && term.trailing_zeros() >= self.shift;
            scratch.mul_shr_into(&mut product, &term, &self.square, self.shift);
            let prior_exact = exact;
            if shifted_exactly {
                let (next, rem) = product.divmod_small(d);
                term = next;
                exact = rem == 0;
            } else {
                term.assign_div_word(&product, d);
                exact = false;
            }
            if term.is_zero() {
                // At x<1 the alternating tail lies strictly between
                // zero and the first omitted term, with that term's sign.
                // For positive terms the tail is < 2 units. An even
                // centre then has the same rounding as a half-unit
                // perturbation since all breakpoints are even units.
                let strict = prior_exact && (alternating || !pos.bit(0));
                return Ok(Series {
                    mid: Int::from(pos).sub(&Int::from(neg)),
                    radius: Int::from_u64(j + 2).mul_2k(self.loss),
                    scale,
                    strict: strict.then_some(positive),
                });
            }
            let sum = if positive { &mut pos } else { &mut neg };
            sum.add_assign_limbs(term.as_limbs());
            positive = !alternating || !positive;
            j += 2;
        }
        Err(Error::NoConvergence)
    }
}

// The auxiliary factors F, G are ∫₀^∞ exp(−t) t^j/(1+(t/x)²) dt,
// j=0,1 respectively. Expanding the denominator gives alternating
// factorial terms. The geometric remainder inside the integral is
// bounded by the first omitted term even if the series diverges.
fn auxiliary(z: &Nat, odd: bool, w: u64, degree: u64) -> B {
    let mut term = Nat::one().shl(w);
    let mut sum = term.clone();
    let mut next = Nat::zero();
    let mut scratch = ArithmeticScratch::new();
    let mut j = u64::from(odd);
    let mut positive = false;
    loop {
        let factor = (j + 1) * (j + 2);
        term.mul_assign_u64(factor);
        scratch.mul_shr_into(&mut next, &term, z, w);
        core::mem::swap(&mut term, &mut next);
        j += 2;
        if term.is_zero() || j + 2 > degree {
            // For j ≤ degree ≤ x, successive factors j(j−1)/x² ≤ 1.
            // Before multiplying by z, the term is at most 6 units
            // of 2^w: it starts at 2 or 6 and can only decrease.
            // z has <7 units of error, so each local error is <43.
            // Its contribution to the alternating sum is ≤43 as the
            // propagation factors decrease the term magnitudes. Add
            // another 43 per step for the omitted term's uncertainty.
            let radius = Int::from(term).add_u64(86 * j);
            return Series {
                mid: Int::from(sum),
                radius,
                scale: -(w as i64),
                strict: None,
            }
            .bounds(w);
        }
        if positive {
            sum.add_assign_limbs(term.as_limbs());
        } else {
            sum.sub_assign_limbs(term.as_limbs());
        }
        positive = !positive;
    }
}

fn tails(x: &Float, w: u64) -> Result<(B, B)> {
    // x > 0. Keep x itself exact during argument reduction. The
    // required number of bits of π grows with the input exponent.
    let limit = (w + top(x) as u64 + 4096).min(MAX_WORK);
    let (s, c) = x.checked_sin_cos_with_limit(w, Nearest, limit)?;
    let (s, c) = (neighbours(s), neighbours(c));
    let inv = B::at(|m| num(1, w).checked_div(x, w, m))?;
    let inv2 = inv.mul(&inv)?;
    // Two copies of the rounded reciprocal, one rounded product
    // and one floor cost < 7 units of 2^−w in 1/x².
    let z = inv2.lo.checked_ldexp(w)?.trunc().unwrap().into_magnitude();
    let cap = w.min(MAX_DEGREE);
    let degree = if x >= &num(cap, 64) {
        cap
    } else {
        x.trunc().unwrap().to_u64().unwrap()
    };
    let f = auxiliary(&z, false, w, degree).mul(&inv)?;
    let g = auxiliary(&z, true, w, degree).mul(&inv2)?;
    // Integration by parts, or the Laplace representation of 1/t,
    // gives π/2 − Si = f cos(x) + g sin(x), Ci = f sin(x) − g cos(x).
    Ok((f.mul(&c)?.add(&g.mul(&s)?), f.mul(&s)?.sub(&g.mul(&c)?)))
}

fn circular(x: &Float, op: Integral, p: u64, mode: RoundingMode) -> Result<(Float, Option<Float>)> {
    use Integral::*;
    work(p, &[], x)?;
    if matches!(op, Ci | Pair) && (x.is_zero() || x.is_sign_negative()) {
        return Err(Error::Domain);
    }
    if x.is_zero() {
        return Ok((
            if op == Si {
                x.round(p, mode)
            } else {
                Float::zero(p)
            },
            None,
        ));
    }
    let a = x.abs();
    let negative = x.is_sign_negative();
    for extra in [0, 64, 256, 1024, 4096] {
        let w = p + 48 + extra;
        if w > MAX_WORK {
            break;
        }
        // The smallest factorial term is near j=x and of order
        // √x exp(−x). Try the tail when x ≥ 3w/4. The actual
        // remainder bound decides the rounding.
        let (s, c) = if a < num((3 * w).div_ceil(4), 64) {
            let series = Ascending::new(&a)?;
            let bits = w + series.loss;
            if bits > MAX_WORK {
                break;
            }
            let s = if matches!(op, Si | Pair) {
                series.sum(true, true, bits)?.round(negative, p, mode)
            } else {
                None
            };
            let c = if op == Si {
                None
            } else {
                let even = series.sum(false, true, bits)?;
                if op == Cin {
                    even.round(false, p, mode)
                } else {
                    rounded(gamma_log(&a, w)?.sub(&even.bounds(w)), p, mode)
                }
            };
            (s, c)
        } else if top(&a) >= w as i64 && matches!(op, Si | Cin) {
            // Both oscillatory corrections are bounded by 1/x+1/x².
            // Try the limit first, avoiding a possibly huge reduction.
            let r = num(2, w).checked_div(&a, w, Up)?;
            if op == Si {
                let h = half_pi(w)?.widen(&r);
                (rounded(if negative { h.neg() } else { h }, p, mode), None)
            } else {
                (None, rounded(gamma_log(&a, w)?.widen(&r), p, mode))
            }
        } else {
            let (tail, ci) = tails(&a, w)?;
            let s = if matches!(op, Si | Pair) {
                let b = half_pi(w)?.sub(&tail);
                rounded(if negative { b.neg() } else { b }, p, mode)
            } else {
                None
            };
            let c = match op {
                Si => None,
                Cin => rounded(gamma_log(&a, w)?.sub(&ci), p, mode),
                _ => rounded(ci, p, mode),
            };
            (s, c)
        };
        match (op, s, c) {
            (Pair, Some(s), Some(c)) => return Ok((s, Some(c))),
            (Si, Some(s), _) => return Ok((s, None)),
            (Ci | Cin, _, Some(c)) => return Ok((c, None)),
            _ => {}
        }
    }
    Err(Error::ResourceLimit)
}
