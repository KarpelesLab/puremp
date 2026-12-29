//! Hyperbolic and exponential integrals from common ascending series
//! and factorial asymptotics with the exponential scale kept separate.

use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Ei,
    E1,
    Shi,
    Chi,
    Pair,
}

impl Float {
    /// Correctly rounded real exponential integral Ei(self), taking the
    /// principal value for positive arguments. Zero gives [`Error::Domain`].
    /// The power series supports |x| ≤ 16,384. Larger arguments use
    /// bounded asymptotic expansions. Unresolved rounding can give
    /// [`Error::ResourceLimit`]. See [`crate::special`] for other limits.
    pub fn checked_ei(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(self, Kind::Ei, p, mode).map(|v| v.0)
    }

    /// Correctly rounded exponential integral E₁(self) = −Ei(−self)
    /// for positive self. See [`Float::checked_ei`] for limits.
    pub fn checked_e1(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(self, Kind::E1, p, mode).map(|v| v.0)
    }

    /// Correctly rounded hyperbolic sine integral Shi(x) = ∫₀ˣ sinh(t)/t dt.
    /// Preserves signed zero. See [`Float::checked_ei`] for limits.
    pub fn checked_shi(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(self, Kind::Shi, p, mode).map(|v| v.0)
    }

    /// Correctly rounded hyperbolic cosine integral
    /// Chi(x) = γ + ln(x) + ∫₀ˣ (cosh(t)−1)/t dt for positive x.
    /// See [`Float::checked_ei`] for limits.
    pub fn checked_chi(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(self, Kind::Chi, p, mode).map(|v| v.0)
    }

    /// Correctly rounded (Shi(x), Chi(x)) for positive x, sharing
    /// the large-argument expansion. See [`Float::checked_ei`] for limits.
    pub fn checked_shi_chi(&self, p: u64, mode: RoundingMode) -> Result<(Float, Float)> {
        evaluate(self, Kind::Pair, p, mode).map(|(s, c)| (s, c.unwrap()))
    }
}

// For E₁, expand 1/(1+t/x) geometrically in the integral
// exp(−x)/x ∫₀^∞ exp(−t)/(1+t/x) dt. Its alternating factorial
// expansion has remainder at most the first omitted term.
//
// For Ei split the integral at x/2, then integrate by parts N=⌊w/2⌋
// times. Assume x ≥ 2w+4 ≥ 4(N+1). In units of exp(x)/x the
// integral remainder is
//   N!/x^N ∫₀^(x/2) exp(−u) (1−u/x)^(−N−1) du ≤ 2·4^(−N),
// since −ln(1−u/x) ≤ 2u/x. The lower endpoint terms and Ei(x/2)
// together are bounded by (4+x) exp(−x/2) < 2^−w. Here Ei(t) ≤ exp(t)
// for t≥1, x+4 < 2^(x/8) for x≥64, and e > 2^(4/3).
// Allow one more unit for ±E₁(x), since E₁(x) ≤ exp(−x)/x.
// This encloses both 2 Shi(x) = Ei(x)+E₁(x) and 2 Chi(x) = Ei(x)−E₁(x).
fn factor(x: &Float, inv: &Float, w: u64, alternating: bool) -> Result<B> {
    let z = inv.checked_ldexp(w)?.trunc().unwrap().into_magnitude();
    let n = if alternating {
        if x >= &num(w, 64) {
            w
        } else {
            x.trunc().unwrap().to_u64().unwrap()
        }
    } else {
        w / 2
    };
    let mut term = Nat::one().shl(w);
    let mut sum = term.clone();
    let mut product = Nat::zero();
    let mut scratch = ArithmeticScratch::new();
    for k in 1..=n.min(MAX_DEGREE) {
        term.mul_assign_u64(k);
        scratch.mul_shr_into(&mut product, &term, &z, w);
        core::mem::swap(&mut term, &mut product);
        if term.is_zero() || k == n {
            // With S=2^w, z/S is below 1/x by < 2/S. Before
            // multiplying by z/S, k·term ≤ S for k ≤ x, so each
            // step loses < 3 units. For E₁ the alternating sum
            // absorbs at most 3 per step, and the omitted term is
            // at most term + 3k. For Ei the ratio ≤ 1/4 keeps each
            // term's error below 4. If a term vanishes before N the
            // remaining finite sum is < 4/(1−1/4) units.
            let radius = if alternating {
                Int::from(term).add_u64(6 * k)
            } else {
                Int::from_u64(4 * k + 16)
            };
            return Ok(Series {
                mid: Int::from(sum),
                radius,
                scale: -(w as i64),
                strict: None,
            }
            .bounds(w));
        }
        if alternating && k % 2 == 1 {
            sum.sub_assign_limbs(term.as_limbs());
        } else {
            sum.add_assign_limbs(term.as_limbs());
        }
    }
    Err(Error::NoConvergence)
}

fn large(x: &Float, w: u64, decaying: bool) -> Result<(B, i128)> {
    let inv = B::at(|m| num(1, w).checked_div(x, w, m))?;
    let f = factor(x, &inv.lo, w, decaying)?.mul(&inv)?;
    // The full exponential may overflow even when division by x
    // rescues the result. Square exp(±x/2) after normalizing it,
    // restoring the exact binary scale only after final rounding.
    let half = x.checked_ldexp(-1)?;
    let a = if decaying { -half } else { half };
    let v = a.checked_exp(w, Nearest)?;
    let e = top(&v);
    let m = neighbours(v.checked_ldexp(-e)?);
    Ok((m.mul(&m)?.mul(&f)?, 2 * i128::from(e)))
}

fn evaluate(x: &Float, op: Kind, p: u64, mode: RoundingMode) -> Result<(Float, Option<Float>)> {
    use Kind::*;
    work(p, &[], x)?;
    if x.is_zero() {
        return if op == Shi {
            Ok((x.round(p, mode), None))
        } else {
            Err(Error::Domain)
        };
    }
    let neg = x.is_sign_negative();
    if neg && matches!(op, Chi | E1 | Pair) {
        return Err(Error::Domain);
    }
    let a = x.abs();
    if top(&a) >= 63 {
        return Err(Error::Overflow);
    }
    let decaying = op == E1 || (op == Ei && neg);
    for extra in [0, 64, 256, 1024, 4096] {
        let w = p + 48 + extra;
        if w > MAX_WORK {
            break;
        }
        let threshold = if decaying {
            (3 * w).div_ceil(4)
        } else {
            2 * w + 4
        };
        if a >= num(threshold, 64) {
            let (b, scale) = large(&a, w, decaying)?;
            let scale = scale - i128::from(matches!(op, Shi | Chi | Pair));
            if let Some(v) = rounded(if neg { b.neg() } else { b }, p, mode) {
                let v = v.checked_ldexp(scale)?;
                let c = (op == Pair).then(|| v.clone());
                return Ok((v, c));
            }
            continue;
        }

        let series = Ascending::new(&a)?;
        // Positive sums grow along with their errors. For E₁ the
        // difference Shi−Chi loses about 2 log₂(exp(x)) bits.
        let bits = w + if decaying {
            2 * series.loss
        } else {
            series.loss.div_ceil(24)
        };
        if bits > MAX_WORK {
            break;
        }
        let odd = if op == Chi {
            None
        } else {
            Some(series.sum(true, false, bits)?)
        };
        if op == Shi {
            if let Some(y) = odd.unwrap().round(neg, p, mode) {
                return Ok((y, None));
            }
            continue;
        }
        // Gamma and logarithm need only the cancellation against
        // E₁ itself, about log₂(exp(x)) bits. Group nearby arguments
        // at the same precision to reuse the cached gamma enclosure.
        let log_bits = if decaying {
            (w + series.loss.next_multiple_of(64)).min(MAX_WORK)
        } else {
            w
        };
        // Retain the full precision of both exponential-size sums
        // until after they cancel. Bounds::add uses the left precision.
        let local = if decaying { bits } else { w };
        let chi = series
            .sum(false, false, bits)?
            .bounds(local)
            .add(&gamma_log(&a, log_bits)?);
        if matches!(op, Chi | Pair) {
            if let Some(c) = rounded(chi, p, mode) {
                if op == Chi {
                    return Ok((c, None));
                }
                if let Some(s) = odd.unwrap().round(false, p, mode) {
                    return Ok((s, Some(c)));
                }
            }
            continue;
        }
        let shi = odd.unwrap().bounds(local);
        let v = if op == E1 {
            shi.sub(&chi)
        } else if neg {
            chi.sub(&shi)
        } else {
            chi.add(&shi)
        };
        if let Some(v) = rounded(v, p, mode) {
            return Ok((v, None));
        }
    }
    Err(Error::ResourceLimit)
}
