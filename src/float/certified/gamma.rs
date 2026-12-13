//! Real gamma by recurrence, an enveloping Stirling expansion and
//! reflection in the logarithm. Carry the sign separately.
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, is_integral, is_nonpos_int};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

macro_rules! gamma_function {
    ($checked:ident, $limited:ident, $log:literal, $doc:literal) => {
        #[doc=$doc]
        ///
        /// Returns [`Error::Domain`] outside this domain,
        /// [`Error::Overflow`] for an unrepresentable result exponent
        /// and [`Error::ResourceLimit`] on exhaustion of the default
        /// 4096 extra working bits.
        pub fn $checked(&self, p: u64, mode: RoundingMode) -> Result<Float> {
            self.$limited(p, mode, p.max(1).saturating_add(EXTRA_BITS))
        }

        #[doc=$doc]
        ///
        /// As for the default checked method, with `max_work_bits`
        /// fractional bits (at most 2³⁰ − 1). Exact integer products
        /// can be wider. Failure to certify the requested rounding
        /// within this budget returns [`Error::ResourceLimit`].
        pub fn $limited(&self, p: u64, mode: RoundingMode, max_work_bits: u64) -> Result<Float> {
            evaluate_gamma(self, $log, p.max(1), mode, max_work_bits.min(MAX_BITS))
        }
    };
}

impl Float {
    gamma_function!(
        checked_gamma,
        checked_gamma_with_limit,
        false,
        "Correctly rounded Γ(x) for finite x except nonpositive integers."
    );
    gamma_function!(
        checked_ln_gamma,
        checked_ln_gamma_with_limit,
        true,
        "Correctly rounded ln Γ(x) for strictly positive finite x."
    );

    /// Returns Γ(x), correctly rounded for finite arguments away from
    /// poles. Nonpositive integers and −∞ give NaN. Positive inputs
    /// of at least 2⁶³ give +∞ for compatibility. Use
    /// [`Float::checked_gamma_with_limit`] to handle exponent overflow
    /// or a failed rounding decision without panicking.
    pub fn gamma(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || is_nonpos_int(self) || (self.is_infinite() && self.is_sign_negative()) {
            return Self::nan(p);
        }
        if self.is_infinite() || (!self.is_sign_negative() && top(self) >= 63) {
            return Self::infinity(p);
        }
        self.checked_gamma_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("gamma evaluation failed")
    }

    /// Correctly rounded natural logarithm of Γ(x) on the positive
    /// real axis. Returns +∞ at zero and +∞, and NaN for negative
    /// arguments. Use [`Float::checked_ln_gamma_with_limit`] to handle
    /// overflow or a failed rounding decision without panicking.
    pub fn ln_gamma(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_zero() {
            return Self::infinity(p);
        }
        if self.is_nan() || self.is_sign_negative() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::infinity(p);
        }
        self.checked_ln_gamma_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("ln_gamma evaluation failed")
    }
}

fn evaluate_gamma(x: &Float, log: bool, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if !x.is_finite() || is_nonpos_int(x) || (log && x.is_sign_negative()) {
        return Err(Error::Domain);
    }
    if p > limit {
        return Err(Error::ResourceLimit);
    }
    let t = top(x);
    if !log && t >= 63 {
        // ln Γ(a) > a(ln a−2) > 2^68. Even for negative x,
        // |sin πx| ≥ 2 dist(x,Z) ≥ 2^(1−2^63) cannot compensate.
        return Err(Error::Overflow);
    }
    if is_integral(x) {
        if x == &iflt(1, 1) || x == &iflt(2, 1) {
            return Ok(if log { Float::zero(p) } else { iflt(1, p) });
        }
        if !log && t < 32 {
            // Preserve exact results and ties. For n≥32 the odd part
            // of (n−1)! has > n bits by the factorial lower bound.
            let n = x.trunc().unwrap().to_u64().unwrap();
            if n <= p.max(4096) + 1 {
                return Ok(Float::from_int(&Int::factorial(n - 1), p, mode));
            }
        }
    }
    if !log && let Some(y) = pole(x, p, mode)? {
        return Ok(y);
    }
    refine(p, limit, |w| {
        if w < 20 {
            return Ok(None);
        }
        if log && t >= i128::from(w) {
            // ln Γ(x) = x(ln x−1)+R, |R| < ln x for x≥2^20.
            // Normalize by 2^t first so no shift depends on t.
            let a = shifted_magnitude(
                x.significand().unwrap(),
                i128::from(w + 1) - i128::from(x.precision()),
            )?;
            let (m, r) = logarithm(x, w)?;
            let mid = m
                .sub(&Int::ONE.mul_2k(w))
                .mul(&Int::from(a))
                .div_2k_trunc(w);
            let radius = r.mul_u64(2).add(&Int::from_i128(2 * t + 4));
            return agree(mid, radius, t - i128::from(w), p, mode);
        }
        if !x.is_sign_negative() && (-1..=1).contains(&t) {
            for k in [1, 2] {
                let d = x.sub(&iflt(k, 1), w, Nearest);
                let e = top(&d);
                if log && e < -i128::from(w) {
                    return log_at_root(&d, k, w, p, mode);
                }
                if !log && e < -i128::from(p) - 5 {
                    // In this neighborhood |Γ(k+d)−1| < 4|d|.
                    let outward = (k == 1) == d.is_sign_negative();
                    return perturb(&iflt(1, 1), outward, p, mode).map(Some);
                }
            }
        }
        let (mid, radius, neg) = log_abs(x, w, limit)?;
        if log {
            return agree(mid, radius, -i128::from(w), p, mode);
        }
        let Some((a, b, e)) = power::exp_interval(&mid, &radius, w)? else {
            return Ok(None);
        };
        if neg {
            agree_bounds(b.neg(), a.neg(), e, p, mode)
        } else {
            agree_bounds(a, b, e, p, mode)
        }
    })
}

// At poles x=−n+d, Γ(x)=(-1)^n/(n!d) · Γ(1+d)/∏(1−d/j).
// For n=0,1,2 and |d|≤1/64, the log of the correction is
// (H_n−γ)d + O(d²), with remainder bounded by 6d² by the log
// series. Its sign is fixed, and the correction differs from 1 by
// less than 4|d|. This handles all dyadic leading terms (n! a power
// of two and d a signed power of two) even at the exponent boundary.
fn pole(x: &Float, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    for n in 0..=2 {
        let delta;
        let d = if n == 0 {
            x
        } else {
            if !x.is_sign_negative() || !(-1..=1).contains(&top(x)) {
                continue;
            }
            let (diff, exact) = x.add_ternary(&iflt(n, 1), 1, Nearest);
            if exact != core::cmp::Ordering::Equal {
                continue;
            }
            delta = diff;
            &delta
        };
        let t = top(d);
        if t >= -i128::from(p) - 5 || d.significand().unwrap().trailing_zeros() != d.precision() - 1
        {
            continue;
        }
        let neg = d.is_sign_negative() != (n == 1);
        let outward = d.is_sign_negative() == (n == 0);
        let mut m = Nat::one().shl(p + 3);
        if outward {
            m.add_assign_u64(1);
        } else {
            m.sub_assign_u64_unchecked(1);
        }
        let e = -t - i128::from(n == 2) - i128::from(p + 3);
        return Float::round_sig(neg, Cow::Owned(m), e, p, mode).map(|r| Some(r.0));
    }
    Ok(None)
}

// ln Γ(k+d)=(k−1−γ)d+O(d²) for k=1,2. The Taylor coefficients
// beyond the linear term have magnitude ≤ ζ(j)/j ≤ 1, so for
// |d|≤1/2 the remainder is bounded by 2d². The rounded difference
// differs from the exact d by ≤ 1 normalized unit.
fn log_at_root(d: &Float, k: i64, w: u64, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
    let e = top(d);
    let (g, r) = constants::euler_bounds::<false>(w)?;
    let c = Int::from_i64(k - 1).mul_2k(w).sub(&g);
    let m = Int::from_sign_magnitude(
        sign_of(d.is_sign_negative()),
        d.significand().unwrap().shl(1),
    );
    let mid = c.mul(&m).div_2k_trunc(w);
    agree(mid, r.mul_u64(2).add_u64(12), e - i128::from(w), p, mode)
}

// Returns (ln|Γ(x)|, absolute error, sign) at fixed scale 2^-w.
fn log_abs(x: &Float, w: u64, limit: u64) -> Result<(Int, Int, bool)> {
    let a = x.abs();
    if top(x) < -i128::from(w) {
        // ln Γ(1+x) is bounded by 2|x| from its Taylor series.
        let (m, r) = logarithm(&a, w)?;
        return Ok((m.neg(), r.add_u64(2), x.is_sign_negative()));
    }
    let (m, r) = positive(&a, w)?;
    if !x.is_sign_negative() {
        return Ok((m, r, false));
    }
    // Γ(x) Γ(−x) = π / (−x sin πx). Reduce x modulo a half
    // turn before any rounding, preserving tiny distances from poles.
    let sine = x.checked_sinpi_with_limit(w - 12, Nearest, limit)?;
    let (ls, rs) = logarithm(&sine.abs(), w)?;
    let (la, ra) = logarithm(&a, w)?;
    let (lp, rp) = log_pi(w)?;
    let mid = lp.sub(&ls).sub(&la).sub(&m);
    // Rounding sinπx to w−12 bits costs ≤2^(12−w) relative.
    let radius = rp.add(&rs).add(&ra).add(&r).add_u64(8192);
    Ok((mid, radius, sine.is_sign_negative()))
}

fn log_pi(w: u64) -> Result<(Int, Int)> {
    let (pi, r) = constants::pi_bounds::<false>(w)?;
    let p = Float::from_int_exp(&pi, -(w as i64), u64::from(pi.bit_len()), Nearest);
    let (m, s) = logarithm(&p, w)?;
    Ok((m, s.add(&r)))
}

// Shift x to z≥n and apply Stirling's formula, then subtract
// ln ∏(x+j). All logarithm radii refer to scale S=2^w.
fn positive(x: &Float, w: u64) -> Result<(Int, Int)> {
    let n = w.div_ceil(5) + 1;
    let shift = if x < &iflt(n as i64, 32) { n } else { 0 };
    let a = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(x.exponent().unwrap()) + i128::from(w),
    )?;
    let z = Int::from(a).add(&Int::from_u64(shift).mul_2k(w));
    let f = Float::from_int_exp(&z, -(w as i64), u64::from(z.bit_len()), Nearest);
    let (l, r) = logarithm(&f, w)?;
    let (lp, rp) = log_pi(w)?;
    let factor = z.sub(&Int::ONE.mul_2k(w - 1));
    let mut mid = factor
        .mul(&l)
        .div_2k_trunc(w)
        .sub(&z)
        .add(&lp.add(&constant(false, w)).div_2k_trunc(1));
    // Dropping <1/S from z changes ln Γ(z) by ≤ln(z+1)/S,
    // by log convexity and Γ(z+1)=zΓ(z). Include both truncations.
    let mut radius = factor
        .mul(&r)
        .div_2k_trunc(w)
        .add(&rp)
        .add_u64(top(&f) as u64 + 8);
    let (tail, error) = stirling(&f, n, w)?;
    mid = mid.add(&tail);
    radius = radius.add(&error);
    if shift > 0 {
        let mut product = x.round(w, Down);
        for j in 1..shift {
            let step = x.add(&iflt(j as i64, 32), w, Down);
            product = product.mul(&step, w, Down);
        }
        let (m, r) = logarithm(&product, w)?;
        mid = mid.sub(&m);
        // <2m downward roundings each contribute ≤4/S to ln P.
        radius = radius.add(&r).add_u64(8 * shift);
    }
    Ok((mid, radius))
}

// Tangent numbers T_k are the derivatives of tan at 0 of order
// 2k−1. Form the exact integers by differentiating the polynomial
// recurrence (1+t²)d/dt with t=tan(x). They give
// |B_{2k}|/(2k(2k−1))=T_k/((2k−1)·4^k·(4^k−1)).
pub(super) fn tangent_numbers(n: u64) -> alloc::vec::Vec<Nat> {
    let mut t = alloc::vec::Vec::with_capacity(n as usize);
    t.push(Nat::one());
    for k in 1..n {
        t.push(t[k as usize - 1].mul_u64(k));
    }
    for i in 1..n as usize {
        for j in i..n as usize {
            let k = (j - i) as u64;
            t[j] = t[j - 1].mul_u64(k).add(&t[j].mul_u64(k + 2));
        }
    }
    t
}

// For positive z the error in Stirling's log-gamma series is
// bounded by the first omitted term. Indeed in Binet's integral
// expand atan(t/z) and integrate its alternating remainder bound
// (valid also for t/z > 1) against the positive weight.
// At k=n and z≥n the bound is below 2^-w, since
// |term_n| = 2 ζ(2n)(2n−2)! / ((2π)^(2n) z^(2n−1))
//           ≤ 4 / (6^(2n) n) by AM-GM, and 6² > 2^5.
fn stirling(z: &Float, n: u64, w: u64) -> Result<(Int, Int)> {
    let one = iflt(1, 1);
    let mut low = one.div(z, w, Down);
    let mut high = one.div(z, w, Up);
    let l2 = low.mul(&low, w, Down);
    let h2 = high.mul(&high, w, Up);
    let mut sum = Int::ZERO;
    let mut radius = Int::ONE;
    let scaled = |x: &Float| {
        shifted_magnitude(
            x.significand().unwrap(),
            i128::from(x.exponent().unwrap()) + i128::from(w),
        )
    };
    for (i, t) in tangent_numbers(n - 1).into_iter().enumerate() {
        let k = i as u64 + 1;
        let d = Int::ONE
            .mul_2k(2 * k)
            .sub_u64(1)
            .mul_u64(2 * k - 1)
            .mul_2k(2 * k);
        let d = Float::from_int(&d, u64::from(d.bit_len()), Nearest);
        let num = Float::from_int(&Int::from(t.clone()), t.bit_len(), Nearest);
        let upper = num.mul(&high, w, Up).div(&d, w, Up);
        if top(&upper) < -i128::from(w) {
            break;
        }
        let lower = num.mul(&low, w, Down).div(&d, w, Down);
        let (l, h) = (Int::from(scaled(&lower)?), Int::from(scaled(&upper)?));
        radius = radius.add(&h.sub(&l)).add_u64(1);
        sum = if k % 2 == 1 { sum.add(&l) } else { sum.sub(&l) };
        low = low.mul(&l2, w, Down);
        high = high.mul(&h2, w, Up);
    }
    Ok((sum, radius))
}
