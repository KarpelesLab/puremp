//! Real zeta. Negative arguments use reflection. For positive s, evaluate a Chebyshev approximation to 1/(1+t)
//! against a positive measure with known moments. Its uniform error
//! immediately bounds the truncation error of the accelerated eta sum.
mod hurwitz;
mod polylog;
mod stieltjes;

use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, is_integral};
use RoundingMode::Nearest;

impl Float {
    /// Correctly rounded Riemann zeta for any finite real argument except 1.
    ///
    /// This extends [`Float::checked_zeta`] to the negative real axis by
    /// reflection. Negative even integers give exact zero. Returns
    /// [`Error::Domain`] at the pole or for nonfinite inputs, [`Error::Overflow`]
    /// if a factor exceeds the exponent range, and [`Error::ResourceLimit`]
    /// if 4096 extra bits cannot resolve the reflected argument or rounding.
    pub fn checked_riemann_zeta(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        use RoundingMode::{
            AwayFromZero, TowardNegative as Down, TowardPositive as Up, TowardZero,
        };
        if !self.is_finite() || self.is_zero() || !self.is_sign_negative() {
            return self.checked_zeta(p, mode);
        }
        let p = p.max(1);
        if p > MAX_BITS {
            return Err(Error::ResourceLimit);
        }
        // For −1 < s < 0, Euler–Maclaurin gives
        // ζ(s) + 1/2 = s/(s−1) + s/12 + R, |R| ≤ |s|/12
        // by |B₂({x})| ≤ 1/6 in the remainder integral from 1.
        // Thus 0 < ζ(s) + 1/2 < |s|. Below half the distance
        // to the next float, this settles every directed mode too.
        if top(self) < -i128::from(p) - 2 {
            return perturb(&iflt(-1, 1).scale_pow2(-1), false, p, mode);
        }
        let exp = self.exponent().unwrap();
        if i128::from(exp) + i128::from(self.significand().unwrap().trailing_zeros()) > 0 {
            return Ok(Float::zero(p));
        }
        if exp == i64::MIN {
            return Err(Error::ResourceLimit);
        }
        let half = self.scale_pow2(-1);
        // ζ(s) = sin(πs/2) Γ(1−s) ζ(1−s) / (π (2π)^(-s)).
        // Keep 1−s exact. Then every positive magnitude factor is
        // monotone in its own bound, even arbitrarily close to a zero.
        refine(p, (p + EXTRA_BITS).min(MAX_BITS), |w| {
            let (t, direction) = iflt(1, 1).sub_ternary(self, w, Nearest);
            if !direction.is_eq() {
                return Ok(None);
            }
            let bound = |dir, opposite, radial| -> Result<_> {
                let sine = half.checked_sinpi(w, radial)?;
                let pi = Float::checked_pi(w, opposite)?;
                let scale = pi.scale_pow2(1).checked_pow(&self.neg(), w, opposite)?;
                let mag = sine
                    .abs()
                    .checked_mul(&t.checked_gamma(w, dir)?, w, dir)?
                    .checked_mul(&t.checked_zeta(w, dir)?, w, dir)?
                    .checked_div(&pi, w, dir)?
                    .checked_div(&scale, w, dir)?;
                Ok(if sine.is_sign_negative() {
                    mag.neg()
                } else {
                    mag
                }
                .round(p, mode))
            };
            let a = bound(Down, Up, TowardZero)?;
            let b = bound(Up, Down, AwayFromZero)?;
            Ok((a == b).then_some(a))
        })
    }

    /// Correctly rounded Riemann zeta ζ(s) for s≥0, excluding the pole
    /// at one. Returns −½ at zero, +∞ at one, one at +∞ and NaN for
    /// negative inputs. For negative arguments use [`Float::checked_riemann_zeta`].
    /// See [`Float::checked_zeta_with_limit`] to handle
    /// overflow or a failed rounding decision without panicking.
    pub fn zeta(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || (self.is_sign_negative() && !self.is_zero()) {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return iflt(1, p);
        }
        if self == &iflt(1, 1) {
            return Self::infinity(p);
        }
        self.checked_zeta_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("zeta evaluation failed")
    }

    /// Correctly rounded Riemann zeta on finite s≥0, s≠1.
    /// Returns [`Error::Domain`] outside this domain,
    /// [`Error::Overflow`] for an unrepresentable exponent and
    /// [`Error::ResourceLimit`] if 4096 extra bits do not suffice.
    pub fn checked_zeta(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        self.checked_zeta_with_limit(p, mode, p.max(1).saturating_add(EXTRA_BITS))
    }

    /// Like [`Float::checked_zeta`] with an explicit working precision
    /// in bits (at most 2³⁰ − 1). Exact products can be wider.
    pub fn checked_zeta_with_limit(
        &self,
        p: u64,
        mode: RoundingMode,
        max_work_bits: u64,
    ) -> Result<Float> {
        let p = p.max(1);
        let limit = max_work_bits.min(MAX_BITS);
        let one = iflt(1, 1);
        if !self.is_finite() || (self.is_sign_negative() && !self.is_zero()) || self == &one {
            return Err(Error::Domain);
        }
        if p > limit {
            return Err(Error::ResourceLimit);
        }
        let half = iflt(-1, 1).scale_pow2(-1);
        if self.is_zero() {
            return Ok(half.round(p, mode));
        }
        // For 0<s≤1/4, η(s)−1/2 lies between zero and
        // E[(1−t)/2]=(1−2^-s)/2 ≤ s/2 in the measure below.
        // Hence 0 < −ζ(s)−1/2 ≤ 3s.
        if top(self) < -i128::from(p) - 5 {
            return perturb(&half, true, p, mode);
        }
        // Integral test: 0<ζ(s)−1≤2^-s (1+2/(s−1)).
        if self >= &iflt((p + 5) as i64, 32) {
            return perturb(&one, true, p, mode);
        }
        // ζ(s)−1/(s−1) = Σ_{k≥1} (k^-s−∫_k^{k+1} t^-s dt)
        // lies strictly between 0 and 1 for all s>0 by telescoping.
        // For s<1 the identity follows by subtracting the partial
        // sums at 2n and n to recover the alternating eta series.
        let (d, exact) = self.sub_ternary(&one, 1, Nearest);
        if exact == core::cmp::Ordering::Equal && top(&d) < -i128::from(p) - 3 {
            let lead = iflt(d.signum_i(), 1).scale_pow2((-top(&d)) as i64);
            return perturb(&lead, !d.is_sign_negative(), p, mode);
        }
        refine(p, limit, |w| {
            if w < 12 {
                return Ok(None);
            }
            let d = self.sub(&one, w, Nearest);
            let Some((a, b, e)) = factor(&d, w)? else {
                return Ok(None);
            };
            let neg = d.is_sign_negative();
            let (a, b) = if neg { (b.neg(), a.neg()) } else { (a, b) };
            if !a.is_positive() {
                return Ok(None);
            }
            let Some((l, h)) = eta(self, w)? else {
                return Ok(None);
            };
            if !l.is_positive() {
                return Ok(None);
            }
            let l = l.mul_2k(w).div_floor(&b);
            let h = h.mul_2k(w).div_floor(&a).add_u64(1);
            let (l, h) = if neg { (h.neg(), l.neg()) } else { (l, h) };
            agree_bounds(l, h, -e - i128::from(w), p, mode)
        })
    }
}

// Enclose (1−2^(-d)) as [a,b]·2^(e−w), where d=s−1 was rounded
// to w bits. Near the pole retain the scale e separately.
fn factor(d: &Float, w: u64) -> Result<Option<(Int, Int, i128)>> {
    let e = top(d);
    let m = Int::from_sign_magnitude(
        sign_of(d.is_sign_negative()),
        d.significand().unwrap().shl(1),
    );
    let v = m.mul(&constant(false, w)).div_2k_trunc(w);
    // v approximates 2^(-e)d ln 2 to 7 units (1 from d, 4 from
    // ln 2, one from truncation, plus the cross term).
    if e < -1 {
        // Sum (1−exp(−v·2^e))/2^e. The derivative in v is bounded
        // by 2 and the ratios are ≤1/2. Thus the initial error costs
        // 14 units, recurrence errors <2 each, tail <4 at first zero.
        let mut term = v.clone();
        let mut sum = v.clone();
        for k in 2u64.. {
            term = term
                .mul(&v)
                .neg()
                .div_2k_trunc(w + (-e) as u64)
                .div_trunc(&Int::from_u64(k));
            if term.is_zero() {
                let r = Int::from_u64(2 * k + 18);
                return Ok(Some((sum.sub(&r), sum.add(&r), e)));
            }
            sum = sum.add(&term);
        }
        unreachable!()
    }
    let arg = if e < 0 {
        v.div_2k_trunc(1)
    } else {
        v.mul_2k(e as u64)
    };
    let radius = Int::from(8).mul_2k(e.max(0) as u64);
    let Some((l, h)) = exp_fixed(&arg.neg(), &radius, w)? else {
        return Ok(None);
    };
    let unit = Int::ONE.mul_2k(w);
    Ok(Some((unit.sub(&h), unit.sub(&l), 0)))
}

fn exp_fixed(mid: &Int, r: &Int, w: u64) -> Result<Option<(Int, Int)>> {
    let Some((l, h, e)) = power::exp_interval(mid, r, w)? else {
        return Ok(None);
    };
    if !l.is_positive() {
        return Ok(None);
    }
    let shift = e + i128::from(w);
    let l = Int::from(shifted_magnitude(&l.magnitude_ref(), shift)?);
    let h = Int::from(shifted_magnitude(&h.magnitude_ref(), shift)?).add_u64(1);
    Ok(Some((l, h)))
}

// Under the probability measure (−ln t)^(s−1) dt / Γ(s) on [0,1],
// the kth moment is (k+1)^(-s) and E[1/(1+t)]=η(s). Put
// D=T_n(3) and P(t)=(D−T_n(1−2t))/(1+t), where T_n denotes
// the nth Chebyshev polynomial. This is a polynomial because the
// numerator vanishes at −1, and it approximates 1/(1+t) with
// error ≤1/D on [0,1]. Since D ≥ (3+√8)^n/2 > 2^(5n/2−1),
// the omitted error is below one unit. Coefficients are generated
// exactly by the Cohen–Rodriguez Villegas–Zagier recurrence.
fn eta(s: &Float, w: u64) -> Result<Option<(Int, Int)>> {
    let n = (2 * w + 2).div_ceil(5);
    let (mut prev, mut d) = (Int::ONE, Int::from(3));
    for _ in 2..=n {
        (prev, d) = (d.clone(), d.mul_u64(6).sub(&prev));
    }
    let (mut b, mut c) = (Int::MINUS_ONE, d.neg());
    let (mut lo, mut hi) = (Int::ZERO, Int::ZERO);
    let integer = is_integral(s).then(|| s.trunc().unwrap().to_u64().unwrap());
    let a = Int::from(shifted_magnitude(
        s.significand().unwrap(),
        i128::from(s.exponent().unwrap()) + i128::from(w),
    )?);
    let unit = Int::ONE.mul_2k(w);
    // Reuse previously enclosed moments for composite indices.
    // Bound the cache independently of the precision for large calls.
    let cache_size = n.min((1 << 25) / w);
    let mut moments = alloc::vec::Vec::<(Int, Int)>::new();
    let mut primes = alloc::vec::Vec::<u64>::new();
    for k in 0..n {
        c = b.sub(&c);
        let j = k + 1;
        let pair = if j == 1 {
            (unit.clone(), unit.clone())
        } else if let Some(power) = integer {
            if power * u64::from(j.ilog2()) > w {
                (Int::ZERO, Int::ONE)
            } else {
                let l = unit.div_trunc(&Int::from_u64(j).pow(power));
                (l.clone(), l.add_u64(1))
            }
        } else if let Some(&q) = primes
            .iter()
            .take_while(|&&q| q * q <= j)
            .find(|&&q| j.is_multiple_of(q) && j / q <= cache_size)
        {
            let (a, b) = &moments[(q - 1) as usize];
            let (c, d) = &moments[(j / q - 1) as usize];
            (
                a.mul(c).div_2k_trunc(w),
                b.mul(d).div_2k_trunc(w).add_u64(1),
            )
        } else {
            if j <= cache_size {
                primes.push(j);
            }
            let (m, r) = logarithm(&iflt(j as i64, 32), w)?;
            let mid = a.mul(&m).neg().div_2k_trunc(w);
            let radius = a
                .add_u64(1)
                .mul(&r)
                .add(&m.abs())
                .div_2k_trunc(w)
                .add_u64(2);
            let Some(pair) = exp_fixed(&mid, &radius, w)? else {
                return Ok(None);
            };
            pair
        };
        if integer.is_none() && j <= cache_size {
            moments.push(pair.clone());
        }
        let (l, h) = if c.is_negative() {
            (pair.1, pair.0)
        } else {
            pair
        };
        lo.addmul(&c, &l);
        hi.addmul(&c, &h);
        b = b
            .mul_u64(2 * (n - k) * (n + k))
            .neg()
            .div_trunc(&Int::from_u64((2 * k + 1) * (k + 1)));
    }
    Ok(Some((
        lo.div_floor(&d).sub_u64(1),
        hi.div_floor(&d).add_u64(2),
    )))
}
