//! Kummer's series and alternating continued-fraction bounds for erf.
//! Wide exponents are carried separately all the way to final rounding.
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt};

macro_rules! error_function {
    ($checked:ident,$limited:ident,$complement:literal,$doc:literal) => {
        #[doc=$doc]
        ///
        /// Finite inputs only. Returns [`Error::Domain`] on nonfinite inputs,
        /// [`Error::Overflow`] on an unrepresentable exponent and
        /// [`Error::ResourceLimit`] if 4096 extra precision bits do not suffice.
        pub fn $checked(&self, p: u64, mode: RoundingMode) -> Result<Float> {
            self.$limited(p, mode, p.max(1).saturating_add(EXTRA_BITS))
        }
        #[doc=$doc]
        ///
        /// As for the checked method with the default budget, except that
        /// `max_work_bits` limits the fractional bits (at most 2³⁰ − 1).
        /// Integer products can be wider. Failure to certify the result
        /// within the budget returns [`Error::ResourceLimit`].
        pub fn $limited(&self, p: u64, mode: RoundingMode, max_work_bits: u64) -> Result<Float> {
            evaluate_error(
                self,
                $complement,
                p.max(1),
                mode,
                max_work_bits.min(MAX_BITS),
            )
        }
    };
}

impl Float {
    error_function!(
        checked_erf,
        checked_erf_with_limit,
        false,
        "Correctly rounded error function."
    );
    error_function!(
        checked_erfc,
        checked_erfc_with_limit,
        true,
        "Correctly rounded complementary error function."
    );

    /// Returns the correctly rounded error function
    /// `erf(x) = (2/√π)∫₀ˣ exp(−t²)dt`. Preserves signed zeros and sends
    /// ±∞ to ±1. See [`Float::checked_erf_with_limit`] to handle overflow
    /// or a failed rounding decision without panicking.
    pub fn erf(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return iflt(if self.is_sign_negative() { -1 } else { 1 }, p);
        }
        self.checked_erf_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("erf evaluation failed")
    }

    /// Returns `1 − erf(x)`, correctly rounded even in the far tail.
    /// Gives 0 at +∞ and 2 at −∞. See [`Float::checked_erfc_with_limit`]
    /// to handle overflow or a failed rounding decision without panicking.
    pub fn erfc(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return iflt(if self.is_sign_negative() { 2 } else { 0 }, p);
        }
        self.checked_erfc_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("erfc evaluation failed")
    }
}

fn evaluate_error(
    x: &Float,
    complement: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if p > limit {
        return Err(Error::ResourceLimit);
    }
    let neg = x.is_sign_negative();
    if x.is_zero() {
        return Ok(if complement {
            iflt(1, p)
        } else {
            Float::zero_signed(neg, p)
        });
    }
    let t = top(x);
    // |erf(x)| < 2|x|. For a=|x| ≥ 1, erfc(a) < exp(−a²).
    if complement && t + 2 < -i128::from(p) {
        return perturb(&iflt(1, 1), neg, p, mode);
    }
    if (!complement || neg) && x.abs() >= iflt((p + 2).isqrt() as i64 + 1, 32) {
        return perturb(
            &iflt(
                if complement {
                    2
                } else if neg {
                    -1
                } else {
                    1
                },
                1,
            ),
            false,
            p,
            mode,
        );
    }
    if t >= 32 {
        return Err(Error::Overflow);
    }
    // Reserve a first estimate of the bits lost in 1−erf(x).
    // A loose first enclosure still triggers the usual refinement.
    let extra = if complement && !neg && (0..16).contains(&t) {
        let a = x
            .mul(x, 32, RoundingMode::TowardPositive)
            .ceil()
            .unwrap()
            .to_u64()
            .unwrap();
        if 4 * a <= p + 24 {
            (a * 3).div_ceil(2) + t as u64 + 2
        } else {
            0
        }
    } else {
        0
    };
    refine((p + extra).min(limit), limit, |w| {
        if w < 4 {
            return Ok(None);
        }
        let m = shifted_magnitude(
            x.significand().unwrap(),
            i128::from(w + 1) - i128::from(x.precision()),
        )?;
        let mut upper_m = m.clone();
        upper_m.add_assign_u64(1);
        // Enclose x². Truncate at zero before computing a shift that
        // could exceed u64::MAX near the minimum exponent.
        let (a, b) = if 2 * (t + 1) <= -i128::from(w) {
            (Nat::zero(), Nat::one())
        } else {
            let shift = 2 * t - i128::from(w);
            let lo = shifted_magnitude(&m.square(), shift)?;
            let mut hi = shifted_magnitude(&upper_m.square(), shift)?;
            hi.add_assign_u64(1);
            (lo, hi)
        };
        let radius = Int::from(b.checked_sub(&a).unwrap());
        let Some((el, eh, e)) = power::exp_interval(&Int::from(a.clone()).neg(), &radius, w)?
        else {
            return Ok(None);
        };
        if !el.is_positive() {
            return Ok(None);
        }
        let (pi, r) = constants::pi_bounds::<false>(w)?;
        let sl = pi.sub(&r).into_magnitude().shl(w).isqrt();
        let mut sh = pi.add(&r).into_magnitude().shl(w).isqrt();
        sh.add_assign_u64(1);
        // S = 2^w, |x| ∈ [m,m+1]·2^t/S, √π ∈ [sl,sh]/S.
        let cf = a >= Nat::from_u64(w.div_ceil(4)).shl(w);
        let (lo, hi, exp) = if cf {
            let (u, v) = fraction(&a, &b, w);
            let l = el
                .into_magnitude()
                .mul(&u)
                .shl(2 * w)
                .div_rem(&upper_m.mul(&sh))
                .unwrap()
                .0;
            let h = eh
                .into_magnitude()
                .mul(&v)
                .shl(2 * w)
                .div_rem(&m.mul(&sl))
                .unwrap()
                .0;
            (l, h, e - t - i128::from(w))
        } else {
            let Some((u, v)) = kummer(&a, &radius, w) else {
                return Ok(None);
            };
            let l = el.into_magnitude().mul(&u).mul(&m).div_rem(&sh).unwrap().0;
            let h = eh
                .into_magnitude()
                .mul(&v)
                .mul(&upper_m)
                .div_rem(&sl)
                .unwrap()
                .0;
            (l, h, e + t + 1 - i128::from(w))
        };
        let (l, h) = (Int::from(lo), Int::from(hi).add_u64(1));
        // When forming a complement explicitly, the previous saturation
        // tests bound the scale gap by O(p+w).
        let (mut l, mut h) = match (cf, complement, neg) {
            (false, false, _) | (true, true, false) => (l, h),
            (false, true, true) => {
                let one = Int::ONE.mul_2k((-exp) as u64);
                (one.add(&l), one.add(&h))
            }
            _ => {
                let offset = Int::ONE.mul_2k((-exp) as u64 + u64::from(complement && neg));
                (offset.sub(&h), offset.sub(&l))
            }
        };
        if neg && !complement {
            (l, h) = (h.neg(), l.neg());
        }
        agree_bounds(l, h, exp, p, mode)
    })
}

// erf(x) = (2x/√π) exp(−x²) Σ (2x²)^k/(2k+1)!!
// At each step rounding down the term loses <1 unit. The sum of
// that loss and its propagated losses in all later terms is bounded
// by one unit times the exact series F(a), because the ratios decrease.
// At the first zero (step k), this accounts for the whole remaining
// tail. Thus the relative shortfall is ≤k/S with S=2^w. Moreover
// F(a)=∫₀¹ exp(a(1−t²))dt, so F(a+δ)/F(a) ≤ exp(δ). For
// r=δS ≤ S/2 and k≤S/2, exp(δ)/(1−k/S) ≤ 1+4(r+k)/S.
fn kummer(a: &Nat, radius: &Int, w: u64) -> Option<(Nat, Nat)> {
    let (sum, k) = if w >= 1024 && a.bit_len() >= w / 2 {
        kummer_blocked(a, w)
    } else {
        let mut term = Nat::one().shl(w);
        let mut sum = term.clone();
        let mut k = 0u64;
        loop {
            k += 1;
            term = term.mul(a).shr(w - 1).divmod_small(2 * k + 1).0;
            if term.is_zero() {
                break;
            }
            sum.add_assign_limbs(term.as_limbs());
        }
        (sum, k)
    };
    if w < 64 && k > 1u64 << (w - 1) {
        return None;
    }
    let mut delta = sum.mul(&radius.add_u64(k).magnitude_ref()).shr(w - 2);
    delta.add_assign_u64(1);
    let hi = sum.add(&delta);
    Some((sum, hi))
}

// Write z=2a, reduced to the grid 1/S. For z≥1 the baby power z^j
// has relative shortfall ≤j/S by induction. Thus forming z^k as a
// product of such powers loses at most k/S relatively. Summing costs
// at most a·F(a)/S since k·t_k ≤ a·t_{k−1}. For z<1 the absolute
// power shortfall is ≤k/S, costing <1/S after division by (2k+1)!!.
//
// As above, every additional truncation of a block leader costs at
// most F(a)/S in the infinite sum. Each block sum loses at most 1/S.
// Since a<ceil(w/4), for k≥2w the bound t_k ≤ (ae/k)^k < 2^-w
// forces the next leader to vanish. Choose c with 8c²≥2w so the
// shared routine cannot reach its iteration cap before that happens.
fn kummer_blocked(a: &Nat, w: u64) -> (Nat, u64) {
    use crate::float::{power_series_rect, scaled_powers};
    let c = w.isqrt() / 2 + 1;
    let powers = scaled_powers(&a.shl(1), w, c as usize);
    let sum = power_series_rect(w, c as usize, &powers, false, false, |_| 1, |k| 2 * k + 1);
    let cost = a.shr(w).to_u64().unwrap() + 1 + 2 * (2 * w).div_ceil(c);
    (sum, cost)
}

// I_n = ∫₀^∞ t^n exp(−t²−2xt) dt, x>0. Integration by parts gives
// 2x I_n+2I_{n+1}=n I_{n−1} (n≥1), 2x I_0+2I_1=1.
// Put u_n = 1/(1+I_n/(x I_{n−1})). Then u_1=2x I_0 and
// u_n=2x²/(2x²+n u_{n+1}). Every tail lies in [0,1].
// Iterate backwards with directed rounding and opposite endpoints.
// erfc(x) = exp(−x²) u_1 / (x√π). The chosen depth affects speed
// only. A loose enclosure forces the outer loop to refine.
fn fraction(a: &Nat, b: &Nat, w: u64) -> (Nat, Nat) {
    let gap = a.bit_len().saturating_sub(w + u64::from(w.ilog2())).max(1);
    let n = w.div_ceil(gap) + 4;
    let mut l = Nat::zero();
    let mut h = Nat::one().shl(w);
    let (a, b) = (a.shl(1), b.shl(1));
    let (na, nb) = (a.shl(w), b.shl(w));
    for j in (1..=n).rev() {
        let k = Nat::from_u64(j);
        let lo = na.div_rem(&a.add(&h.mul(&k))).unwrap().0;
        h = nb.div_rem(&b.add(&l.mul(&k))).unwrap().0;
        h.add_assign_u64(1);
        l = lo;
    }
    (l, h)
}

#[test]
fn blocked_kummer_contains_directed_recurrence() {
    // Independently enclose each sum by rounding every term of the
    // unblocked recurrence both ways. The extra w bits exceed the
    // growth of the sum even for a near the cutoff, since F(a) ≤ e^a.
    for w in [1024u64, 2049] {
        for a in [
            Nat::one().shl(w - 3),
            Nat::one().shl(w - 1),
            Nat::from_u64(37).shl(w - 3),
            Nat::from_u64(w - 1).shl(w - 2),
        ] {
            let (lower, upper) = kummer(&a, &Int::ZERO, w).unwrap();
            let mut tl = Nat::one().shl(2 * w);
            let mut th = tl.clone();
            let (mut lo, mut hi) = (tl.clone(), tl.clone());
            for k in 1u64.. {
                tl = tl.mul(&a).shr(w - 1).divmod_small(2 * k + 1).0;
                th = th.mul(&a).shr(w - 1).divmod_small(2 * k + 1).0;
                th.add_assign_u64(1);
                lo.add_assign_limbs(tl.as_limbs());
                hi.add_assign_limbs(th.as_limbs());
                if tl.is_zero() && a <= Nat::from_u64(2 * k + 3).shl(w - 2) {
                    // All subsequent ratios are ≤1/2.
                    hi.add_assign_limbs(th.as_limbs());
                    break;
                }
            }
            assert!(lower.shl(w) <= lo && hi <= upper.shl(w));
        }
    }
}
