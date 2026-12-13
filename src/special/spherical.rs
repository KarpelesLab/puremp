//! Real spherical Bessel functions and integer-order Struve functions.
//! Spherical functions use exact trigonometric or exponential seeds
//! followed by three-term recurrence outside the small argument region.
use super::{
    bounds::{Bounds as B, certify},
    *,
};

#[derive(Clone, Copy)]
enum Kind {
    J,
    Y,
    I,
    K,
    H,
    L,
}
use Kind::*;

fn signed(x: B, negative: bool) -> B {
    if negative { x.neg() } else { x }
}

// Ascending series. For Y compute -y_n, with positive leading coefficient.
// Factor out the leading term and enclose the remaining sum near one.
fn ascending(x: &B, n: i64, w: u64, kind: Kind) -> Result<B> {
    let one = B::integer(1, w);
    let odd_product = |mut v: B, n: i64| -> Result<B> {
        if n >= 0 {
            for k in 1..=n {
                v = v.mul(x)?.div(&B::integer(2 * k as u64 + 1, w))?;
            }
        } else {
            for k in 1..-n {
                v = v.mul(&B::integer(2 * k as u64 - 1, w))?.div(x)?;
            }
        }
        Ok(v)
    };
    let struve = matches!(kind, H | L);
    let lead = match kind {
        J | I => odd_product(one.clone(), n)?,
        Y => odd_product(one.div(x)?, -n - 1)?,
        H | L => {
            // 2 x^(n+1) / [π (2n+1)!!], with the signed continuation
            // of the odd double factorial for negative integer orders.
            let coefficient = B::integer(2, w).div(&B::at(|r| Float::checked_pi(w, r))?)?;
            if n >= 0 {
                odd_product(coefficient.mul(x)?, n)?
            } else {
                signed(odd_product(coefficient, n)?, n % 2 == 0)
            }
        }
        K => unreachable!(),
    };
    let square = x.mul(x)?;
    if lead.lo == lead.hi && square.hi < Float::from_int_exp(&Int::ONE, -(w as i64) - 4, w, Nearest)
    {
        // Every successive term has magnitude ratio at most x².
        // The correction is nonzero, smaller than the next w-bit grid
        // gap, and has the sign of the second term.
        let exact = lead.lo.round(w + 1, Nearest);
        let grows = matches!(kind, I) || matches!(kind, Y) && n > 0;
        return Ok(B::point(&if grows {
            exact.next_up()
        } else {
            exact.next_down()
        }));
    }
    let index = if matches!(kind, Y) { -n - 1 } else { n };
    let alternating = matches!(kind, J | Y | H);
    let mut sum = one.clone();
    let mut term = one;
    let half = Float::from_f64(0.5, w, Nearest);
    for j in 1..=(1 << 20) {
        let den = (2 * j + i64::from(struve)) * (2 * (j + index) + 1);
        let r = square.div(&B::integer(den.unsigned_abs(), w))?;
        term = signed(term.mul(&r)?, alternating ^ (den < 0));
        if den > 0 && r.hi <= half && term.magnitude() <= sum.magnitude().ulp() {
            // Both denominator factors now increase forever. The
            // remaining tail is at most twice this first omitted term.
            return lead.mul(&sum.widen(&term.magnitude().checked_ldexp(1)?));
        }
        sum = sum.add(&term);
    }
    Err(Error::NoConvergence)
}

fn recur(x: &B, n: u64, w: u64, kind: Kind) -> Result<B> {
    let one = B::integer(1, w);
    let (mut u, mut v) = match kind {
        J | Y => {
            let (s, c) = super::asymptotic::sin_cos(x)?;
            let (first, other) = if matches!(kind, J) {
                (s, c)
            } else {
                (c.neg(), s)
            };
            let u = first.div(x)?;
            let v = u.sub(&other).div(x)?;
            (u, v)
        }
        I => {
            let u = B::at(|r| x.lo.checked_sinh(w, r))?.div(x)?;
            let v = B::at(|r| x.lo.checked_cosh(w, r))?.sub(&u).div(x)?;
            (u, v)
        }
        K => {
            let u = B::at(|r| Float::checked_pi(w, r))?
                .mul(&x.neg().exp()?)?
                .div(&x.add(x))?;
            let v = u.mul(&one.add(&one.div(x)?))?;
            (u, v)
        }
        H | L => unreachable!(),
    };
    if n == 0 {
        return Ok(u);
    }
    for j in 1..n {
        let r = v.mul(&B::integer(2 * j + 1, w))?.div(x)?;
        let next = match kind {
            J | Y => r.sub(&u),
            I => u.sub(&r),
            K => u.add(&r),
            _ => unreachable!(),
        };
        (u, v) = (v, next);
    }
    Ok(v)
}

fn evaluate(x: &Float, n: i64, p: u64, m: RoundingMode, kind: Kind) -> Result<Float> {
    let base = work(p, &[], x)?;
    let order = n.unsigned_abs();
    let struve = matches!(kind, H | L);
    if (matches!(kind, K) && (x.is_zero() || x.is_sign_negative()))
        || (x.is_zero() && (matches!(kind, Y) || n < -1))
    {
        return Err(Error::Domain);
    }
    if order > 65536 || x.abs() > num(if struve { 16384 } else { 1 << 40 }, 64) {
        return Err(Error::ResourceLimit);
    }
    let negate = x.is_sign_negative() && ((order % 2 == 1) ^ matches!(kind, Y | H | L));
    if x.is_zero() && n != -1 {
        return Ok(if n == 0 && !struve {
            num(1, p)
        } else if negate {
            Float::neg_zero(p)
        } else {
            Float::zero(p)
        });
    }
    let x = x.abs();
    let size = x.trunc().unwrap().to_u64().unwrap();
    let series = match kind {
        J | I => size <= order,
        Y => size == 0,
        K => false,
        H | L => true,
    };
    // Reserve precision in proportion to the likely cancellation.
    // The enclosure test, independent of this estimate, decides rounding.
    let guard = match kind {
        H => 2 * size,
        L | K => 0,
        I if series => 0,
        J if series => 2 * size,
        _ => 2 * size.min((order + 1).pow(2) / size.max(1)),
    };
    certify(base + guard, p, m, |w| {
        let x = B::point(&x.round(w, Nearest));
        let y = if series {
            signed(ascending(&x, n, w, kind)?, matches!(kind, Y))
        } else {
            recur(&x, order, w, kind)?
        };
        Ok(Some(signed(y, negate)))
    })
}

impl Float {
    /// Correctly rounded spherical Bessel function jₙ(x) of the first
    /// kind. The order may be at most 65536 and |x| at most 2⁴⁰.
    /// At zero j₀ is one and higher orders vanish.
    pub fn checked_spherical_bessel_j(&self, n: u32, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n.into(), p, m, J)
    }
    /// Correctly rounded spherical Bessel function yₙ(x) of the second
    /// kind, with y₀(x) = −cos(x)/x. Requires x ≠ 0. See
    /// [`Self::checked_spherical_bessel_j`] for the input limits.
    pub fn checked_spherical_bessel_y(&self, n: u32, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n.into(), p, m, Y)
    }
    /// Correctly rounded modified spherical Bessel function iₙ(x) of
    /// the first kind, with i₀(x) = sinh(x)/x and i₀(0) = 1.
    /// See [`Self::checked_spherical_bessel_j`] for the input limits.
    pub fn checked_spherical_bessel_i(&self, n: u32, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n.into(), p, m, I)
    }
    /// Correctly rounded modified spherical Bessel function kₙ(x) of
    /// the second kind. Uses k₀(x) = π exp(−x)/(2x) for x > 0.
    /// See [`Self::checked_spherical_bessel_j`] for the input limits.
    pub fn checked_spherical_bessel_k(&self, n: u32, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n.into(), p, m, K)
    }
    /// Correctly rounded Struve function Hₙ(x), for |n| ≤ 65536 and
    /// |x| ≤ 16384. Zero is a pole for n < −1.
    pub fn checked_struve_h(&self, n: i64, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n, p, m, H)
    }
    /// Correctly rounded modified Struve function Lₙ(x). See
    /// [`Self::checked_struve_h`] for the input limits.
    pub fn checked_struve_l(&self, n: i64, p: u64, m: RoundingMode) -> Result<Self> {
        evaluate(self, n, p, m, L)
    }
}
