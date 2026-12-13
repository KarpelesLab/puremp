//! Explicit enclosures for the public constants. All five functions
//! use the same endpoint agreement test as the elementary functions.

use super::*;
use crate::float::{CERTIFICATION_GUARD, catalan_scaled, iflt, split_bm};

macro_rules! constant_methods {
    ($ordinary:ident, $checked:ident, $limited:ident, $compute:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Panics if rounding cannot be certified with 65,536 extra bits
        /// or the working precision exceeds the implementation limit.
        pub fn $ordinary(precision: u64, mode: RoundingMode) -> Float {
            Self::$limited(
                precision,
                mode,
                precision.saturating_add(CERTIFICATION_GUARD),
            )
            .expect(concat!(stringify!($ordinary), " evaluation failed"))
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the default budget of
        /// 4096 extra bits does not suffice.
        pub fn $checked(precision: u64, mode: RoundingMode) -> Result<Float> {
            Self::$limited(precision, mode, precision.max(1).saturating_add(EXTRA_BITS))
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::ResourceLimit`] if the rounding cannot be
        /// certified within `max_work_bits` fractional bits (at most
        /// 2³⁰ − 1). Exact integer products can be wider.
        pub fn $limited(precision: u64, mode: RoundingMode, max_work_bits: u64) -> Result<Float> {
            let p = precision.max(1);
            refine(p, max_work_bits.min(MAX_BITS), |w| {
                let (mid, radius) = $compute(w)?;
                agree(mid, radius, -i128::from(w), p, mode)
            })
        }
    };
}

impl Float {
    constant_methods!(
        pi,
        checked_pi,
        checked_pi_with_limit,
        pi_bounds,
        "Returns π, correctly rounded."
    );
    constant_methods!(
        ln2,
        checked_ln2,
        checked_ln2_with_limit,
        ln2_bounds,
        "Returns ln 2, correctly rounded."
    );
    constant_methods!(
        e,
        checked_e,
        checked_e_with_limit,
        e_bounds,
        "Returns Euler's number e, correctly rounded."
    );
    constant_methods!(
        euler_gamma,
        checked_euler_gamma,
        checked_euler_gamma_with_limit,
        euler_bounds,
        "Returns the Euler–Mascheroni constant γ, correctly rounded."
    );
    constant_methods!(
        catalan,
        checked_catalan,
        checked_catalan_with_limit,
        catalan_bounds,
        "Returns Catalan's constant G, correctly rounded."
    );
}

pub(super) fn pi_bounds(w: u64) -> Result<(Int, Int)> {
    Ok((
        constant(true, w).mul_u64(2),
        Int::from_u64(2 * constant_error(true, w)),
    ))
}

fn ln2_bounds(w: u64) -> Result<(Int, Int)> {
    Ok((constant(false, w), Int::from_u64(constant_error(false, w))))
}

fn e_bounds(w: u64) -> Result<(Int, Int)> {
    // Sum 1/k! by exact binary splitting. After k!, the omitted tail
    // is below 2/(k+1)!, hence below 2^-w once k! exceeds 2^w.
    let mut k = 2;
    // The last half of k factors are each ≥ k/2.
    while (k / 2) * u64::from((k / 2u64).ilog2()) <= w {
        k += k / 2;
    }
    let (_, q, t) =
        crate::float::split_pqt(1, k + 1, &|_| Nat::one(), &Nat::from_u64, &|_| Nat::one());
    let m = t.shl(w).div_rem(&q).unwrap().0;
    Ok((Int::from(m).add(&Int::ONE.mul_2k(w)), Int::from(2)))
}

fn catalan_bounds(w: u64) -> Result<(Int, Int)> {
    // In the Pilehrood sum p(i)/q(i) < 1/128 for i>0, p(0)/q(0)<1
    // and c(i) < 1024(i+1)^2. Consecutive terms shrink by at least
    // 128/5. Thus the tail past k terms is < 32(k+1)^2 · 2^(-7k).
    let k = (w + 2 * u64::from(w.ilog2()) + 16).div_ceil(7);
    if k >= 1 << 24 {
        return Err(Error::ResourceLimit); // u128 polynomial leaf bounds
    }
    Ok((Int::from(catalan_scaled(w, k).shr(6)), Int::from(2)))
}

// Brent–McMillan B1. Write t_k=(N^k/k!)², A=Σ t_k H_k, B=Σ t_k.
// The Bessel series give A/B−ln N = γ + K₀(2N)/I₀(2N).
// Use cosh(t)≥1+t²/2 in K₀'s integral to get K₀ ≤ e^(-2N)√(π/(4N)).
// Integrating e^(2N cos t)/π just over [0,1/√N] gives
// I₀ ≥ e^(2N−1)/(π√N). Their ratio is below 8 e^(-4N) < 8·2^(-5N).
//
// Both partial sums are exact. Beyond 2N each term t_k shrinks
// by ≥4. For m=5N+8 the error in A/B from truncation is bounded by
// Σ_{k>m} k·4^(2N−k) < (m+1)·4^(2N−m) < 2^(-5N), since H_k ≤ k
// and the partial denominator includes t_{2N}.
pub(super) fn euler_bounds(w: u64) -> Result<(Int, Int)> {
    let n = (w + 4).div_ceil(5);
    let (.., d, t, _, v) = split_bm(1, 5 * n + 9, &Nat::from_u64(n).square());
    let denominator = d.mul(&d.square().add(&t));
    let ratio = Int::from(v.shl(w).div_rem(&denominator).unwrap().0);
    let (ln, radius) = logarithm(&iflt(n as i64, 32), w)?;
    Ok((ratio.sub(&ln), radius.add_u64(2)))
}
