//! Dawson's integral for finite real inputs.
use super::{
    bounds::{Bounds as B, certify},
    *,
};
use RoundingMode::TowardPositive as Up;

// Put t=x². Then 2xD(x)=∫₀ᵗ exp(−u)(1−u/t)^(−1/2) du.
// Expand at zero through degree w−1 and integrate each term to infinity.
// On [0,t/2] the tail contributes at most 2w!/t^w since coefficients
// are ≤1. The exact integral on [t/2,t] contributes ≤2t exp(−t/2).
// Extending the polynomial from t/2 to infinity adds ≤3 exp(−t/4)
// by factoring out exp(−t/4) and integrating against exp(−u/2).
// Together these errors are below 2^(-w) when t≥16w and w≥48.
fn large(x: &B, t: &B, w: u64) -> Result<B> {
    let two = B::integer(2, w);
    let den = t.mul(&two)?;
    let one = B::integer(1, w);
    let mut term = one.clone();
    let mut sum = one;
    for n in 1..w {
        term = term.mul(&B::integer(2 * n - 1, w))?.div(&den)?;
        sum = sum.add(&term);
    }
    let eps = Float::from_int_exp(&Int::ONE, -(w as i64), w, Nearest);
    sum.widen(&eps).div(&x.mul(&two)?)
}

// D(x) = x exp(−t) Σ t^n / (n! (2n+1)). Positive terms avoid cancellation.
fn small(x: &B, t: &B, w: u64) -> Result<B> {
    let mut term = B::integer(1, w);
    let mut sum = term.clone();
    for n in 1..=64 * w + 8 {
        term = term.mul(t)?.div(&B::integer(n, w))?;
        let v = term.div(&B::integer(2 * n + 1, w))?;
        if num(n, w) >= t.hi.add(&t.hi, w, Up) && v.hi <= sum.hi.ulp() {
            sum.hi = sum.hi.add(&v.hi.add(&v.hi, w, Up), w, Up);
            return x.mul(&sum)?.mul(&t.neg().exp()?);
        }
        sum = sum.add(&v);
    }
    Err(Error::NoConvergence)
}

impl Float {
    /// Correctly rounded real Dawson integral exp(−x²) ∫₀ˣ exp(t²) dt.
    /// Signed zero is preserved. See [`crate::special`] for working limits.
    pub fn checked_dawson(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        let base = work(p, &[], self)?;
        if self.is_zero() {
            return self.checked_round(p, mode);
        }
        certify(base, p, mode, |w| {
            let x = B::point(&self.abs().round(w, Nearest));
            let t = x.mul(&x)?;
            let tiny = Float::from_int_exp(&Int::ONE, -(w as i64) - 4, w, Nearest);
            // Rounding boundaries for a p-bit result all lie on the
            // w-bit grid. For a correction strictly inside one grid gap,
            // any point inside that gap rounds identically.
            let y = if t.hi < tiny {
                // For x>0, 0 < x−D(x) ≤ x(1−exp(−t)) ≤ xt.
                B::point(&x.lo.round(w + 1, Nearest).next_down())
            } else if t.lo >= Float::from_int_exp(&Int::ONE, w as i64 + 6, w, Nearest) {
                // 1 < 2x D(x) < 1 + 3/t for t ≥ 16. Integrate
                // 1+u/(2t) as a lower bound. For the upper bound use
                // 1+2u/t up to t/2 and 2t exp(−t/2) < 1/t thereafter.
                let lead = B::integer(1, w).div(&x.mul(&B::integer(2, w))?)?;
                if lead.lo == lead.hi {
                    B::point(&lead.lo.round(w + 1, Nearest).next_up())
                } else {
                    large(&x, &t, w)?
                }
            } else if t.lo >= num(16 * w, w) {
                large(&x, &t, w)?
            } else {
                small(&x, &t, w)?
            };
            Ok(Some(if self.is_sign_negative() { y.neg() } else { y }))
        })
    }
}

impl Float {
    /// Correctly rounded real imaginary error function
    /// erfi(x) = (2/√π) ∫₀ˣ exp(t²) dt. Preserves the sign of zero.
    /// For a scaled value, use [`Self::checked_dawson`].
    pub fn checked_erfi(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let base = work(p, &[], self)?;
        if self.is_zero() {
            return self.checked_round(p, mode);
        }
        certify(base, p, mode, |w| {
            let factor = B::at(|m| self.checked_mul(self, w, m))?.exp()?;
            let d = B::at(|m| self.checked_dawson(w, m))?;
            let root = B::at(|m| Float::checked_pi(w, m)?.checked_sqrt(w, m))?;
            let value = B::integer(2, w).mul(&factor)?.mul(&d)?.div(&root)?;
            Ok(Some(value))
        })
    }
}
