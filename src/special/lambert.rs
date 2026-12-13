//! Real branches of the inverse of w ↦ w exp(w).
use super::*;
use core::cmp::Ordering::{Greater, Less};

fn lambert(x: &Float, p: u64, mode: RoundingMode, lower: bool) -> Result<Float> {
    let base = work(p, &[], x)?;
    let negative = x.is_sign_negative();
    if lower && (!negative || x.is_zero()) {
        return Err(Error::Domain);
    }
    if x.is_zero() {
        return Ok(x.round(p, mode));
    }
    let target = x.abs();
    // For negative arguments work with t = -W(x), and t exp(-t).
    // This increases until t=1 then decreases, so the first comparison
    // both verifies the real domain and selects a monotone half-line.
    invert::positive(p, mode, negative, |t| {
        let exponent = if negative { t.neg() } else { t.clone() };
        for extra in [0, 64, 256, 1024, 4096] {
            let w = base + extra;
            if w > 1 << 24 {
                break;
            }
            let at = |m| t.checked_mul(&exponent.checked_exp(w, m)?, w, m);
            // A nonzero algebraic t times exp(±t) is transcendental.
            // Hence even equality with a dyadic bound gives a strict test.
            let cmp = if at(TowardNegative)? >= target {
                Greater
            } else if at(TowardPositive)? <= target {
                if negative && t == &num(1, 1) {
                    return Err(Error::Domain);
                }
                Less
            } else {
                continue;
            };
            return Ok(if lower { cmp.reverse() } else { cmp });
        }
        Err(Error::ResourceLimit)
    })
}

impl Float {
    /// Correctly rounded principal real Lambert W₀(self) for finite
    /// self ≥ −1/e. Preserves signed zero. See [`crate::special`] for
    /// input and resource limits.
    pub fn checked_lambert_w(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        lambert(self, p, mode, false)
    }

    /// Correctly rounded lower real Lambert W₋₁(self) for −1/e ≤ self < 0.
    /// The result is at most −1. Zero gives [`Error::Domain`].
    /// See [`Float::checked_lambert_w`] for limits.
    pub fn checked_lambert_wm1(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        lambert(self, p, mode, true)
    }
}
