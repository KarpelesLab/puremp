//! Exact verification with Gaussian integers and signed quarter turns.
use super::MAX_MACHIN_DENOMINATORS;
use crate::{Error, Int, Result};
use alloc::vec::Vec;

const MAX_BITS: u64 = 1 << 20;

/// Verify `a₀ π/4 + Σ aᵢ atan(1/nᵢ) = 0` exactly, including the winding.
#[doc = include_str!("../../docs/machin.md")]
pub fn verify_machin(denominators: &[i64], coefficients: &[Int]) -> Result<bool> {
    if coefficients.len().checked_sub(1) != Some(denominators.len()) {
        return Err(Error::Domain);
    }
    if denominators.len() > MAX_MACHIN_DENOMINATORS {
        return Err(Error::ResourceLimit);
    }
    if denominators.iter().any(|&n| n < 2) {
        return Err(Error::Domain);
    }

    // The modulus of n+i is strictly below 2^bit_length(n). Charge
    // each repetition before constructing any Gaussian products.
    let mut bits = MAX_BITS;
    let mut terms = Vec::with_capacity(coefficients.len());
    let ns = core::iter::once(1).chain(denominators.iter().copied());
    for (n, coefficient) in ns.zip(coefficients) {
        let k = coefficient.to_i64().ok_or(Error::ResourceLimit)?;
        if k == 0 {
            continue;
        }
        let cost = u64::from(n.ilog2() + 1);
        if k.unsigned_abs() > bits / cost {
            return Err(Error::ResourceLimit);
        }
        bits -= k.unsigned_abs() * cost;
        terms.push((n, k));
    }

    let angle = product(&terms);
    Ok(angle.turns == 0 && angle.im.is_zero())
}

// Keep the total angle as turns·π/2 + arg(re + i·im), with re > 0
// and im ≥ 0. The preflight bounds |turns| by the total bit budget.
struct Angle {
    turns: i64,
    re: Int,
    im: Int,
}

impl Angle {
    const ZERO: Self = Self {
        turns: 0,
        re: Int::ONE,
        im: Int::ZERO,
    };

    // The sum of two residual angles is in [0, π). A nonpositive
    // real part requires exactly one rotation by −π/2, including
    // the case of a sum on the positive imaginary axis.
    fn normalize(turns: i64, re: Int, im: Int) -> Self {
        if re.is_positive() {
            Self { turns, re, im }
        } else {
            Self {
                turns: turns + 1,
                re: if re.is_zero() { Int::ONE } else { im },
                im: re.neg(),
            }
        }
    }

    fn add(&self, other: &Self) -> Self {
        let mut re = self.re.mul(&other.re);
        re.submul(&self.im, &other.im);
        let mut im = self.re.mul(&other.im);
        im.addmul(&self.im, &other.re);
        Self::normalize(self.turns + other.turns, re, im)
    }

    fn double(&self) -> Self {
        let re = self.re.add(&self.im).mul(&self.re.sub(&self.im));
        let im = self.re.mul(&self.im).mul_2k(1);
        Self::normalize(2 * self.turns, re, im)
    }

    fn multiple(n: i64, k: i64) -> Self {
        // The negative angle has direction n−i = −i(1+ni).
        let mut base = if k.is_positive() {
            Self {
                turns: 0,
                re: Int::from(n),
                im: Int::ONE,
            }
        } else {
            Self {
                turns: -1,
                re: Int::ONE,
                im: Int::from(n),
            }
        };
        let mut count = k.unsigned_abs();
        let mut sum = Self::ZERO;
        while count > 1 {
            if count & 1 != 0 {
                sum = sum.add(&base);
            }
            base = base.double();
            count >>= 1;
        }
        sum.add(&base)
    }
}

// A balanced tree avoids repeatedly multiplying a growing product by
// individual small factors.
fn product(terms: &[(i64, i64)]) -> Angle {
    match terms {
        [] => Angle::ZERO,
        &[(n, k)] => Angle::multiple(n, k),
        _ => {
            let (left, right) = terms.split_at(terms.len() / 2);
            product(left).add(&product(right))
        }
    }
}
