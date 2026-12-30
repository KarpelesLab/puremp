//! Rankin–Cohen brackets in a common integer denominator.
use super::{MAX_LIMBS, QExpansion, charge, product};
use crate::{Error, Int, Rational, Result, poly::packed};
use alloc::{vec, vec::Vec};

impl QExpansion {
    /// Rankin–Cohen bracket of order n at weights k and l.
    ///
    /// Uses ∑ᵣ (−1)ʳ C(k+n−1,n−r) C(l+n−1,r) θʳf θⁿ⁻ʳg with
    /// θ = q d/dq. Order zero is multiplication. For modular inputs
    /// the result has weight k + l + 2n. The operation is formal and
    /// uses the same Laurent window as [multiplication](Self::mul).
    ///
    /// Each input weight and the order must be at most 512. A bound
    /// on aggregate convolution work is described on [`QExpansion`].
    pub fn rankin_cohen(
        &self,
        rhs: &Self,
        weight: u32,
        rhs_weight: u32,
        order: u32,
    ) -> Result<Self> {
        if weight.max(rhs_weight).max(order) > super::super::MAX_WEIGHT {
            return Err(Error::ResourceLimit);
        }
        if order == 0 {
            return self.mul(rhs);
        }
        let (first, len) = self.product_window(rhs)?;
        let same = weight == rhs_weight && self == rhs;
        if (same && order % 2 == 1)
            || self.coefficients.iter().all(Rational::is_zero)
            || rhs.coefficients.iter().all(Rational::is_zero)
        {
            return Self::new(first, vec![Rational::ZERO; len]);
        }
        let (f, df) = self.integer_prefix(len)?;
        let (g, dg) = rhs.integer_prefix(len)?;
        let last = if same { order / 2 } else { order };
        // Each application of θ adds at most the bit length of the
        // largest absolute exponent to the corresponding packed slot.
        let max_exp = [self.first, self.through(), rhs.first, rhs.through()]
            .into_iter()
            .map(i32::unsigned_abs)
            .max()
            .unwrap_or(0);
        let width = packed::slot_bits(&f, &g) + order * (u32::BITS - max_exp.leading_zeros());
        let slots = (f.len() + g.len() - 1) as u64 * u64::from(last + 1);
        if slots * u64::from(width) > 1 << 29 {
            return Err(Error::ResourceLimit);
        }

        // Differentiation leaves both denominators unchanged. Accumulate
        // integer numerators, pairing r with n-r for equal inputs.
        let mut out = vec![Int::ZERO; len];
        let n = u64::from(order);
        for r in 0..=u64::from(last) {
            let a = Int::binomial(u64::from(weight) + n - 1, n - r);
            let b = Int::binomial(u64::from(rhs_weight) + n - 1, r);
            let mut c = a.mul(&b);
            if c.is_zero() {
                continue;
            }
            if same && r * 2 < n {
                c.mul_assign_u64(2);
            }
            if r % 2 == 1 {
                c = -c;
            }
            let left = derivative(&f, self.first, r)?;
            let right = derivative(&g, rhs.first, n - r)?;
            let mut remaining = MAX_LIMBS;
            for (x, y) in out.iter_mut().zip(product(left, right, len)?) {
                x.addmul(&c, &y);
                charge(&mut remaining, x)?;
            }
        }
        Self::from_numerators(first, out, df.mul(&dg))
    }
}

fn derivative(f: &[Int], first: i32, r: u64) -> Result<Vec<Int>> {
    if r == 0 {
        return Ok(f.to_vec());
    }
    let mut remaining = MAX_LIMBS;
    let mut out = Vec::with_capacity(f.len());
    for (n, x) in (first..).zip(f) {
        let y = if x.is_zero() {
            Int::ZERO
        } else {
            x.mul(&Int::from(n).pow(r))
        };
        charge(&mut remaining, &y)?;
        out.push(y);
    }
    Ok(out)
}
