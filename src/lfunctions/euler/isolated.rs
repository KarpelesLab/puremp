//! Single terms of rational generating functions by Bostan–Mori decimation.
use super::{EulerFactor, MAX_PRODUCTS, product};
use crate::{Error, Int, Limits, Result};
use alloc::{vec, vec::Vec};

impl EulerFactor {
    /// The coefficient of X^index in 1/P(X). At a prime p, this is the
    /// coefficient of p^index, with value one for index zero.
    ///
    /// Unlike [`Self::coefficients`], a single term can be computed past
    /// the table limit. Large indices take logarithmically many polynomial
    /// products. Oversized intermediate integers give [`Error::ResourceLimit`].
    pub fn coefficient(&self, index: u64) -> Result<Int> {
        self.isolated(index, false)
    }

    /// A single power sum of the local parameters. Index zero returns
    /// the degree. Uses the same algorithm and size limits as
    /// [`Self::coefficient`].
    pub fn power_sum(&self, index: u64) -> Result<Int> {
        self.isolated(index, true)
    }

    fn isolated(&self, index: u64, powers: bool) -> Result<Int> {
        let d = self.degree();
        if index == 0 {
            return Ok(if powers { Int::from(d) } else { Int::ONE });
        }
        if d == 0 {
            return Ok(Int::ZERO);
        }
        if index <= (2 * d).max(24).min(MAX_PRODUCTS / d) as u64 {
            return Ok(self.expand(index as usize, powers)?.pop().unwrap());
        }

        // P(X) = Q(X^g) has support on multiples of g. Each parameter
        // of Q contributes g roots to P and hence g times its trace.
        let c = self.polynomial().coeffs();
        let mut g = d;
        for (i, x) in c.iter().enumerate().skip(1) {
            if g == 1 {
                break;
            }
            if !x.is_zero() {
                let mut k = i;
                while k != 0 {
                    (g, k) = (k, g % k);
                }
            }
        }
        if !index.is_multiple_of(g as u64) {
            return Ok(Int::ZERO);
        }
        if g > 1 {
            let reduced = Self::new(c.iter().step_by(g).cloned().collect())?;
            let x = reduced.isolated(index / g as u64, powers)?;
            return Ok(if powers { x.mul_u64(g as u64) } else { x });
        }
        if d == 1 {
            return Limits::new(0, 1 << 24, 0).pow(&-&c[1], index);
        }
        if d == 2 {
            return quadratic(&c[1], &c[2], index, powers);
        }

        // Include the trace at zero. Then (d P − X P')/P is proper.
        let numerator = if powers {
            c[..d]
                .iter()
                .enumerate()
                .map(|(i, x)| x.mul_u64((d - i) as u64))
                .collect()
        } else {
            vec![Int::ONE]
        };
        self.decimate(numerator, index)
    }

    fn decimate(&self, mut numerator: Vec<Int>, mut index: u64) -> Result<Int> {
        let d = self.degree();
        let mut squared = None;
        loop {
            let f = squared.as_ref().unwrap_or(self);
            let c = f.polynomial().coeffs();
            check_height(
                d as u32,
                numerator.iter().map(Int::bit_len).max().unwrap(),
                c.iter().map(Int::bit_len).max().unwrap(),
                index,
            )?;
            if index == 1 {
                let mut x = numerator.get(1).cloned().unwrap_or_default();
                x.submul(&numerator[0], &c[1]);
                return Ok(x);
            }

            // Multiply numerator and denominator by P(−X). The new
            // denominator has only even powers, so keep just the terms
            // of the numerator whose parity matches the requested index.
            let mut reflected = c.to_vec();
            for x in reflected.iter_mut().skip(1).step_by(2) {
                *x = -core::mem::take(x);
            }
            numerator = product(&numerator, &reflected)?
                .into_iter()
                .skip((index & 1) as usize)
                .step_by(2)
                .collect();
            if numerator.iter().all(Int::is_zero) {
                return Ok(Int::ZERO);
            }
            squared = Some(f.square_parameters()?);
            index >>= 1;
        }
    }
}

// M = ∏ max(1,|αᵢ|) satisfies |cᵢ| ≤ 2^d M, and Jensen's formula
// gives M ≤ ∑ |cᵢ|. Each of the remaining floor(log₂(index)) steps
// squares M. Reject inevitable height overflow before large products.
fn check_height(d: u32, numerator: u32, height: u32, index: u64) -> Result<()> {
    let bits = (1u32 << 25) / (d + 1);
    let lower = height.saturating_sub(d + 1);
    let upper = u64::from(bits + (d + 1).ilog2() + 1) >> index.ilog2();
    if height.max(numerator) > bits || u64::from(lower) > upper {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

// Decimate (a+bX)/(1+cX+dX²) in registers, without polynomial buffers.
fn quadratic(c: &Int, d: &Int, mut index: u64, powers: bool) -> Result<Int> {
    let (mut a, mut b) = if powers {
        (Int::from(2), c.clone())
    } else {
        (Int::ONE, Int::ZERO)
    };
    let (mut c, mut d) = (c.clone(), d.clone());
    loop {
        check_height(
            2,
            a.bit_len().max(b.bit_len()),
            c.bit_len().max(d.bit_len()),
            index,
        )?;
        if index == 1 {
            b.submul(&a, &c);
            return Ok(b);
        }
        if index.is_multiple_of(2) {
            b = a.mul(&d) - b.mul(&c);
        } else {
            a = b.sub(&a.mul(&c));
            b *= &d;
        }
        c = d.mul_u64(2) - c.square();
        d = d.square();
        index >>= 1;
    }
}
