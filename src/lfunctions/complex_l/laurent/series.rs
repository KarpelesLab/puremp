//! Taylor coefficients of the regular part, in ascending powers of s−1.
use super::super::{Pair, add, mul, root, zero};
use super::{
    B, C, DirichletCharacter as Chi, Error, Float, Int, Rational, Result, RoundingMode,
    log_integer, precision, primes, principal, principal_bounds,
};
use crate::{complex::certified::rounded, lfunctions::QuadraticZeta};
use alloc::{vec, vec::Vec};

// Every coefficient in a batch must pass the rounding test, including
// both signs of zero. Refine the whole expression before rounding.
pub(in crate::lfunctions::complex_l) fn batch(
    n: usize,
    p: u64,
    m: RoundingMode,
    mut compute: impl FnMut(u64) -> Result<Vec<Pair>>,
) -> Result<Vec<C>> {
    let base = precision(n, p)?;
    for extra in [0, 64, 256, 1024, 4096] {
        let w = (base + extra).min(8192);
        let mut out = Vec::with_capacity(n + 1);
        for x in compute(w)? {
            let Some(z) = rounded(x, p, m)? else {
                break;
            };
            out.push(z);
        }
        if out.len() == n + 1 {
            return Ok(out);
        }
        if w == 8192 {
            break;
        }
    }
    Err(Error::ResourceLimit)
}

fn scale(x: &Pair, b: &B) -> Result<Pair> {
    Ok((x.0.mul(b)?, x.1.mul(b)?))
}

// z F(1+z) = exp(−z log q) / q · Σ a(r) z ζ(1+z,r/q).
// Sum the Hurwitz rows before applying the common exponential. A
// zero-mean period has no contribution from the pole at any order.
pub(in crate::lfunctions::complex_l) fn periodic(
    q: usize,
    n: usize,
    w: u64,
    residue: Pair,
    active: impl Iterator<Item = usize>,
    weight: impl Fn(usize) -> Result<Pair>,
) -> Result<Vec<Pair>> {
    let mut row = vec![zero(w); n + 2];
    row[0] = residue;
    let size = B::integer(q as u64, w);
    let mut budget = 1u64 << 26;
    for r in active {
        let cost = (n as u64 + 1) * (w / 6 + n as u64 + 16);
        budget = budget.checked_sub(cost).ok_or(Error::ResourceLimit)?;
        let t = weight(r)?;
        let a = Rational::new(Int::from(r), Int::from(q));
        for (z, b) in row[1..].iter_mut().zip(Float::stieltjes_bounds(&a, n, w)?) {
            *z = add(z, &scale(&t, &b)?);
        }
    }
    let log = log_integer(q, w)?.neg();
    let mut exp = vec![B::integer(1, w)];
    let mut divisor = size;
    for (j, z) in row.iter_mut().skip(1).enumerate() {
        let k = B::integer(j as u64 + 1, w);
        let component = |x: &B| -> Result<B> {
            let value = x.div(&divisor)?;
            Ok(if j % 2 == 1 { value.neg() } else { value })
        };
        *z = (component(&z.0)?, component(&z.1)?);
        divisor = divisor.mul(&k)?;
        exp.push(exp[j].mul(&log)?.div(&k)?);
    }
    for j in (1..row.len()).rev() {
        for k in 1..=j {
            row[j] = add(&row[j], &scale(&row[j - k], &exp[k])?);
        }
    }
    row.remove(0);
    Ok(row)
}

fn primitive(chi: &Chi, n: usize, w: u64) -> Result<Vec<Pair>> {
    let q = chi.modulus();
    let residues = (1..=q).filter(|&r| chi.exponent(r).is_some());
    periodic(q, n, w, zero(w), residues, |r| {
        root(chi.exponent(r).unwrap(), chi.order(), w)
    })
}

fn real(row: Vec<C>) -> Vec<Float> {
    row.into_iter().map(|z| z.re).collect()
}

impl Chi {
    /// Coefficients through (s−1)ⁿ of L(s,χ) after subtracting
    /// [the residue](Self::l_residue) divided by s−1. Entry zero is
    /// the finite part. Each coefficient includes the factorial divisor.
    /// Accepts orders through 256 and precisions through 8,160 bits.
    pub fn checked_complex_l_laurent(&self, n: usize, p: u64, m: RoundingMode) -> Result<Vec<C>> {
        precision(n, p)?;
        if self.is_principal() {
            return Ok(principal(self.modulus(), n, p, m)?
                .into_iter()
                .map(|x| C::new(x, Float::zero(p)))
                .collect());
        }
        if n == 0 {
            return Ok(vec![self.checked_complex_l_finite_part(p, m)?]);
        }
        let chi = self.primitive();
        let factors = primes(self.modulus());
        batch(n, p, m, |w| {
            let mut row = primitive(&chi, n, w)?;
            // Delete the primes introduced by induction without
            // enlarging the primitive progression table.
            for &prime in &factors {
                let Some(e) = chi.exponent(prime) else {
                    continue;
                };
                let size = B::integer(prime as u64, w);
                let phase = root(e, chi.order(), w)?;
                let mut factor = vec![(phase.0.div(&size)?, phase.1.div(&size)?)];
                let log = log_integer(prime, w)?.neg();
                for j in 1..=n {
                    let x = log.div(&B::integer(j as u64, w))?;
                    factor.push(scale(&factor[j - 1], &x)?);
                }
                for j in (0..=n).rev() {
                    let mut change = zero(w);
                    for k in 0..=j {
                        change = add(&change, &mul(&row[j - k], &factor[k])?);
                    }
                    row[j] = (row[j].0.sub(&change.0), row[j].1.sub(&change.1));
                }
            }
            if self.is_real() {
                for z in &mut row {
                    z.1 = B::integer(0, w);
                }
            }
            Ok(row)
        })
    }

    /// Real form of [`Self::checked_complex_l_laurent`]. Nonreal
    /// characters give [`Error::Domain`].
    pub fn checked_l_laurent(&self, n: usize, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(real(self.checked_complex_l_laurent(n, p, m)?))
    }
}

impl QuadraticZeta {
    /// Coefficients through (s−1)ⁿ of the regular part of the Dedekind
    /// zeta function at one. The omitted pole has [residue](Self::checked_residue)
    /// L(1,χ). Accepts n ≤ 255 since the product needs one extra derivative.
    pub fn checked_laurent(&self, n: usize, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        precision(n, p)?;
        if n == 256 {
            return Err(Error::ResourceLimit);
        }
        if n == 0 {
            return Ok(vec![self.checked_finite_part(p, m)?]);
        }
        Ok(real(batch(n, p, m, |w| {
            let zeta = principal_bounds(1, n, w)?;
            let l = primitive(self.character(), n + 1, w)?;
            (1..=n + 1)
                .map(|j| {
                    let mut sum = B::integer(0, w);
                    for k in 0..=j {
                        sum = sum.add(&zeta[k].mul(&l[j - k].0)?);
                    }
                    Ok((sum, B::integer(0, w)))
                })
                .collect()
        })?))
    }
}
