//! Regular terms at one. Keep the residue separate and remove Euler
//! factors before rounding, even for characters induced from modulus one.
use super::{
    B, C, DirichletCharacter, Error, Float, Int, Nearest, Rational, Result, RoundingMode,
    derivative::log_integer,
};
use crate::lfunctions::characters::primes;
use alloc::{vec, vec::Vec};
mod series;
pub(super) use series::{batch, periodic};

pub(super) fn totient(q: usize, factors: &[usize]) -> usize {
    factors.iter().fold(q, |n, p| n - n / p)
}

fn precision(n: usize, p: u64) -> Result<u64> {
    if p == 0 {
        return Err(Error::Domain);
    }
    if n > 256 || p > 8160 {
        return Err(Error::ResourceLimit);
    }
    Ok((p + 40 + 3 * n as u64 / 2).clamp(48, 8192))
}

fn round(b: &B, p: u64, m: RoundingMode) -> Option<Float> {
    let x = b.lo.round(p, m);
    let y = b.hi.round(p, m);
    (x == y && x.is_sign_negative() == y.is_sign_negative()).then_some(x)
}

// The constant coefficient divided by the residue is the logarithmic
// derivative of z L(1+z) at z=0. This needs only positive quantities.
fn constant(q: usize, normalized: bool, p: u64, m: RoundingMode) -> Result<Float> {
    let base = precision(0, p)?;
    if q == 1 {
        return Float::checked_euler_gamma(p, m);
    }
    let factors = primes(q);
    let phi = totient(q, &factors);
    for extra in [0, 64, 256, 1024, 4096] {
        let w = (base + extra).min(8192);
        let mut v = B::at(|r| Float::checked_euler_gamma(w, r))?;
        for &prime in &factors {
            v = v.add(&log_integer(prime, w)?.div(&B::integer(prime as u64 - 1, w))?);
        }
        if !normalized {
            v = v
                .mul(&B::integer(phi as u64, w))?
                .div(&B::integer(q as u64, w))?;
        }
        if let Some(value) = round(&v, p, m) {
            return Ok(value);
        }
        if w == 8192 {
            break;
        }
    }
    Err(Error::ResourceLimit)
}

// z ζ(1+z) = 1 + Σ (-1)^j γ_j z^(j+1)/j!. Multiplication by
// 1−exp(−z log p)/p deletes one Euler factor. Work down the row
// so that the lower terms are still the original coefficients.
pub(super) fn principal_bounds(q: usize, n: usize, w: u64) -> Result<Vec<B>> {
    let mut row = Float::stieltjes_bounds(&Rational::ONE, n, w)?;
    let mut factorial = B::integer(1, w);
    for (j, x) in row.iter_mut().enumerate().skip(1) {
        factorial = factorial.mul(&B::integer(j as u64, w))?;
        *x = x.div(&factorial)?;
        if j % 2 == 1 {
            *x = x.neg();
        }
    }
    row.insert(0, B::integer(1, w));
    for prime in primes(q) {
        let log = log_integer(prime, w)?.neg();
        let mut term = B::integer(1, w).div(&B::integer(prime as u64, w))?;
        let mut factor = vec![B::integer(1, w).sub(&term)];
        for j in 1..row.len() {
            term = term.mul(&log)?.div(&B::integer(j as u64, w))?;
            factor.push(term.neg());
        }
        for j in (0..row.len()).rev() {
            let mut x = row[j].mul(&factor[0])?;
            for k in 1..=j {
                x = x.add(&row[j - k].mul(&factor[k])?);
            }
            row[j] = x;
        }
    }
    Ok(row)
}

pub(super) fn principal(q: usize, n: usize, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
    if n == 0 {
        return Ok(vec![constant(q, false, p, m)?]);
    }
    let base = precision(n, p)?;
    for extra in [0, 64, 256, 1024, 4096] {
        let w = (base + extra).min(8192);
        let row = principal_bounds(q, n, w)?;
        if let Some(result) = row[1..].iter().map(|b| round(b, p, m)).collect() {
            return Ok(result);
        }
        if w == 8192 {
            break;
        }
    }
    Err(Error::ResourceLimit)
}

impl DirichletCharacter {
    /// Exact residue of L(s,χ) at 1. This is φ(q)/q for the principal
    /// character modulo q and zero for every other character.
    pub fn l_residue(&self) -> Rational {
        if !self.is_principal() {
            return Rational::ZERO;
        }
        let q = self.modulus();
        Rational::new(Int::from(totient(q, &primes(q))), Int::from(q))
    }

    /// Constant term of the Laurent expansion of L(s,χ) at one, for
    /// a real character. Includes the principal character at its pole.
    pub fn checked_l_finite_part(&self, p: u64, m: RoundingMode) -> Result<Float> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        if self.is_principal() {
            return constant(self.modulus(), false, p, m);
        }
        self.checked_l(&Float::from_f64(1., 1, Nearest), p, m)
    }

    /// Constant term at one, with independent rounding of both components.
    pub fn checked_complex_l_finite_part(&self, p: u64, m: RoundingMode) -> Result<C> {
        if self.is_real() {
            return Ok(C::new(self.checked_l_finite_part(p, m)?, Float::zero(p)));
        }
        self.checked_complex_l(
            &C::new(Float::from_f64(1., 1, Nearest), Float::zero(1)),
            p,
            m,
        )
    }

    /// Euler–Kronecker constant of the principal L-function, the finite
    /// part divided by its residue. For any other character returns
    /// [`Error::Domain`]. The empty set of deleted primes gives γ.
    pub fn checked_euler_kronecker(&self, p: u64, m: RoundingMode) -> Result<Float> {
        if !self.is_principal() {
            return Err(Error::Domain);
        }
        constant(self.modulus(), true, p, m)
    }
}
