//! Differentiate the primitive progression sum and any missing Euler factors.
use super::{
    B, C, DirichletCharacter, Error, Float, Nearest, Pair, Progressions, Result, RoundingMode,
    Special, add, mul, omitted_factor, refine, root, work, zero,
};
use crate::lfunctions::characters::primes;
use alloc::vec::Vec;

// The value and slope use the same Euler–Maclaurin plan. In the
// nonreal case each character phase is also evaluated only once.
pub(in crate::lfunctions) fn primitive_pair(
    chi: &DirichletCharacter,
    s: &C,
    w: u64,
) -> Result<(Pair, Pair)> {
    let mut plan = Progressions::derivative(s, chi.modulus() as u64, w)?;
    let (mut value, mut slope) = (zero(w), zero(w));
    for a in 1..=chi.modulus() {
        if let Some(e) = chi.exponent(a) {
            let (v, d) = plan.sum_with_derivative(a as u64)?;
            let (v, d) = if e == 0 {
                (v, d)
            } else if 2 * e == chi.order() {
                ((v.0.neg(), v.1.neg()), (d.0.neg(), d.1.neg()))
            } else {
                let phase = root(e, chi.order(), w)?;
                (mul(&v, &phase)?, mul(&d, &phase)?)
            };
            value = add(&value, &v);
            slope = add(&slope, &d);
        }
    }
    Ok((value, slope))
}

pub(super) fn primitive_slope(chi: &DirichletCharacter, s: &C, w: u64) -> Result<Pair> {
    Ok(primitive_pair(chi, s, w)?.1)
}

pub(super) fn log_integer(n: usize, w: u64) -> Result<B> {
    B::at(|r| B::integer(n as u64, w).lo.checked_ln(w, r))
}

// At zero, 1 − p^(−s) has a simple zero of slope ln p. Remove that
// prime from the modulus and evaluate all other factors exactly at 0.
// For the odd completion, the remaining scale is the original √q.
pub(super) fn at_zero(
    primitive: &DirichletCharacter,
    mut q: usize,
    prime: usize,
    completed: bool,
    base: u64,
    p: u64,
    mode: RoundingMode,
) -> Result<C> {
    let scale = if completed { q } else { 1 };
    while q.is_multiple_of(prime) {
        q /= prime;
    }
    let coefficients = primitive.induce(q)?.l_at_nonpositive_coefficients(0)?;
    let value = Special::new(&coefficients, scale);
    refine(base, p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let (x, y) = value.at(w)?;
        let log = log_integer(prime, w)?;
        Ok((x.mul(&log)?, y.mul(&log)?))
    })
}

// Differentiate products directly, so all factors may have zeros.
pub(super) fn product((v, d): (Pair, Pair), (a, b): (Pair, Pair)) -> Result<(Pair, Pair)> {
    Ok((mul(&v, &a)?, add(&mul(&d, &a)?, &mul(&v, &b)?)))
}

pub(super) fn remove_slope(
    mut pair: (Pair, Pair),
    omitted: &[(usize, usize)],
    order: usize,
    s: &C,
    w: u64,
) -> Result<Pair> {
    for &(prime, e) in omitted {
        let (factor, t) = omitted_factor(s, prime, e, order, w)?;
        let log = log_integer(prime, w)?;
        let d = (t.0.mul(&log)?, t.1.mul(&log)?);
        pair = product(pair, (factor, d))?;
    }
    Ok(pair.1)
}

impl DirichletCharacter {
    /// Correctly rounded derivative L′(s,χ) for a real character and real s.
    /// Returns [`Error::Domain`] for nonreal characters. See
    /// [`Self::checked_complex_l_derivative`] for the domain and work limits.
    pub fn checked_l_derivative(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(self
            .checked_complex_l_derivative(&C::new(s.clone(), Float::zero(1)), p, mode)?
            .re)
    }

    /// Derivative L′(s,χ) in the argument s, correctly rounded in each
    /// component. The pole at s = 1 for principal characters gives
    /// [`Error::Domain`]. For all other characters the common pole of the
    /// progression sums is subtracted analytically near 1. For induced
    /// characters the product rule includes every missing Euler factor,
    /// even at its zeros. The [module work limits](crate::lfunctions) apply.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};
    ///
    /// let chi = DirichletCharacter::quadratic(5)?;
    /// let slope = chi.checked_l_derivative(&Float::zero(64), 120, Nearest)?;
    /// assert_eq!(slope.to_f64(), 0.48121182505960347);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_complex_l_derivative(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        if self.modulus() == 1 {
            return s.checked_zeta_derivative(p, mode);
        }
        if self.is_principal() && s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest) {
            return Err(Error::Domain);
        }
        let base = work(s, p)?;
        if super::near_principal_pole(self, s, base) {
            let factors = primes(self.modulus());
            return refine(base, p, mode, |w| {
                Progressions::principal(s, &factors, true, w)
            });
        }
        let primitive = self.primitive();
        let omitted: Vec<_> = primes(self.modulus())
            .into_iter()
            .filter_map(|j| primitive.exponent(j).map(|e| (j, e)))
            .collect();
        if s.re.is_zero() && s.im.is_zero() {
            let mut zeros = omitted.iter().filter(|(_, e)| *e == 0);
            if let Some(&(prime, _)) = zeros.next() {
                if zeros.next().is_some() || (!self.is_principal() && self.parity() == 0) {
                    return Ok(C::new(Float::zero(p), Float::zero(p)));
                }
                return at_zero(&primitive, self.modulus(), prime, false, base, p, mode);
            }
        }
        refine(base, p, mode, |w| {
            let pair = primitive_pair(&primitive, s, w)?;
            let mut slope = remove_slope(pair, &omitted, primitive.order(), s, w)?;
            if s.im.is_zero() && self.is_real() {
                slope.1 = B::point(&s.im.round(w, Nearest));
            }
            Ok(slope)
        })
    }
}
