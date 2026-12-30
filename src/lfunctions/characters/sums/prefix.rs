//! Partial sums over a period and arbitrary nonnegative endpoints.

use super::super::Phase;
use super::{C, DirichletCharacter, Error, Float, Result, RoundingMode, Sum, phi, work, zero};
use crate::{
    Int,
    lfunctions::euler::{MAX_LIMBS, charge},
};
use alloc::{vec, vec::Vec};

impl DirichletCharacter {
    // Residue 0 is absent from a partial period. For q > 1 it is
    // also zero in a full period, so a long prefix can be replaced
    // by one more period minus a short suffix. For q = 1, k = 0.
    fn shorter_part(&self, k: usize) -> (&[Phase], i64) {
        if k < self.modulus() - k {
            (&self.exponents[1..k + 1], 1)
        } else {
            (&self.exponents[k + 1..], -1)
        }
    }

    // Every root is attained by exactly φ(q)/r units in a period.
    fn periods(&self, end: &Int) -> (Int, &[Phase], i64) {
        let (mut periods, rem) = end.div_rem_trunc(&Int::from(self.modulus()));
        let (part, sign) = self.shorter_part(rem.to_u64().unwrap() as usize);
        if sign < 0 {
            periods.add_assign_u64(1);
        }
        let count = periods.mul_u64((phi(self.modulus()) / self.order()) as u64);
        (count, part, sign)
    }

    // A complete period of a nonprincipal character sums to zero.
    fn incomplete_period(&self, end: &Int) -> (&[Phase], i64) {
        let rem = end.rem_trunc(&Int::from(self.modulus()));
        self.shorter_part(rem.to_u64().unwrap() as usize)
    }

    fn counts(&self, part: &[Phase]) -> Vec<usize> {
        let mut counts = vec![0; self.order()];
        for &value in part {
            if let Some(e) = value.exponent() {
                counts[e] += 1;
            }
        }
        counts
    }

    /// Exact sum of χ(n) for 1 ≤ n ≤ end for a real character.
    /// A principal character counts integers coprime to the modulus.
    /// A negative endpoint or a nonreal character gives [`Error::Domain`].
    pub fn summatory(&self, end: &Int) -> Result<Int> {
        if end.is_negative() || !self.is_real() {
            return Err(Error::Domain);
        }
        if self.is_principal() {
            let (base, part, sign) = self.periods(end);
            let units = part.iter().filter(|&&v| v != Phase::ZERO).count() as i64;
            return Ok(base.add(&Int::from(sign * units)));
        }
        let (part, sign) = self.incomplete_period(end);
        let sum = part
            .iter()
            .map(|&value| match value {
                Phase::ZERO => 0,
                Phase::ONE => 1,
                _ => -1,
            })
            .sum::<i64>();
        Ok(Int::from(sign * sum))
    }

    /// Exact counts of the nonzero values χ(n) for 1 ≤ n ≤ end.
    /// For a character of order r, entry e counts exp(2πi e/r).
    /// The counts include all complete periods even if they cancel.
    /// Returns [`Error::Domain`] for a negative endpoint and
    /// [`Error::ResourceLimit`] if the result exceeds 2²² 64-bit limbs.
    pub fn summatory_coefficients(&self, end: &Int) -> Result<Vec<Int>> {
        if end.is_negative() {
            return Err(Error::Domain);
        }
        // Each count is at least floor(end/q). Since q ≤ 65536, this
        // loses at most one limb. Check the actual lengths below.
        if end.limbs().len() > MAX_LIMBS / self.order() + 1 {
            return Err(Error::ResourceLimit);
        }
        let (base, part, sign) = self.periods(end);
        let mut remaining = MAX_LIMBS;
        self.counts(part)
            .into_iter()
            .map(|count| {
                let value = base.add(&Int::from(sign * count as i64));
                charge(&mut remaining, &value)?;
                Ok(value)
            })
            .collect()
    }

    /// Componentwise correctly rounded sum of χ(n) for 1 ≤ n ≤ end.
    /// The endpoint must be nonnegative. The precision limits are the
    /// same as for [`Self::checked_gauss_sum_at`].
    pub fn checked_summatory(&self, end: &Int, p: u64, mode: RoundingMode) -> Result<C> {
        if end.is_negative() {
            return Err(Error::Domain);
        }
        let base = work(p)?;
        if self.is_real() {
            return Ok(C::new(
                Float::from_int(&self.summatory(end)?, p, mode),
                Float::zero(p),
            ));
        }
        let (part, sign) = self.incomplete_period(end);
        if part.is_empty() {
            return Ok(zero(p));
        }
        Sum::from_counts(self.counts(part), sign).rounded(p, mode, base)
    }
}
