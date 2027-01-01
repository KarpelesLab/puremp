//! Discrete coefficient decisions from a spectral enclosure.
use super::{
    B, Complex, Down, Error, Int, Interval, MangoldtRecovery, Result, Up, bounds, finish, work,
};
use crate::lfunctions::complex_l::root_of_unity;

/// The exact logarithmic derivative coefficient at a prime power.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpectralCoefficient {
    /// Zero, for example at a prime dividing the conductor.
    Zero,
    /// exp(2πi exponent/order), using the character's order as denominator.
    RootOfUnity {
        /// Phase numerator in 0..order.
        exponent: usize,
        /// Order of the character, or one for zeta.
        order: usize,
    },
}

impl MangoldtRecovery {
    /// Index m of this von Mangoldt coefficient.
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Certify a zero coefficient without needing a prime-power
    /// decomposition. Any nonzero value has magnitude at least log 2.
    /// A false result leaves open whether the value is zero.
    pub fn certifies_zero(&self) -> Result<bool> {
        let a = bounds(&self.value.re, 64).magnitude();
        let b = bounds(&self.value.im, 64).magnitude();
        let threshold = B::integer(2, 64).lo.checked_ln(64, Down)?;
        let norm = a
            .checked_mul(&a, 64, Up)?
            .add(&b.checked_mul(&b, 64, Up)?, 64, Up);
        Ok(norm < threshold.checked_mul(&threshold, 64, Down)?)
    }

    /// Divide by log p at m = p^j, j ≥ 1. The result encloses χ(p)^j
    /// (one for zeta). An incorrect or composite base gives [`Error::Domain`].
    pub fn prime_power_coefficient(&self, prime: u64) -> Result<Complex<Interval>> {
        if prime < 2 || !self.index.is_multiple_of(prime) || !Int::from(prime).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let mut n = self.index;
        while n.is_multiple_of(prime) {
            n /= prime;
        }
        if n != 1 {
            return Err(Error::Domain);
        }
        let p = self.value.re.precision();
        let w = work(p)?;
        let base = B::integer(prime, w);
        let log = B::at(|m| base.lo.checked_ln(w, m))?;
        let divide = |x: &Interval| -> Result<Interval> { Ok(finish(&bounds(x, w).div(&log)?, p)) };
        Ok(Complex::new(
            divide(&self.value.re)?,
            divide(&self.value.im)?,
        ))
    }

    /// Certify a discrete value using only the enclosure, the prime
    /// and the character order. Does not consult the character table
    /// at the index. Returns `None` when more than one candidate remains.
    pub fn identify_prime_power(&self, prime: u64) -> Result<Option<SpectralCoefficient>> {
        let value = self.prime_power_coefficient(prime)?;
        identify(&value, self.character_order)
    }
}

fn identify(z: &Complex<Interval>, order: usize) -> Result<Option<SpectralCoefficient>> {
    let mut result =
        (z.re.contains_zero() && z.im.contains_zero()).then_some(SpectralCoefficient::Zero);
    // On a quadrant the two coordinates are monotone. Subdivide only
    // arcs whose endpoint rectangle intersects the enclosure. Rounded
    // endpoints may leave extra candidates but never exclude a true one.
    for i in 0..4 {
        let lo = (order * i).div_ceil(4);
        let end = (order * (i + 1)).div_ceil(4);
        if lo < end && !visit(z, order, lo, end - 1, &mut result)? {
            return Ok(None);
        }
    }
    result.map(Some).ok_or(Error::NoConvergence)
}

fn visit(
    z: &Complex<Interval>,
    order: usize,
    lo: usize,
    hi: usize,
    result: &mut Option<SpectralCoefficient>,
) -> Result<bool> {
    let root = |i| root_of_unity(i as u64, order as u64, 80);
    let start = root(lo)?;
    let stop = if lo == hi { start.clone() } else { root(hi)? };
    let outside = |x: &Interval, a: &B, b: &B| {
        (x.lower() > &a.hi && x.lower() > &b.hi) || (x.upper() < &a.lo && x.upper() < &b.lo)
    };
    if outside(&z.re, &start.0, &stop.0) || outside(&z.im, &start.1, &stop.1) {
        return Ok(true);
    }
    if lo == hi {
        return Ok(result
            .replace(SpectralCoefficient::RootOfUnity {
                exponent: lo,
                order,
            })
            .is_none());
    }
    let mid = (lo + hi) / 2;
    Ok(visit(z, order, lo, mid, result)? && visit(z, order, mid + 1, hi, result)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_on_axes_and_quadrant_boundaries() -> Result<()> {
        for order in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17, 64, 257, 65_535] {
            for e in [0, order / 4, order / 2, 3 * order / 4, order - 1] {
                let (re, im) = root_of_unity(e as u64, order as u64, 128)?;
                let v = Complex::new(finish(&re, 64), finish(&im, 64));
                assert_eq!(
                    identify(&v, order)?,
                    Some(SpectralCoefficient::RootOfUnity { exponent: e, order })
                );
            }
        }
        Ok(())
    }
}
