//! Unramified operations on the reciprocal roots of a local denominator.

use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, MAX_ORDER, charge, newton, product};
use crate::{Error, Int, Limits, Result};
use alloc::{vec, vec::Vec};

impl EulerFactor {
    /// Recover an integral Euler factor from `[d, s₁, …, s_d]`, where sⱼ
    /// is the j-th power sum of the d nonzero parameters. This inverts
    /// `f.power_sums(f.degree())`. Inconsistent degrees and nonintegral
    /// Newton coefficients give [`Error::Domain`].
    pub fn from_power_sums(sums: &[Int]) -> Result<Self> {
        let degree = sums.len().checked_sub(1).ok_or(Error::Domain)?;
        if degree > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if sums[0] != Int::from(degree) {
            return Err(Error::Domain);
        }
        let mut remaining = MAX_LIMBS;
        for s in sums {
            charge(&mut remaining, s)?;
        }
        let f = Self::new(newton(sums, degree, 1, false)?)?;
        if f.degree() != degree {
            return Err(Error::Domain);
        }
        Ok(f)
    }

    /// Replace X by aX, multiplying each parameter by a.
    pub fn scale_parameters(&self, a: &Int) -> Result<Self> {
        if a.is_zero() {
            return Self::new(vec![Int::ONE]);
        }
        if self.degree() == 0 || *a == Int::ONE {
            return Ok(self.clone());
        }
        let mut c = Vec::with_capacity(self.degree() + 1);
        c.push(Int::ONE);
        append_scaled(&mut c, self.polynomial.coeffs()[1..].iter(), a)?;
        Self::new(c)
    }

    // An m-subset with product β has complementary product Δ/β for
    // Δ = det. Each parameter occurs a = C(n−1,m−1) times in the
    // smaller exterior power, so its last coefficient is (−1)^D Δ^a.
    // Reversing that denominator and normalizing the constant gives
    // c_j = (−1)^D b_{D−j} Δ^{j−a}.
    pub(super) fn complementary_exterior_power(&self, m: usize) -> Result<Self> {
        let n = self.degree();
        let smaller;
        let source = if m == 1 {
            self
        } else {
            smaller = match self.power(m, true) {
                Ok(g) => g,
                // The smaller intermediate has its own limb budget.
                // Preserve the direct method if only that budget fails.
                Err(Error::ResourceLimit) => return self.power(n - m, true),
                Err(err) => return Err(err),
            };
            &smaller
        };
        let b = source.polynomial.coeffs();
        let d = source.degree();
        let a = d * m / n;
        let leading = &self.polynomial.coeffs()[n];
        let det = if n.is_multiple_of(2) {
            leading.clone()
        } else {
            -leading
        };
        let mut c = Vec::with_capacity(d + 1);
        c.resize(a + 1, Int::ZERO);
        c[0] = Int::ONE;
        c[a] = b[d - a].clone();
        // Negative exponents divide exactly because the complementary
        // products give an integral symmetric polynomial. The divisors
        // are bounded by |b_D|. For m = 1 this loop is empty.
        let mut divisor = Int::ONE;
        for j in (1..a).rev() {
            divisor *= &det;
            c[j] = b[d - j].div_exact(&divisor);
        }
        append_scaled(&mut c, b[..d - a].iter().rev(), &det)?;
        if d % 2 == 1 {
            for x in &mut c[1..] {
                *x = -core::mem::take(x);
            }
        }
        Self::new(c)
    }

    /// Substitute X^f for X. At residue degree f, this writes a local
    /// factor in the variable for the underlying rational prime.
    /// Zero is not a valid residue degree.
    pub fn substitute_power(&self, f: usize) -> Result<Self> {
        if f == 0 {
            return Err(Error::Domain);
        }
        if self.degree() > MAX_DEGREE / f {
            return Err(Error::ResourceLimit);
        }
        let mut c = vec![Int::ZERO; self.degree() * f + 1];
        for (dst, x) in c.iter_mut().step_by(f).zip(self.polynomial.coeffs()) {
            *dst = x.clone();
        }
        Self::new(c)
    }

    /// Unramified local base change of positive residue degree f.
    /// Replace each parameter α by α^f, retaining multiplicities.
    /// Ramified primes can require additional data.
    pub fn base_change(&self, f: usize) -> Result<Self> {
        if f == 0 {
            return Err(Error::Domain);
        }
        let d = self.degree();
        if d == 0 || f == 1 {
            return Ok(self.clone());
        }
        if d == 1 {
            return self.symmetric_power(f);
        }
        if d == 2 {
            // Two values determine the answer even at odd residue
            // degrees. The new determinant is the f-th power of the old.
            let det = &self.polynomial.coeffs()[2];
            let direct = || {
                let power = Limits::new(0, 1 << 24, 0).pow(det, f as u64)?;
                let trace = self.power_sum(f as u64)?;
                Self::new(vec![Int::ONE, -trace, power])
            };
            match direct() {
                // Keep the original table and squaring algorithms as a
                // fallback for coefficients wider than the scalar limits.
                Err(Error::ResourceLimit) if f <= MAX_ORDER / d => {}
                result => return result,
            }
        }
        if d > 2 && self.polynomial.coeffs()[1].is_zero() {
            let r = self.support_step();
            if r > 1 {
                match self.dilated_base_change(f, r) {
                    Err(Error::ResourceLimit) => {}
                    result => return result,
                }
            }
        }
        // Short odd parts favor the existing product and series path.
        // For long ones, a block projection avoids the full trace table.
        let odd = f >> f.trailing_zeros();
        if d <= 128 && (odd >= 4 * d || f > MAX_ORDER / d) {
            match self.residue_power(f) {
                // The table path can handle wider intermediates for
                // short series at the original index limit.
                Err(Error::ResourceLimit) if f <= MAX_ORDER / d => {}
                result => return result,
            }
        }
        self.base_change_table(f)
    }

    pub(super) fn base_change_table(&self, f: usize) -> Result<Self> {
        let d = self.degree();
        if f > MAX_ORDER / d {
            return Err(Error::ResourceLimit);
        }
        let mut f = f;
        let mut square = None;
        while f.is_multiple_of(2) {
            square = Some(square.as_ref().unwrap_or(self).square_parameters()?);
            f /= 2;
        }
        if f == 1 {
            return Ok(square.unwrap_or_else(|| self.clone()));
        }
        let sums = square.as_ref().unwrap_or(self).power_sums(d * f)?;
        Self::new(newton(&sums, d, f, false)?)
    }

    pub(super) fn square_parameters(&self) -> Result<Self> {
        // For P(X)=E(X²)+X O(X²), the polynomial for the squared
        // parameters satisfies Q(X²)=P(X)P(−X)=E(X²)²−X²O(X²)².
        let c = self.polynomial.coeffs();
        let even: Vec<_> = c.iter().step_by(2).cloned().collect();
        let odd: Vec<_> = c.iter().skip(1).step_by(2).cloned().collect();
        let mut out = product(&even, &even)?;
        out.resize(c.len(), Int::ZERO);
        for (z, y) in out[1..].iter_mut().zip(product(&odd, &odd)?) {
            *z -= y;
        }
        Self::new(out)
    }
}

// Append x₁a, x₂a², … for a nonzero scale and a nonzero final x.
fn append_scaled<'a>(
    c: &mut Vec<Int>,
    tail: impl Iterator<Item = &'a Int> + Clone,
    a: &Int,
) -> Result<()> {
    let mut remaining = MAX_LIMBS;
    for x in c.iter() {
        charge(&mut remaining, x)?;
    }
    // The nonzero last coefficient needs at least as many limbs as a.
    if a.limbs().len() > remaining {
        return Err(Error::ResourceLimit);
    }
    // Every nonzero xⱼ gains at least j floor(log₂|a|) bits. Bound
    // all coefficients together before forming any large powers.
    let bits = u64::from(a.bit_len() - 1);
    if bits != 0 {
        let needed: u64 = tail
            .clone()
            .enumerate()
            .filter(|(_, x)| !x.is_zero())
            .map(|(i, x)| (u64::from(x.bit_len()) + bits * (i + 1) as u64).div_ceil(64))
            .sum();
        if needed > remaining as u64 {
            return Err(Error::ResourceLimit);
        }
    }
    let mut power = Int::ONE;
    let mut previous = 0;
    for (i, x) in tail.enumerate() {
        if x.is_zero() {
            c.push(Int::ZERO);
            continue;
        }
        let limits = Limits::new(0, remaining as u64 * 64, 0);
        let j = i + 1;
        let gap = j - previous;
        power = if gap == 1 {
            limits.mul(&power, a)?
        } else {
            limits.mul(&power, &limits.pow(a, gap as u64)?)?
        };
        previous = j;
        let y = limits.mul(x, &power)?;
        charge(&mut remaining, &y)?;
        c.push(y);
    }
    Ok(())
}
