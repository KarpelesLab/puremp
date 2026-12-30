//! Finite derivatives and exact cancellation of rational log weights.
use super::{
    C, DirichletSeries, Error, Evaluation, Float, Int, Rational, Result, RoundingMode,
    denominator_bits, primes_up_to, rounded, tiny, work,
};
use alloc::{collections::BTreeMap, vec::Vec};

impl DirichletSeries {
    /// Correctly rounded first derivative of the finite Dirichlet sum,
    /// `−∑ a(n) ln(n) n^(−s)`, at a real argument. The constant at
    /// n = 1 contributes zero. The limits of [`Self::checked_partial_sum`]
    /// apply.
    pub fn checked_partial_sum_derivative(
        &self,
        s: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        let s = C::new(s.clone(), Float::zero(1));
        Ok(self.checked_complex_partial_sum_derivative(&s, p, mode)?.re)
    }

    /// Correctly rounded first derivative of the finite Dirichlet sum
    /// at a complex argument. The limits of [`Self::checked_complex_partial_sum`]
    /// apply. No omitted terms are estimated.
    pub fn checked_complex_partial_sum_derivative(
        &self,
        s: &C,
        p: u64,
        mode: RoundingMode,
    ) -> Result<C> {
        let base = work(s, p)?;
        if let Some(value) = tiny::evaluate(self.coefficients(), s, base, p, mode, true)? {
            return Ok(value);
        }
        for extra in [0, 64, 256, 1024, 4096] {
            let (x, y) = Evaluation::evaluate::<true>(self.coefficients(), s, base + extra)?;
            if extra == 0
                && s.im.is_zero()
                && x.lo <= Float::zero(1)
                && x.hi >= Float::zero(1)
                && self.derivative_vanishes(&s.re) == Some(true)
            {
                return Ok(C::new(Float::zero(p), s.im.round(p, mode)));
            }
            if let (Some(re), Some(im)) = (rounded(x, p, mode), rounded(y, p, mode)) {
                return Ok(C::new(
                    re,
                    if s.im.is_zero() {
                        s.im.round(p, mode)
                    } else {
                        im
                    },
                ));
            }
        }
        Err(Error::ResourceLimit)
    }

    // For s=k/d write n=r m^d with r free of d-th powers. The weight of
    // r^(-s) ln(p) is -Σ a(n) m^(-k) v_p(n). If each rational weight
    // vanishes, the derivative is exactly zero. A depleted work budget
    // or nonzero weight leaves the numerical enclosure in charge.
    fn derivative_vanishes(&self, s: &Float) -> Option<bool> {
        let bits = denominator_bits(s);
        if bits > 4 {
            return None;
        }
        let d = 1 << bits;
        let k = s.checked_ldexp(bits as i64).ok()?.trunc()?.to_i64()? as i32;
        let primes = primes_up_to(self.through().isqrt() as u64);
        let mut sums = BTreeMap::<(u64, u64), Rational>::new();
        let mut factors = Vec::new();
        let mut budget = 1usize << 21;
        for (i, a) in self.coefficients().iter().enumerate().skip(1) {
            if a.is_zero() {
                continue;
            }
            let mut n = i as u64 + 1;
            factors.clear();
            for &p in &primes {
                if p * p > n {
                    break;
                }
                budget = budget.checked_sub(1)?;
                let mut e = 0;
                while n.is_multiple_of(p) {
                    n /= p;
                    e += 1;
                }
                if e > 0 {
                    factors.push((p, e));
                }
            }
            if n != 1 {
                factors.push((n, 1));
            }
            let (mut r, mut m) = (1, 1);
            for &(p, e) in &factors {
                r *= p.pow(e % d);
                m *= p.pow(e / d);
            }
            budget = budget.checked_sub(a.limbs().len() + 1)?;
            let weight = Rational::from(a.clone()).mul(&Rational::from(Int::from(m)).pow(-k));
            for &(p, e) in &factors {
                let sum = sums.entry((r, p)).or_default();
                budget = budget.checked_sub(8 + size(&weight) + size(sum))?;
                sum.addmul(&weight, &Rational::from(Int::from(e)));
            }
        }
        Some(sums.values().all(Rational::is_zero))
    }
}

fn size(x: &Rational) -> usize {
    x.numerator().limbs().len() + x.denominator().limbs().len()
}
