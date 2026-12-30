//! Principal characters in a punctured neighborhood of s = 1.
use super::{B, C, Pair, Progressions, Result, add, exprel, ln_positive, mul, scale};

impl Progressions {
    // For a prime with χ*(p) = 1 write 1−p^(−s) as u exprel(−u)
    // with u = s ln p. This preserves both the simple zero and its
    // small real component at purely imaginary arguments.
    pub(crate) fn vanishing_factor(s: &C, prime: usize, w: u64) -> Result<Pair> {
        let log = ln_positive(&B::integer(prime as u64, w))?;
        let u = (log.mul(&B::point(&s.re))?, log.mul(&B::point(&s.im))?);
        mul(&u, &exprel(&(u.0.neg(), u.1.neg()), false)?)
    }

    // Write L(s) = R/δ + A(s) with δ = s−1. Multiplication by an
    // Euler factor F(s) = f₀ + δ b(s) gives residue R f₀ and regular
    // part A F + R b. Differentiate this analytic part directly.
    pub(crate) fn principal(s: &C, primes: &[usize], derivative: bool, w: u64) -> Result<Pair> {
        let mut plan = Self::new(s, 1, w)?;
        let one = B::integer(1, w);
        let delta = (plan.s.0.sub(&one), plan.s.1.clone());
        let mut value = plan.hurwitz(&one, true)?;
        let mut slope = if derivative {
            Some(Self::derivative(s, 1, w)?.hurwitz(&one, true)?)
        } else {
            None
        };
        let mut residue = one.clone();
        for &prime in primes {
            // b(s) = (ln p / p) exprel(−δ ln p).
            let p = B::integer(prime as u64, w);
            let log = ln_positive(&p)?;
            let u = scale(&delta, &log.neg())?;
            let coefficient = log.div(&p)?;
            let f0 = one.sub(&one.div(&p)?);
            let b = scale(&exprel(&u, false)?, &coefficient)?;
            let mut factor = mul(&delta, &b)?;
            factor.0 = factor.0.add(&f0);
            if let Some(d) = &mut slope {
                let db = scale(&exprel(&u, true)?, &log.mul(&coefficient)?.neg())?;
                let df = add(&b, &mul(&delta, &db)?);
                let product = add(&mul(d, &factor)?, &mul(&value, &df)?);
                *d = add(&product, &scale(&db, &residue)?);
            }
            value = add(&mul(&value, &factor)?, &scale(&b, &residue)?);
            residue = residue.mul(&f0)?;
        }
        plan.restore_pole(slope.unwrap_or(value), Some(&residue), derivative)
    }
}
