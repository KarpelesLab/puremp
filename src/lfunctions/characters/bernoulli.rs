//! Generalized Bernoulli values grouped by character exponent.
use super::DirichletCharacter;
use crate::{Error, Int, Rational, Result, float::bernoulli_coefficients};
use alloc::{vec, vec::Vec};

// Clear one denominator for −q^(m−1) B_m(x/q)/m. Only the second
// highest term has the opposite parity to m. Store the coefficients
// of x^m, x^(m−1), x^(m−2), x^(m−4), ... in that order.
fn polynomial(q: u64, m: u64) -> (Vec<Int>, Int) {
    let bernoulli: Vec<_> = bernoulli_coefficients(m / 2).collect();
    let mq = Int::from_u64(m * q);
    let d = bernoulli
        .iter()
        .fold(mq.lcm(&Int::from(2)), |d, b| d.lcm(b.denominator()));
    let mut c = Vec::with_capacity(bernoulli.len() + 2);
    c.push(-d.div_exact(&mq));
    c.push(d.div_2k_trunc(1));

    // The shared generator gives B_k/k for even k. The corresponding
    // weight is binomial(m−1,k−1) q^(k−1). Advance it by two each step.
    let mut weight = Int::from_u64((m - 1) * q);
    for (k, b) in (2..=m).step_by(2).zip(bernoulli) {
        let scale = d.div_exact(b.denominator());
        c.push(-weight.mul(b.numerator()).mul(&scale));
        if k + 2 <= m {
            weight.mul_assign_u64((m - k) * (m - k - 1) * q * q);
            weight = weight.div_exact(&Int::from_u64(k * (k + 1)));
        }
    }
    (c, d)
}

fn evaluate(c: &[Int], m: u64, a: u64) -> Int {
    let mut v = c[0].mul_u64(a);
    v += &c[1];
    v.mul_assign_u64(a);
    v += &c[2];
    for b in &c[3..] {
        v.mul_assign_u64(a * a);
        v += b;
    }
    if m % 2 == 1 {
        v.mul_assign_u64(a);
    }
    v
}

impl DirichletCharacter {
    fn check_degree(&self, n: u64) -> Result<()> {
        if n > 512 || self.modulus() as u64 * (n + 1).pow(2) > 1 << 25 {
            return Err(Error::ResourceLimit);
        }
        Ok(())
    }

    // For q>2 the units appear in distinct pairs a, q−a. For q=1 and
    // q=2 evaluate a=1 once. The first two degrees fit a signed machine
    // integer even after summation (absolute value at most q³ ≤ 2^48).
    fn lower_half(&self, m: u64) -> (Vec<Int>, Int) {
        let q = self.modulus() as i64;
        let last = (self.modulus() / 2).max(1);
        if m <= 2 {
            let mut sums = vec![0i64; self.order()];
            for a in 1..=last {
                if let Some(e) = self.exponent(a) {
                    let a = a as i64;
                    sums[e] += if m == 1 {
                        q - 2 * a
                    } else {
                        6 * a * (q - a) - q * q
                    };
                }
            }
            let d = if m == 1 { 2 * q } else { 12 * q };
            return (sums.into_iter().map(Int::from).collect(), Int::from(d));
        }
        let (coeffs, d) = polynomial(q as u64, m);
        let mut sums = vec![Int::ZERO; self.order()];
        for a in 1..=last {
            if let Some(e) = self.exponent(a) {
                sums[e] += evaluate(&coeffs, m, a as u64);
            }
        }
        (sums, d)
    }

    /// Exact L(−n,χ) as rational coefficients in powers of a root of unity.
    /// For r = [`Self::order`], the result has length r and represents
    /// ∑ cⱼ exp(2πi j/r). Coefficients are grouped by character exponent,
    /// without reduction modulo the cyclotomic polynomial.
    ///
    /// Requires n ≤ 512 and modulus × (n + 1)² ≤ 2²⁵.
    pub fn l_at_nonpositive_coefficients(&self, n: u64) -> Result<Vec<Rational>> {
        // L(−n,χ) = −q^n/(n+1) ∑ χ(a) B_{n+1}(a/q).
        self.check_degree(n)?;
        let m = n + 1;
        let even = self.parity() == 0;
        if self.modulus() > 1 && even && m % 2 == 1 {
            // Paired terms cancel within each exponent. For q=2 this
            // follows from B_m(1/2) = 0 for odd m.
            return Ok(vec![Rational::ZERO; self.order()]);
        }
        let (mut sums, d) = self.lower_half(m);
        if self.modulus() > 2 {
            // B_m(1−x) = (−1)^m B_m(x). For an odd character the
            // paired value has exponent shifted by half the order.
            if even {
                for v in &mut sums {
                    v.mul_assign_u64(2);
                }
            } else {
                let (lower, upper) = sums.split_at_mut(self.order() / 2);
                for (a, b) in lower.iter_mut().zip(upper) {
                    if m.is_multiple_of(2) {
                        *a += &*b;
                        *b = a.clone();
                    } else {
                        *a -= &*b;
                        *b = a.neg();
                    }
                }
            }
        }
        Ok(sums
            .into_iter()
            .map(|s| Rational::new(s, d.clone()))
            .collect())
    }

    /// Exact L(−n,χ) for a real character, including the value at zero.
    /// The generalized Bernoulli computation requires n ≤ 512 and
    /// modulus × (n + 1)² ≤ 2²⁵.
    pub fn l_at_nonpositive(&self, n: u64) -> Result<Rational> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        // Trivial zeros. The modulus-one value ζ(0) is exceptional.
        if self.parity() == (n % 2) as usize && (n != 0 || self.modulus() > 1) {
            self.check_degree(n)?;
            return Ok(Rational::ZERO);
        }
        let sums = self.l_at_nonpositive_coefficients(n)?;
        Ok(sums[0].sub(sums.get(1).unwrap_or(&Rational::ZERO)))
    }
}
