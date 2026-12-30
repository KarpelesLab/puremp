//! Composed sums and products of rational polynomials via Newton identities.

use super::Poly;
use crate::{Error, Int, Rational as Q, Result};
use alloc::{vec, vec::Vec};

impl Poly<Q> {
    /// The monic polynomial with all pairwise sums of the roots of
    /// `self` and `rhs`, counted with multiplicity. Nonzero constants
    /// give the empty product 1. A zero input gives [`Error::Domain`].
    ///
    /// ```
    /// use puremp::{Poly, Rational as Q};
    /// let poly = |a: &[i64]| Poly::new(a.iter().copied().map(Q::from).collect());
    /// let a = poly(&[-2, 0, 1]);
    /// let b = poly(&[-3, 0, 1]);
    /// assert_eq!(a.composed_sum(&b)?, poly(&[1, 0, -10, 0, 1]));
    /// assert_eq!(a.composed_product(&b)?, poly(&[36, 0, -12, 0, 1]));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn composed_sum(&self, rhs: &Self) -> Result<Self> {
        combine(self, rhs, true)
    }

    /// The monic polynomial with all pairwise products of the roots,
    /// counted with multiplicity, including zero roots. See
    /// [`Self::composed_sum`] for the error and constant conventions.
    pub fn composed_product(&self, rhs: &Self) -> Result<Self> {
        combine(self, rhs, false)
    }

    /// Exact power sums of all complex roots through exponent `through`,
    /// counting multiplicity. Entry zero is the degree, including zero
    /// roots. The zero polynomial gives [`Error::Domain`].
    pub fn root_power_sums(&self, through: usize) -> Result<Vec<Q>> {
        if self.is_zero() {
            return Err(Error::Domain);
        }
        let p = self.monic();
        let d = root_scale(&p);
        Ok(unscale(power_sums(&p, &d, through)?, &d))
    }
}

// Choose D so D^j c_j is integral for every coefficient c_j of
// x^(m-j). For dyadic inputs use the smallest power of two that
// works. For other denominators their LCM suffices.
fn root_scale(p: &Poly<Q>) -> Int {
    let mut odd = Int::ONE;
    let mut bits = 0;
    for (j, c) in p.coeffs().iter().rev().enumerate().skip(1) {
        let d = c.denominator();
        if !d.is_one() {
            let b = u64::from(d.trailing_zeros());
            bits = bits.max(b.div_ceil(j as u64));
            odd = odd.lcm(&d.div_2k_trunc(b));
        }
    }
    odd.mul_2k(bits)
}

// Newton's identity S_k + c_1 S_(k-1) + ... + k c_k = 0,
// with the polynomial made integral by multiplying each root by D.
fn power_sums(p: &Poly<Q>, d: &Int, through: usize) -> Result<Vec<Int>> {
    let mut sums = Vec::new();
    sums.try_reserve_exact(through.checked_add(1).ok_or(Error::ResourceLimit)?)
        .map_err(|_| Error::ResourceLimit)?;
    sums.push(Int::from(p.degree().unwrap() as u64));
    let mut weight = Int::ONE;
    let mut terms = Vec::new();
    for (j, c) in p.coeffs().iter().rev().enumerate().skip(1).take(through) {
        if !d.is_one() {
            weight *= d;
        }
        if !c.is_zero() {
            terms.push((j, c.numerator().mul(&weight.div_exact(c.denominator()))));
        }
    }
    for k in 1..=through {
        let mut s = Int::ZERO;
        for (j, a) in &terms {
            if *j >= k {
                if *j == k {
                    s -= a.mul_u64(k as u64);
                }
                break;
            }
            s.submul(a, &sums[k - j]);
        }
        sums.push(s);
    }
    Ok(sums)
}

fn unscale(v: Vec<Int>, d: &Int) -> Vec<Q> {
    if d.is_one() {
        return v.into_iter().map(Q::from_integer).collect();
    }
    let mut weight = Int::ONE;
    v.into_iter()
        .enumerate()
        .map(|(i, x)| {
            if i != 0 {
                weight *= d;
            }
            Q::new(x, weight.clone())
        })
        .collect()
}

fn combine(a: &Poly<Q>, b: &Poly<Q>, sum: bool) -> Result<Poly<Q>> {
    let m = a.degree().ok_or(Error::Domain)?;
    let n = b.degree().ok_or(Error::Domain)?;
    let degree = m.checked_mul(n).ok_or(Error::ResourceLimit)?;
    if degree == 0 {
        return Ok(Poly::constant(Q::ONE));
    }
    let (a, b) = (a.monic(), b.monic());
    let (da, db) = (root_scale(&a), root_scale(&b));
    let scale = if sum { da.lcm(&db) } else { da.mul(&db) };
    let mut x = power_sums(&a, if sum { &scale } else { &da }, degree)?;
    let y = power_sums(&b, if sum { &scale } else { &db }, degree)?;
    if sum {
        // Pascal rows give the binomial convolution of the two
        // sequences. Keep the original x entries until their last use.
        let mut row = vec![Int::ONE];
        let mut sums = Vec::with_capacity(degree + 1);
        sums.push(Int::from(degree as u64));
        for k in 1..=degree {
            for j in (1..k).rev() {
                row[j] = row[j].add(&row[j - 1]);
            }
            row.push(Int::ONE);
            let mut s = Int::ZERO;
            for j in 0..=k {
                if !x[j].is_zero() && !y[k - j].is_zero() {
                    s.addmul(&x[j].mul(&y[k - j]), &row[j]);
                }
            }
            sums.push(s);
        }
        x = sums;
    } else {
        // Sum (a_i b_j)^k = (sum a_i^k)(sum b_j^k).
        for (s, t) in x.iter_mut().zip(y) {
            *s *= &t;
        }
    }
    // Invert Newton's triangular recurrence. All divisions are
    // exact since the scaled roots are algebraic integers.
    let mut c = Vec::with_capacity(degree + 1);
    c.push(Int::ONE);
    for k in 1..=degree {
        let mut t = x[k].neg();
        for j in 1..k {
            if !c[j].is_zero() && !x[k - j].is_zero() {
                t.submul(&c[j], &x[k - j]);
            }
        }
        c.push(t.div_exact(&Int::from(k as u64)));
    }
    let mut c = unscale(c, &scale);
    c.reverse();
    Ok(Poly::new(c))
}
