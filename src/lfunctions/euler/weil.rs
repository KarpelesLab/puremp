//! Real Weil polynomials and exact local purity tests.

use super::EulerFactor;
use crate::{Error, Int, Limits, Poly, Rational, Result, SturmSequence};
use alloc::vec;

// Bound the number and width of coefficients before expanding the
// triangular substitution. Each row contributes at most one factor
// of q and a doubling from adding terms.
fn budget(c: &[Int], d: usize, q: &Int) -> Result<()> {
    if !q.is_positive() {
        return Err(Error::Domain);
    }
    if d > 1024 {
        return Err(Error::ResourceLimit);
    }
    let height = c.iter().map(Int::bit_len).max().unwrap_or(0);
    let bits = u64::from(height) + d as u64 * (u64::from(q.bit_len()) + 1);
    if bits * (d + 1) as u64 > 1 << 27 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

impl EulerFactor {
    /// Returns the unique monic H satisfying
    /// `P(X) = X^m H(1/X + qX)` for this degree-2m denominator.
    /// Requires positive q and the reciprocal coefficient relations.
    /// This is an algebraic change of variables. Use [`Self::is_pure`]
    /// to check the absolute values as well.
    pub fn real_weil_polynomial(&self, q: &Int) -> Result<Poly<Int>> {
        if !self.degree().is_multiple_of(2) {
            return Err(Error::Domain);
        }
        let c = self.polynomial.coeffs();
        budget(c, self.degree(), q)?;
        recover(c, q).ok_or(Error::Domain)
    }

    /// Constructs the denominator `X^m H(1/X + qX)` from a monic
    /// degree-m polynomial H and a positive integer q. Each root t
    /// contributes a pair of parameters with sum t and product q.
    pub fn from_real_weil_polynomial(h: &Poly<Int>, q: &Int) -> Result<Self> {
        if h.leading() != Some(&Int::ONE) {
            return Err(Error::Domain);
        }
        let m = h.coeffs().len() - 1;
        budget(h.coeffs(), m.saturating_mul(2), q)?;
        // Horner evaluation of X^m H(X^(-1) + qX) through degree m.
        // Higher terms follow by reciprocity P_{m+j} = q^j P_{m-j}.
        let mut out = vec![Int::ZERO; 2 * m + 1];
        out[0] = Int::ONE;
        for i in 1..=m {
            for j in (2..=m.min(2 * i)).rev() {
                let (left, right) = out.split_at_mut(j);
                right[0].addmul(q, &left[j - 2]);
            }
            out[i] += &h.coeffs()[m - i];
        }
        let mut power = Int::ONE;
        for j in 1..=m {
            power = power.mul(q);
            out[m + j] = out[m - j].mul(&power);
        }
        EulerFactor::new(out)
    }

    /// Tests whether **every** nonzero parameter α satisfies `|α|² = q`.
    /// Uses integer arithmetic and Sturm counts. The empty factor passes.
    /// Requires positive q. Large inputs can give [`Error::ResourceLimit`].
    ///
    /// This checks one supplied local polynomial. It makes no inference
    /// about other primes or about zeros of a global L-function.
    pub fn is_pure(&self, q: &Int) -> Result<bool> {
        if !q.is_positive() {
            return Err(Error::Domain);
        }
        let d = self.degree();
        if d == 0 {
            return Ok(true);
        }
        // If P(X)=Q(X^r), every parameter of Q gives r parameters of
        // P with equal modulus. Work at the smaller degree.
        let r = self.support_step();
        if r > 1 {
            let power = Limits::new(0, 1 << 22, 0).pow(q, r as u64)?;
            return self.deflate(r)?.is_pure(&power);
        }
        let c = self.polynomial.coeffs();
        budget(c, d, q)?;
        if d == 1 {
            return Ok(c[1].square() == *q);
        }
        if d == 2 {
            // Support step one excludes the opposite real pair ±√q.
            return Ok(c[2] == *q && c[1].square() <= q.mul_u64(4));
        }
        if d > 128 {
            return Err(Error::ResourceLimit);
        }
        // Squaring sends both real endpoints to +q. It turns a pair
        // α,conj(α) into a pair with product q². If d is odd, remove
        // one obligatory real parameter before forming the trace polynomial.
        let mut squared = self.square_parameters()?.polynomial.into_coeffs();
        if d % 2 == 1 {
            for i in 1..=d {
                let (lo, hi) = squared.split_at_mut(i);
                hi[0].addmul(q, &lo[i - 1]);
            }
            if !squared.pop().unwrap().is_zero() {
                return Ok(false);
            }
        }
        let Some(h) = recover(&squared, &q.square()) else {
            return Ok(false);
        };
        // A subresultant chain has O(m²) coefficients of bit size
        // O(m · (height + log m)). Limit its working set separately.
        let m = (d / 2) as u64;
        let height = h.coeffs().iter().map(Int::bit_len).max().unwrap();
        if m.pow(3) * (u64::from(height) + 16) > 1 << 27 {
            return Err(Error::ResourceLimit);
        }
        let radius = Rational::from(q.mul_u64(2));
        Ok(SturmSequence::from_integer(&h).has_all_roots_in(&radius.neg(), &radius))
    }
}

// For T=1/X+qX, G_j(T)=X^(-j)+(qX)^j satisfies
// G_0=2, G_1=T and G_{j+1}=T G_j − q G_{j−1}.
fn recover(c: &[Int], q: &Int) -> Option<Poly<Int>> {
    let m = c.len() / 2;
    let mut h = vec![Int::ZERO; m + 1];
    h[0] = c[m].clone();
    let mut previous = vec![Int::from(2)];
    let mut current = vec![Int::ZERO, Int::ONE];
    let mut power = Int::ONE;
    for j in 1..=m {
        power *= q;
        let weight = &c[m - j];
        if weight.mul(&power) != c[m + j] {
            return None;
        }
        for (a, b) in h.iter_mut().zip(&current) {
            a.addmul(weight, b);
        }
        if j != m {
            let mut next = vec![Int::ZERO; j + 2];
            next[1..].clone_from_slice(&current);
            for (a, b) in next.iter_mut().zip(&previous) {
                a.submul(q, b);
            }
            previous = current;
            current = next;
        }
    }
    Some(Poly::new(h))
}
