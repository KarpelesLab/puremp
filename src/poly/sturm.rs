//! Exact root queries using one squarefree Sturm chain.

use super::{Poly, int_poly_to_rational, ip_primitive, ip_sturm_chain, rational_to_primitive_int};
use crate::{Int, Rational};
use alloc::{vec, vec::Vec};

/// Reusable exact root counts and isolating intervals for a rational polynomial.
///
/// The chain stores integer coefficients. Repeated roots count once. For
/// the zero polynomial the counts and interval list are empty, matching
/// [`Poly::real_root_count`], and the all-roots test returns false.
///
/// ```
/// use puremp::{Int, Poly, Rational, SturmSequence};
/// let p = Poly::new([-2, 0, 1].map(Int::from).to_vec());
/// let sequence = SturmSequence::from_integer(&p);
/// assert_eq!(sequence.real_root_count(), 2);
/// assert_eq!(sequence.count_real_roots_in(&Rational::ZERO, &Rational::from(2)), 1);
/// assert!(sequence.has_all_roots_in(&Rational::from(-2), &Rational::from(2)));
/// ```
#[derive(Clone, Debug)]
pub struct SturmSequence {
    chain: Vec<Vec<Int>>,
    left: usize,
    right: usize,
}

impl SturmSequence {
    /// Builds the sequence once, clearing all coefficient denominators.
    pub fn new(p: &Poly<Rational>) -> Self {
        Self::build(rational_to_primitive_int(p))
    }

    /// Builds the sequence directly from integer coefficients.
    pub fn from_integer(p: &Poly<Int>) -> Self {
        Self::build(ip_primitive(p.coeffs()))
    }

    fn chain(p: Vec<Int>) -> Vec<Vec<Int>> {
        let derivative: Vec<_> = p
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, x)| x.mul_u64(i as u64))
            .collect();
        ip_sturm_chain(p, ip_primitive(&derivative))
    }

    fn build(p: Vec<Int>) -> Self {
        let mut chain = Self::chain(p);
        // The final nonzero remainder is the GCD up to scale. Usually
        // it is constant and the first pass already gave the chain we
        // need. Strip repeated factors before counting at endpoints.
        if chain.last().is_some_and(|g| g.len() > 1) {
            let gcd = int_poly_to_rational(chain.last().unwrap()).monic();
            let squarefree = int_poly_to_rational(&chain[0]).div_rem(&gcd).0;
            chain = Self::chain(rational_to_primitive_int(&squarefree));
        }
        // At ±∞ only the leading signs and degree parities matter.
        let right = changes(chain.iter().map(|p| p.last().map_or(0, Int::signum)));
        let left = changes(chain.iter().map(|p| {
            let s = p.last().map_or(0, Int::signum);
            if p.len().is_multiple_of(2) { -s } else { s }
        }));
        Self { chain, left, right }
    }

    /// Number of distinct complex roots, including the real ones.
    pub fn distinct_degree(&self) -> usize {
        self.chain[0].len().saturating_sub(1)
    }

    /// Total number of distinct real roots.
    pub fn real_root_count(&self) -> usize {
        self.left - self.right
    }

    /// Number of distinct real roots in `(lo, hi]`, or zero if `hi ≤ lo`.
    pub fn count_real_roots_in(&self, lo: &Rational, hi: &Rational) -> usize {
        if hi <= lo {
            return 0;
        }
        self.variations(lo) - self.variations(hi)
    }

    /// True if every complex root is real and belongs to the **closed**
    /// interval `[lo, hi]`. Returns false for a reversed interval or the
    /// zero polynomial. A nonzero constant has no roots and passes.
    pub fn has_all_roots_in(&self, lo: &Rational, hi: &Rational) -> bool {
        lo <= hi
            && !self.chain[0].is_empty()
            && self.distinct_degree() == self.real_root_count()
            && self.variations(hi) == self.right
            && self.variations(lo) + usize::from(self.sign_at(lo) == 0) == self.left
    }

    pub(crate) fn sign_at(&self, x: &Rational) -> i32 {
        sign_at(&self.chain[0], x)
    }

    pub(crate) fn variations(&self, x: &Rational) -> usize {
        changes(self.chain.iter().map(|p| sign_at(p, x)))
    }

    /// A power of two strictly above the Cauchy root bound
    /// `1 + max |a_i / a_d|`. Every bisection point will be dyadic.
    fn bound(&self) -> Rational {
        let p = &self.chain[0];
        let leading = p.last().unwrap().bit_len();
        let largest = p.iter().map(Int::bit_len).max().unwrap();
        Rational::from_integer(Int::ONE.mul_2k(u64::from(largest - leading) + 2))
    }

    /// Disjoint half-open intervals `(lo, hi]`, one per distinct real root
    /// in increasing order.
    pub fn isolate_real_roots(&self) -> Vec<(Rational, Rational)> {
        let n = self.real_root_count();
        if n == 0 {
            return Vec::new();
        }
        let b = self.bound();
        let mut stack = vec![(b.neg(), b, self.left, self.right)];
        let mut out = Vec::with_capacity(n);
        let half = Rational::power_of_two(-1);
        while let Some((lo, hi, left, right)) = stack.pop() {
            if left - right == 1 {
                out.push((lo, hi));
                continue;
            }
            let mid = lo.add(&hi).mul(&half);
            let center = self.variations(&mid);
            if center > right {
                stack.push((mid.clone(), hi, center, right));
            }
            if left > center {
                stack.push((lo, mid, left, center));
            }
        }
        out
    }
}

fn changes(signs: impl Iterator<Item = i32>) -> usize {
    let mut previous = 0;
    let mut count = 0;
    for sign in signs {
        if sign != 0 {
            count += usize::from(previous != 0 && previous != sign);
            previous = sign;
        }
    }
    count
}

// Homogeneous Horner evaluation. Multiplying by the positive denominator
// to the degree of p avoids rational reductions and preserves the sign.
fn sign_at(p: &[Int], x: &Rational) -> i32 {
    let Some((leading, rest)) = p.split_last() else {
        return 0;
    };
    if x.is_zero() {
        return p[0].signum();
    }
    let mut acc = leading.clone();
    let n = x.numerator();
    let d = x.denominator();
    if d.is_one() {
        for c in rest.iter().rev() {
            acc *= n;
            acc += c;
        }
    } else {
        let mut scale = Int::ONE;
        for c in rest.iter().rev() {
            scale *= d;
            acc *= n;
            acc.addmul(c, &scale);
        }
    }
    acc.signum()
}
