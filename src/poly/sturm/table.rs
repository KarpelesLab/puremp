//! Cache disjoint real root intervals for repeated rounding.

use super::{
    Poly, Rational, SturmSequence, ip_primitive, rational_to_primitive_int, round_root, sign_at,
};
use crate::{Error, Float, Int, Result, RoundingMode};
use alloc::{vec, vec::Vec};

/// A squarefree integer polynomial and distinct real root intervals in
/// increasing order. Rounding at a different precision or direction
/// does not require isolating the roots again.
///
/// Use [`SturmSequence::real_root_table`] for arbitrary polynomials.
/// When all roots are expected to be real and simple, the specialized
/// constructors verify this using polynomial derivatives and exact signs.
///
/// ```
/// use puremp::{Int, Poly, RealRootTable, RoundingMode::*};
/// let p = Poly::new([-2, 0, 1].map(Int::from).to_vec());
/// let table = RealRootTable::from_real_rooted_integer(&p, 1)?;
/// assert_eq!(table.intervals().len(), 2);
/// let lo = table.real_root(1, 96, TowardNegative).unwrap();
/// assert_eq!(table.real_root(1, 96, TowardPositive), Some(lo.next_up()));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct RealRootTable {
    polynomial: Vec<Int>,
    intervals: Vec<(Rational, Rational)>,
}

impl SturmSequence {
    /// Cache one dyadic interval per distinct real root for repeated rounding.
    pub fn real_root_table(&self) -> RealRootTable {
        RealRootTable {
            polynomial: self.chain[0].clone(),
            intervals: self.isolate_dyadic(),
        }
    }
}

impl RealRootTable {
    /// Certifies that a nonzero polynomial has only simple real roots.
    /// Every interval split consumes one unit of `max_bisections`.
    /// Returns [`Error::Domain`] for zero or a failed sign check, and
    /// [`Error::ResourceLimit`] if the split budget runs out. A multiple
    /// or nonreal root can lead to either error.
    pub fn from_real_rooted(p: &Poly<Rational>, max_bisections: usize) -> Result<Self> {
        Self::verify(rational_to_primitive_int(p), max_bisections)
    }

    /// Integer version of [`Self::from_real_rooted`].
    pub fn from_real_rooted_integer(p: &Poly<Int>, max_bisections: usize) -> Result<Self> {
        Self::verify(ip_primitive(p.coeffs()), max_bisections)
    }

    fn verify(p: Vec<Int>, mut budget: usize) -> Result<Self> {
        let degree = p.len().checked_sub(1).ok_or(Error::Domain)?;
        if degree == 0 {
            return Ok(Self {
                polynomial: p,
                intervals: Vec::new(),
            });
        }

        // The signs of the derivatives at x are the signs of the
        // coefficients of P(x+t). For real-rooted P, Descartes' rule
        // applied to t and -t counts the roots greater than x exactly.
        // Use this only to propose a partition. The certificate below
        // needs no real-rootedness or squarefreeness assumption.
        let mut chain = Vec::with_capacity(degree + 1);
        chain.push(p);
        for i in 0..degree {
            let row = chain[i]
                .iter()
                .enumerate()
                .skip(1)
                .map(|(j, a)| a.mul_u64(j as u64))
                .collect();
            chain.push(row);
        }
        let bound = Rational::from_binary(Int::ONE, SturmSequence::bound_exponent(&chain[0]));
        let mut stack = vec![(bound.neg(), bound, degree, 0)];
        let half = Rational::power_of_two(-1);
        let mut intervals = Vec::with_capacity(degree);
        while let Some((lo, hi, left, right)) = stack.pop() {
            if left - right == 1 {
                // Either hi is a root or P changes sign in (lo,hi).
                // If lo itself is a root, use the sign just to its
                // right, checking that this excluded root is simple.
                // Degree-many disjoint witnesses prove completeness.
                let upper = sign_at(&chain[0], &hi);
                if upper != 0 {
                    let mut lower = sign_at(&chain[0], &lo);
                    if lower == 0 {
                        lower = sign_at(&chain[1], &lo);
                    }
                    if lower != -upper {
                        return Err(Error::Domain);
                    }
                }
                intervals.push((lo, hi));
                continue;
            }
            budget = budget.checked_sub(1).ok_or(Error::ResourceLimit)?;
            let mid = lo.add(&hi).mul(&half);
            let first = sign_at(&chain[0], &mid);
            let slope = sign_at(&chain[1], &mid);
            let center = super::changes(
                [first, slope]
                    .into_iter()
                    .chain(chain[2..].iter().map(|row| sign_at(row, &mid))),
            );
            if !(right..=left).contains(&center) || (first == 0 && slope == 0) {
                return Err(Error::Domain);
            }
            if center > right {
                stack.push((mid.clone(), hi, center, right));
            }
            if left > center {
                stack.push((lo, mid, left, center));
            }
        }
        debug_assert_eq!(intervals.len(), degree);
        Ok(Self {
            polynomial: chain.into_iter().next().unwrap(),
            intervals,
        })
    }

    /// Disjoint dyadic intervals `(lo, hi]` in increasing order.
    pub fn intervals(&self) -> &[(Rational, Rational)] {
        &self.intervals
    }

    /// Correctly round a root by zero-based index, or return `None`
    /// for an out-of-range index.
    pub fn real_root(&self, index: usize, precision: u64, mode: RoundingMode) -> Option<Float> {
        let (lo, hi) = self.intervals.get(index)?;
        Some(round_root(&self.polynomial, lo, hi, precision, mode))
    }

    /// Correctly round every distinct real root in increasing order.
    pub fn real_roots(&self, precision: u64, mode: RoundingMode) -> Vec<Float> {
        self.intervals
            .iter()
            .map(|(lo, hi)| round_root(&self.polynomial, lo, hi, precision, mode))
            .collect()
    }
}
