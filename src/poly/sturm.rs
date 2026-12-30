//! Exact root queries using one squarefree Sturm chain.

use super::{Poly, int_poly_to_rational, ip_primitive, ip_sturm_chain, rational_to_primitive_int};
use crate::{Int, Rational};
use alloc::{vec, vec::Vec};

#[cfg(feature = "float")]
mod table;
#[cfg(feature = "float")]
pub use table::RealRootTable;

// Preflight a rational coefficient row before copying or clearing denominators.
fn checked_shape(c: &[Rational]) -> crate::Result<(u64, u64)> {
    if c.len() > 129 {
        return Err(crate::Error::ResourceLimit);
    }
    let degree = c.iter().rposition(|x| !x.is_zero()).unwrap_or(0) as u64;
    let mut numerator = 0;
    let mut denominators = 0u64;
    for x in c {
        numerator = numerator.max(x.numerator().bit_len());
        if !x.denominator().is_one() {
            denominators += u64::from(x.denominator().bit_len());
        }
    }
    let height = u64::from(numerator) + denominators;
    check_storage(degree, height)?;
    Ok((degree, height))
}

fn check_storage(degree: u64, height: u64) -> crate::Result<()> {
    if degree > 128 || height > 16_384 || degree.max(1).pow(3) * (height + 16) > 1 << 27 {
        return Err(crate::Error::ResourceLimit);
    }
    Ok(())
}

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

    /// Builds a sequence from a bounded slice of ascending rational coefficients.
    /// Useful for bindings. At most 129 entries are accepted, including
    /// trailing zeros. Let d be the degree (at least one for budgeting)
    /// and h the largest numerator bit length plus the sum of nonunit
    /// denominator bit lengths. Requires h ≤ 16,384 and
    /// `d³(h + 16) ≤ 2²⁷`. This estimates subresultant chain storage
    /// before copying the input. [`Self::new`] has no such restrictions.
    pub fn checked_from_coefficients(c: &[Rational]) -> crate::Result<Self> {
        checked_shape(c)?;
        Ok(Self::new(&Poly::new(c.to_vec())))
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

    /// The monic squarefree part of the input, or zero for a zero input.
    /// Recovers it from the sequence without another polynomial GCD.
    pub fn squarefree_part(&self) -> Poly<Rational> {
        int_poly_to_rational(&self.chain[0]).monic()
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

    /// Number of distinct real roots less than or equal to `x`.
    pub fn count_real_roots_at_most(&self, x: &Rational) -> usize {
        self.left - self.variations(x)
    }

    /// Number of distinct real roots strictly greater than `x`.
    pub fn count_real_roots_greater_than(&self, x: &Rational) -> usize {
        self.variations(x) - self.right
    }

    /// Sum of the signs of `q` at the distinct roots in `(lo, hi]`.
    /// Each positive value contributes +1, each negative value −1 and
    /// each shared root zero. An empty or reversed interval gives zero.
    ///
    /// This is the Sturm–Tarski query. It works even if the two
    /// polynomials have common roots at either endpoint.
    ///
    /// ```
    /// use puremp::{Poly, Rational as Q, SturmSequence};
    /// let p = Poly::new(vec![Q::from(-2), Q::ZERO, Q::ONE]);
    /// let q = Poly::new(vec![Q::MINUS_ONE, Q::ONE]);
    /// let s = SturmSequence::new(&p);
    /// assert_eq!(s.tarski_query(&q, &Q::ZERO, &Q::from(2)), 1);
    /// assert_eq!(s.tarski_query(&q, &Q::from(-2), &Q::from(2)), 0);
    /// ```
    pub fn tarski_query(&self, q: &Poly<Rational>, lo: &Rational, hi: &Rational) -> isize {
        tarski_query(&self.chain[0], q, lo, hi)
    }

    /// Bounded [Sturm–Tarski query](Self::tarski_query) for bindings.
    /// The ascending coefficients of Q must pass the checks of
    /// [`Self::checked_from_coefficients`]. Let e and h denote its degree
    /// and estimated height. Constant Q only needs the ordinary root count.
    ///
    /// For a new remainder chain, let d and b be the degree and maximum
    /// coefficient bit length of the stored primitive squarefree P. Apply
    /// the same limits to d and the combined height b + h + e(b + 1).
    /// Failing either check gives [`crate::Error::ResourceLimit`].
    pub fn checked_tarski_query(
        &self,
        q: &[Rational],
        lo: &Rational,
        hi: &Rational,
    ) -> crate::Result<isize> {
        let (e, h) = checked_shape(q)?;
        let d = self.distinct_degree() as u64;
        if d == 0 || lo >= hi || h == 0 {
            return Ok(0);
        }
        if e == 0 {
            return Ok(q[0].signum() as isize * self.count_real_roots_in(lo, hi) as isize);
        }
        // Forming P′Q costs at most 14 extra bits for d,e ≤ 128,
        // covered by the 16-bit margin. Pseudo-reduction uses e steps,
        // each multiplying by a coefficient of P and subtracting.
        let b = u64::from(self.chain[0].iter().map(Int::bit_len).max().unwrap());
        check_storage(d, b + h + e * (b + 1))?;
        Ok(self.tarski_query(&Poly::new(q.to_vec()), lo, hi))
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

    // Preserve the exact initial bound and hence every endpoint
    // returned by Poly::isolate_real_roots before chain caching.
    fn bound(&self) -> Rational {
        let (leading, rest) = self.chain[0].split_last().unwrap();
        let largest = rest.iter().map(Int::abs).max().unwrap();
        let d = leading.abs();
        Rational::new(largest.add(&d), d)
    }

    // At B = 2^(1+e), if every |a_i/a_d| < 2^((d-i)e),
    // the nonleading terms sum to less than |a_d| B^d by
    // the geometric series. This Fujiwara bound keeps large
    // low-degree coefficients from dominating the initial width.
    #[cfg(feature = "float")]
    pub(crate) fn dyadic_bound_exponent(&self) -> i64 {
        Self::bound_exponent(&self.chain[0])
    }

    #[cfg(feature = "float")]
    fn bound_exponent(p: &[Int]) -> i64 {
        let (leading, rest) = p.split_last().unwrap();
        let e = rest
            .iter()
            .rev()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(j, c)| {
                let bits = i64::from(c.bit_len()) - i64::from(leading.bit_len()) + 1;
                -(-bits).div_euclid(j as i64 + 1)
            })
            .max()
            .unwrap_or(0);
        e + 1
    }

    #[cfg(feature = "float")]
    fn dyadic_bound(&self) -> Rational {
        Rational::from_binary(Int::ONE, self.dyadic_bound_exponent())
    }

    #[cfg(feature = "algebraic")]
    pub(crate) fn integer_coefficients(&self) -> &[Int] {
        &self.chain[0]
    }

    #[cfg(feature = "float")]
    pub(crate) fn isolate_dyadic_index(&self, index: usize) -> Option<(Rational, Rational)> {
        (index < self.real_root_count())
            .then(|| self.isolate_index_from(index, self.dyadic_bound()))
    }

    #[cfg(feature = "float")]
    pub(crate) fn isolate_dyadic(&self) -> Vec<(Rational, Rational)> {
        if self.real_root_count() == 0 {
            return Vec::new();
        }
        self.isolate_from(self.dyadic_bound())
    }

    /// A half-open interval `(lo, hi]` isolating the distinct real root
    /// at zero-based index `index` in increasing order. Returns `None`
    /// for an out-of-range index. Follows only the requested branch.
    pub fn isolate_real_root(&self, index: usize) -> Option<(Rational, Rational)> {
        if index >= self.real_root_count() {
            return None;
        }
        Some(self.isolate_index_from(index, self.bound()))
    }

    fn isolate_index_from(&self, index: usize, mut hi: Rational) -> (Rational, Rational) {
        let mut lo = hi.neg();
        let (mut left, mut right) = (self.left, self.right);
        let half = Rational::power_of_two(-1);
        while left - right > 1 {
            let mid = lo.add(&hi).mul(&half);
            let center = self.variations(&mid);
            // left_at_infinity - center counts all roots ≤ mid.
            if index < self.left - center {
                hi = mid;
                right = center;
            } else {
                lo = mid;
                left = center;
            }
        }
        (lo, hi)
    }

    /// Disjoint half-open intervals `(lo, hi]`, one per distinct real root
    /// in increasing order.
    pub fn isolate_real_roots(&self) -> Vec<(Rational, Rational)> {
        let n = self.real_root_count();
        if n == 0 {
            return Vec::new();
        }
        self.isolate_from(self.bound())
    }

    fn isolate_from(&self, b: Rational) -> Vec<(Rational, Rational)> {
        let n = self.real_root_count();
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

// The Cauchy index of (P′Q mod P)/P counts the signs of Q at the
// simple real roots of P. Use positive multiples throughout so the
// subresultant sequence has exactly the signed-remainder variations.
pub(crate) fn tarski_query(p: &[Int], q: &Poly<Rational>, lo: &Rational, hi: &Rational) -> isize {
    if p.len() <= 1 || q.is_zero() || lo >= hi {
        return 0;
    }
    let mut p = Poly::new(p.to_vec());
    if p.coeffs().last().unwrap().is_negative() {
        p = p.neg();
    }
    let q = Poly::new(rational_to_primitive_int(q));
    let product = p.derivative().mul(&q);
    let r = super::ip_prem(product.coeffs(), p.coeffs());
    if r.is_empty() {
        return 0;
    }
    let chain = ip_sturm_chain(p.into_coeffs(), ip_primitive(&r));
    let variations = |x: &Rational| {
        // Both endpoint values must be right limits: a negative
        // weight at a root contributes a variation on its right.
        // At a shared root the entire sequence may vanish.
        let root = sign_at(&chain[0], x) == 0;
        changes(chain.iter().map(|c| {
            let mut s = sign_at(c, x);
            if root && s == 0 {
                let mut h = Poly::new(c.clone());
                while s == 0 {
                    h = h.derivative();
                    s = sign_at(h.coeffs(), x);
                }
            }
            s
        })) as isize
    };
    variations(lo) - variations(hi)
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

// For short evaluations exact homogeneous Horner is cheaper. Limit
// the degree here too so that exponent * degree fits in an i64.
fn use_scaled(p: &[Int], n: &Int) -> bool {
    (8..=1 << 26).contains(&p.len()) && n.bit_len() >= 128
}

// Evaluate a power-of-two multiple of P(n 2^e), optionally with the
// derivative in the normalized variable z = n/2^b, b = bit_length(n).
// Keep only b + extra + 64 significant bits of the largest coefficient of
// P(2^(e+b) z). Since |z| < 1, each coefficient truncation and each
// product truncation contributes less than one unit to the final
// absolute error. Thus |error| < 2 * p.len() for the value. The
// derivative is used only for prediction and needs no error bound.
fn scaled_horner(p: &[Int], n: &Int, e: i64, extra: u64) -> (Int, Int) {
    let b = i64::from(n.bit_len());
    let exp = e + b;
    let top = p
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| i64::from(c.bit_len()) + i as i64 * exp)
        .max()
        .unwrap_or(0);
    let mut scale = b + extra as i64 + 64 - top + (p.len() as i64 - 1) * exp;
    let mut v = Int::ZERO;
    let mut derivative = Int::ZERO;
    for c in p.iter().rev() {
        if extra != 0 {
            derivative = derivative.mul(n).div_2k_trunc(b as u64);
            derivative += &v;
        }
        v = v.mul(n).div_2k_trunc(b as u64);
        if !c.is_zero() {
            if scale >= 0 {
                v += c.mul_2k(scale as u64);
            } else if -scale < i64::from(c.bit_len()) {
                v += c.div_2k_trunc((-scale) as u64);
            }
        }
        scale -= exp;
    }
    (v, derivative)
}

// Homogeneous Horner evaluation. Multiplying by the positive denominator
// to the degree of p avoids rational reductions and preserves the sign.
pub(crate) fn sign_at(p: &[Int], x: &Rational) -> i32 {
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
    } else if let Some(shift) = d.is_power_of_two() {
        if use_scaled(p, n) {
            let (v, _) = scaled_horner(p, n, -i64::from(shift), 0);
            // If the bound cannot decide the sign, evaluate exactly.
            if v.bit_len() >= p.len().ilog2() + 3 {
                return v.signum();
            }
        }
        let mut bits = 0;
        for c in rest.iter().rev() {
            acc *= n;
            bits += u64::from(shift);
            if !c.is_zero() {
                acc += c.mul_2k(bits);
            }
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

#[cfg(feature = "float")]
impl SturmSequence {
    /// Correctly rounds just the distinct real root at zero-based
    /// `index` in increasing order, or returns `None` outside that range.
    pub fn real_root(
        &self,
        index: usize,
        precision: u64,
        mode: crate::RoundingMode,
    ) -> Option<crate::Float> {
        let (lo, hi) = self.isolate_dyadic_index(index)?;
        Some(round_root(&self.chain[0], &lo, &hi, precision, mode))
    }

    /// Rounds every distinct real root in ascending order. Roots that
    /// round to the same float still have separate entries.
    pub fn real_roots(&self, precision: u64, mode: crate::RoundingMode) -> Vec<crate::Float> {
        self.isolate_dyadic()
            .into_iter()
            .map(|(lo, hi)| round_root(&self.chain[0], &lo, &hi, precision, mode))
            .collect()
    }
}

// Starting at the midpoint of a short prefix, use dyadic Newton
// steps to predict the signed grid index. This can fail for a flat
// derivative or a cluster. Only the exact sign checks below can
// accept the prediction.
#[cfg(feature = "float")]
fn predict(p: &[Int], prefix: &Int, mut e: i64, remaining: u64) -> Option<Int> {
    let sign = prefix.signum();
    let mut n = prefix.mul_u64(2).add(&Int::from(sign));
    e -= 1;
    // Finish with three guard bits so ordinary truncations leave us
    // at most one grid point away, even for near ties.
    let mut left = remaining + 2;
    let mut step = 6;
    let (leading, rest) = p.split_last()?;
    while left != 0 {
        let k = step.min(left);
        let correction = if use_scaled(p, &n) {
            let (v, derivative) = scaled_horner(p, &n, e, k);
            // One unit in the normalized variable is 2^(b+k) new
            // grid steps. This correction is only an estimate.
            v.mul_2k(u64::from(n.bit_len()) + k).div_rem(&derivative)?.0
        } else {
            let up = e.max(0) as u64;
            let down = (-e).max(0) as u64;
            let x = n.mul_2k(up);
            let mut v = leading.clone();
            let mut derivative = Int::ZERO;
            let mut bits = 0;
            // Homogeneous Horner at x / D, D = 2^down. At degree d,
            // v = D^d P(x/D) and derivative = D^(d-1) P'(x/D).
            for c in rest.iter().rev() {
                derivative *= &x;
                derivative += &v;
                v *= &x;
                bits += down;
                if !c.is_zero() {
                    v += c.mul_2k(bits);
                }
            }
            if derivative.is_zero() {
                return None;
            }
            // Change the grid spacing from 2^e to 2^(e-k). In these
            // units the Newton correction is v * 2^(k-up) / derivative.
            v.mul_2k(k.saturating_sub(up))
                .div_rem_trunc(&derivative.mul_2k(up.saturating_sub(k)))
                .0
        };
        let next = n.mul_2k(k).sub(&correction);
        // Allow convergence to a power of two from the other side.
        let expected = u64::from(prefix.bit_len()) + 1 + (remaining + 2 - left) + k;
        if next.signum() != sign || u64::from(next.bit_len()).abs_diff(expected) > 1 {
            return None;
        }
        n = next;
        e -= k as i64;
        left -= k;
        step *= 2;
    }
    Some(n.div_2k_trunc(3))
}

#[cfg(feature = "roots")]
impl SturmSequence {
    // Try to jump several steps of the certified solver's *absolute*
    // bisection grid. The endpoints of the current cell are consecutive
    // multiples of 2^e. The same prediction as for relative rounding
    // works once we know a short, nonzero significand prefix.
    pub(crate) fn refine_grid(
        &self,
        lo: &Rational,
        hi: &Rational,
        upper: i32,
        e: i64,
        steps: u64,
    ) -> Option<(Rational, Rational, u64)> {
        let endpoint = if lo.is_positive() {
            lo
        } else if hi.is_negative() {
            hi
        } else {
            return None;
        };
        let shift = -e - i64::from(endpoint.denominator().trailing_zeros());
        let prefix = endpoint.numerator().mul_2k(u64::try_from(shift).ok()?);
        if prefix.bit_len() < 9 {
            return None;
        }
        // Grow progressively, so an easy dyadic root at shallow
        // depth does not trigger a huge allocation for a large target.
        let steps = steps.min(512.max(4 * u64::from(prefix.bit_len())));
        let n = predict(&self.chain[0], &prefix, e, steps)?;
        let grid = e - steps as i64;
        let at = |m: &Int| {
            let x = Rational::from_binary(m.clone(), grid);
            if x < *lo || x > *hi {
                return None;
            }
            // lo can itself be a different, excluded root.
            let sign = if x == *lo { -upper } else { self.sign_at(&x) };
            Some((x, sign))
        };
        // If the grid hits a dyadic root, its index has one trailing
        // zero for each unnecessary bisection. It is strictly inside
        // the old cell, so this count is less than steps.
        let hit = |m: &Int, x: Rational| (x.clone(), x, steps - u64::from(m.trailing_zeros()));
        let (x, a) = at(&n)?;
        if a == 0 {
            return Some(hit(&n, x));
        }
        let next = if a == upper {
            n.sub(&Int::ONE)
        } else {
            n.add(&Int::ONE)
        };
        let (y, b) = at(&next)?;
        if b == 0 {
            return Some(hit(&next, y));
        }
        if a == b {
            return None;
        }
        Some(if a == upper {
            (y, x, steps)
        } else {
            (x, y, steps)
        })
    }
}

// The squarefree polynomial p has one root x in (lo, hi]. A fixed
// bisection depth relative to the original interval cannot guarantee
// relative accuracy, or decide ties. Search the exponent first, then
// test exactly the grid points that can be rounding boundaries.
#[cfg(feature = "float")]
pub(crate) fn round_root(
    p: &[Int],
    lo: &Rational,
    hi: &Rational,
    precision: u64,
    mode: crate::RoundingMode,
) -> crate::Float {
    use crate::Float;
    use core::cmp::Ordering::{Equal, Greater, Less};

    let finish = |x: &Rational| Float::from_rational(x, precision, mode);
    let upper = sign_at(p, hi);
    if upper == 0 || lo == hi {
        return finish(hi);
    }
    if let [a, b] = p {
        return finish(&Rational::new(a.neg(), b.clone()));
    }
    // A simple root changes the sign once. A root at lo is excluded.
    let compare = |q: &Rational| {
        if q <= lo {
            Greater
        } else if q >= hi {
            Less
        } else {
            match sign_at(p, q) {
                0 => Equal,
                s if s == upper => Less,
                _ => Greater,
            }
        }
    };
    let sign = match compare(&Rational::ZERO) {
        Equal => return Float::zero(precision),
        Greater => Int::ONE,
        Less => Int::MINUS_ONE,
    };
    let compare_abs = |q: &Rational| {
        let order = compare(q);
        if sign.is_negative() {
            order.reverse()
        } else {
            order
        }
    };

    // Cauchy bounds for p and its reversal (after removing zero
    // roots) give 2^(-bound) < |x| < 2^bound.
    let bound = i64::from(p.iter().map(Int::bit_len).max().unwrap()) + 1;
    let (mut e, mut high) = (-bound, bound);
    while high - e > 1 {
        let middle = e + (high - e) / 2;
        let q = Rational::from_binary(sign.clone(), middle);
        match compare_abs(&q) {
            Equal => return finish(&q),
            Greater => e = middle,
            Less => high = middle,
        }
    }
    // In this binade every directed boundary is a p-bit value.
    // Nearest adds the p+1 bit midpoints. Once those points have
    // been tested, rounding is constant on the open interval.
    let mut m = sign.clone();
    let steps = precision.max(1) - 1 + u64::from(mode == crate::RoundingMode::Nearest);
    let mut retry = 8;
    for i in 0..steps {
        let attempt = i == retry && steps - i >= 40;
        if attempt {
            retry *= 4;
        }
        if attempt && let Some(n) = predict(p, &m, e, steps - i) {
            let grid = e - (steps - i) as i64;
            let a = Rational::from_binary(n.clone(), grid);
            let first = compare_abs(&a);
            let neighbor = match first {
                Equal => return finish(&a),
                Greater => n.add(&sign),
                Less => n.sub(&sign),
            };
            let b = Rational::from_binary(neighbor.clone(), grid);
            let second = compare_abs(&b);
            if second == Equal {
                return finish(&b);
            }
            if first != second {
                return Float::from_int_exp(&n.add(&neighbor), grid - 1, precision, mode);
            }
            // A missed prediction leaves the known prefix untouched.
        }
        e -= 1;
        m = m.mul_u64(2);
        let trial = m.add(&sign);
        let q = Rational::from_binary(trial.clone(), e);
        match compare_abs(&q) {
            Equal => return finish(&q),
            Greater => m = trial,
            Less => {}
        }
    }
    Float::from_int_exp(&m.mul_u64(2).add(&sign), e - 1, precision, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dyadic_signs_match_full_horner_including_cancellation() {
        // P(x) = (l*x - h) * (1 + x^2 + ... + x^16) + delta.
        // At h/l the sign must be that of delta even if every
        // retained bit of the larger terms has cancelled.
        for bits in [128, 191, 256, 513, 1024] {
            let h = Int::ONE.mul_2k(bits).sub(&Int::from(3));
            for h in [h.clone(), h.neg()] {
                for d in [bits - 40, bits, bits + 40] {
                    let l = Int::ONE.mul_2k(d);
                    let x = Rational::new(h.clone(), l.clone());
                    let mut p = (0..9)
                        .flat_map(|_| [h.neg(), l.clone()])
                        .collect::<Vec<_>>();
                    for delta in [-1, 0, 1] {
                        p[0] = h.neg().add(&Int::from(delta));
                        assert_eq!(sign_at(&p, &x), delta);
                    }
                }
            }
        }
    }
}
