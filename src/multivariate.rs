//! Sparse multivariate polynomials and reduced Gröbner bases.
//!
//! An exponent vector `[i, j, k]` represents `xⁱ yʲ zᵏ`. Variable zero
//! has highest priority. All polynomials in an operation must have the same
//! positive number of variables and use the same coefficient ring. Exponents
//! are checked for overflow. Division and [`groebner_basis`] require an
//! exact field, such as [`crate::Rational`] or [`crate::ModInt`] modulo a prime.
//!
//! ```
//! use puremp::{MultiPoly, MonomialOrder::Lex, Rational, groebner_basis};
//! let x = MultiPoly::variable(2, 0, &Rational::ONE);
//! let y = MultiPoly::variable(2, 1, &Rational::ONE);
//! let one = MultiPoly::constant(2, Rational::ONE);
//! // xy = 1 and x = y imply y² = 1.
//! let g = groebner_basis(&[x.mul(&y).sub(&one), x.sub(&y)], Lex);
//! assert!(y.pow(2).sub(&one).normal_form(&g, Lex).is_zero());
//! assert!(!y.sub(&one).normal_form(&g, Lex).is_zero());
//! ```

use alloc::{collections::BTreeMap, vec, vec::Vec};
use core::cmp::Ordering;

use crate::sparse::{accumulate, combine, power, times_nat};
use crate::{Field, Ring, SparsePoly};

/// Order used for leading terms, polynomial division and Gröbner bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MonomialOrder {
    /// Lexicographic, comparing the first differing exponent.
    #[default]
    Lex,
    /// Graded lexicographic, comparing total degree before lexicographic order.
    GrLex,
    /// Graded reverse lexicographic. For equal degrees, a smaller exponent
    /// in the last differing coordinate means a larger monomial.
    GrevLex,
}

fn degree(powers: &[usize]) -> u128 {
    powers.iter().map(|&e| e as u128).sum()
}

impl MonomialOrder {
    /// Compares exponent vectors of equal length.
    pub fn compare(self, a: &[usize], b: &[usize]) -> Ordering {
        assert_eq!(a.len(), b.len(), "monomial dimension mismatch");
        match self {
            Self::Lex => a.cmp(b),
            Self::GrLex => degree(a).cmp(&degree(b)).then_with(|| a.cmp(b)),
            Self::GrevLex => degree(a)
                .cmp(&degree(b))
                .then_with(|| b.iter().rev().cmp(a.iter().rev())),
        }
    }
}

fn divides(a: &[usize], b: &[usize]) -> bool {
    a.iter().zip(b).all(|(i, j)| i <= j)
}

fn product(a: &[usize], b: &[usize]) -> Vec<usize> {
    a.iter()
        .zip(b)
        .map(|(i, j)| i.checked_add(*j).expect("MultiPoly: exponent overflow"))
        .collect()
}

/// A sparse polynomial in a fixed number of variables. Zero coefficients
/// are absent, so equality is independent of term order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MultiPoly<T> {
    nvars: usize,
    terms: BTreeMap<Vec<usize>, T>,
}

impl<T: Ring> MultiPoly<T> {
    /// Builds a polynomial from `(exponents, coefficient)` pairs. Equal
    /// monomials are added. Panics for zero variables or a length mismatch.
    pub fn new<E: Into<Vec<usize>>>(nvars: usize, terms: impl IntoIterator<Item = (E, T)>) -> Self {
        let mut out = Self::zero(nvars);
        for (exp, c) in terms {
            let exp = exp.into();
            assert_eq!(nvars, exp.len(), "MultiPoly: exponent count mismatch");
            accumulate(&mut out.terms, exp, c);
        }
        out
    }

    /// Zero polynomial in `nvars > 0` variables.
    pub fn zero(nvars: usize) -> Self {
        assert!(nvars > 0, "MultiPoly: expected at least one variable");
        Self {
            nvars,
            terms: BTreeMap::new(),
        }
    }

    /// Constant polynomial in `nvars` variables.
    pub fn constant(nvars: usize, c: T) -> Self {
        Self::new(nvars, [(vec![0; nvars], c)])
    }

    /// The variable at zero-based `index`, taking the coefficient one from
    /// `sample`. Panics if the index is out of bounds.
    pub fn variable(nvars: usize, index: usize, sample: &T) -> Self {
        let mut exponents = vec![0; nvars];
        exponents[index] = 1;
        Self::new(nvars, [(exponents, sample.one())])
    }

    /// Embeds a univariate sparse polynomial as a polynomial in variable
    /// `index` of `nvars`. Panics if the index is out of bounds.
    pub fn from_univariate(poly: &SparsePoly<T>, nvars: usize, index: usize) -> Self {
        assert!(index < nvars, "MultiPoly: variable index out of bounds");
        Self::new(
            nvars,
            poly.terms().map(|(i, c)| {
                let mut exponents = vec![0; nvars];
                exponents[index] = i;
                (exponents, c.clone())
            }),
        )
    }

    /// Extracts a polynomial in variable `index` alone. Returns `None`
    /// for a bad index or if any other variable occurs.
    pub fn to_univariate(&self, index: usize) -> Option<SparsePoly<T>> {
        if index >= self.nvars
            || self
                .terms
                .keys()
                .any(|e| e.iter().enumerate().any(|(i, &n)| i != index && n != 0))
        {
            return None;
        }
        Some(SparsePoly::new(
            self.terms.iter().map(|(e, c)| (e[index], c.clone())),
        ))
    }

    /// Number of variables, counting even those absent from the terms.
    pub fn nvars(&self) -> usize {
        self.nvars
    }

    /// Nonzero terms in increasing lexicographic order.
    pub fn terms(&self) -> impl DoubleEndedIterator<Item = (&[usize], &T)> {
        self.terms.iter().map(|(e, c)| (e.as_slice(), c))
    }

    /// Number of nonzero terms.
    pub fn nnz(&self) -> usize {
        self.terms.len()
    }

    /// Whether this polynomial is zero.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Maximum total degree, or `None` for zero. The wide count permits
    /// several exponents close to `usize::MAX`.
    pub fn total_degree(&self) -> Option<u128> {
        self.terms.keys().map(|e| degree(e)).max()
    }

    /// Coefficient of a monomial, or `None` if absent.
    pub fn coeff(&self, exponents: &[usize]) -> Option<&T> {
        self.terms.get(exponents)
    }

    /// Leading exponent vector and coefficient, or `None` for zero.
    pub fn leading_term(&self, order: MonomialOrder) -> Option<(&[usize], &T)> {
        if order == MonomialOrder::Lex {
            self.terms().next_back()
        } else {
            self.terms().max_by(|(a, _), (b, _)| order.compare(a, b))
        }
    }

    fn check_vars(&self, rhs: &Self) {
        assert_eq!(self.nvars, rhs.nvars, "MultiPoly: variable count mismatch");
    }

    /// Sum.
    pub fn add(&self, rhs: &Self) -> Self {
        self.check_vars(rhs);
        Self {
            nvars: self.nvars,
            terms: combine(&self.terms, &rhs.terms, false),
        }
    }

    /// Difference.
    pub fn sub(&self, rhs: &Self) -> Self {
        self.check_vars(rhs);
        Self {
            nvars: self.nvars,
            terms: combine(&self.terms, &rhs.terms, true),
        }
    }

    /// Adds `coefficient · x^shift · rhs` directly into this polynomial.
    fn add_multiple(&mut self, rhs: &Self, shift: &[usize], coefficient: &T) {
        for (exp, c) in rhs.terms() {
            accumulate(
                &mut self.terms,
                product(exp, shift),
                coefficient.clone() * c.clone(),
            );
        }
    }

    /// Product.
    pub fn mul(&self, rhs: &Self) -> Self {
        self.check_vars(rhs);
        let mut out = Self::zero(self.nvars);
        for (exp, c) in self.terms() {
            out.add_multiple(rhs, exp, c);
        }
        out
    }

    /// Scalar multiplication.
    pub fn scalar_mul(&self, c: &T) -> Self {
        Self::new(
            self.nvars,
            self.terms
                .iter()
                .map(|(e, v)| (e.clone(), v.clone() * c.clone())),
        )
    }

    /// Nonnegative integer power by squaring. Panics for `0^0` because the
    /// zero polynomial carries no sample from which to obtain one.
    pub fn pow(&self, mut n: usize) -> Self {
        let Some(c) = self.terms.values().next() else {
            assert!(
                n != 0,
                "MultiPoly: cannot derive one for the zero polynomial"
            );
            return self.clone();
        };
        let mut base = self.clone();
        let mut out = Self::constant(self.nvars, c.one());
        while n > 0 {
            if n & 1 != 0 {
                out = out.mul(&base);
            }
            n >>= 1;
            if n > 0 {
                base = base.mul(&base);
            }
        }
        out
    }

    /// Evaluates at the given point, one coordinate per variable.
    pub fn eval(&self, point: &[T]) -> T {
        assert_eq!(
            point.len(),
            self.nvars,
            "MultiPoly: wrong number of coordinates"
        );
        let mut out = point[0].zero();
        for (exp, c) in self.terms() {
            let mut term = c.clone();
            for (&n, x) in exp.iter().zip(point) {
                if n > 0 {
                    term = term * power(x, n);
                }
            }
            out = out + term;
        }
        out
    }

    /// Partial derivative with respect to variable `index`. Panics for
    /// an invalid index.
    pub fn derivative(&self, index: usize) -> Self {
        assert!(
            index < self.nvars,
            "MultiPoly: variable index out of bounds"
        );
        Self::new(
            self.nvars,
            self.terms.iter().filter_map(|(exp, c)| {
                let n = exp[index];
                if n == 0 {
                    return None;
                }
                let mut e = exp.clone();
                e[index] -= 1;
                Some((e, times_nat(c, n)))
            }),
        )
    }
}

impl<T: Field> MultiPoly<T> {
    fn monic(&self, order: MonomialOrder) -> Self {
        let (_, c) = self.leading_term(order).expect("nonzero polynomial");
        self.scalar_mul(&c.inv().expect("noninvertible leading coefficient"))
    }

    /// Division by an ordered list over an exact field. Returns `(q,r)`
    /// with `self = sum(q[i] * divisors[i]) + r`. No term of `r` is
    /// divisible by a leading monomial of the divisors. The first applicable
    /// divisor wins. Panics on a zero divisor or an inexact coefficient type.
    pub fn div_rem(&self, divisors: &[Self], order: MonomialOrder) -> (Vec<Self>, Self) {
        let mut quotients = vec![Self::zero(self.nvars); divisors.len()];
        let remainder = self.reduce(divisors.iter(), order, Some(&mut quotients));
        (quotients, remainder)
    }

    /// Remainder as in [`Self::div_rem`], without constructing the quotients.
    /// For a Gröbner basis it vanishes exactly on the generated ideal.
    pub fn normal_form(&self, divisors: &[Self], order: MonomialOrder) -> Self {
        self.reduce(divisors.iter(), order, None)
    }

    fn reduce<'a>(
        &self,
        divisors: impl Iterator<Item = &'a Self>,
        order: MonomialOrder,
        mut quotients: Option<&mut [Self]>,
    ) -> Self
    where
        T: 'a,
    {
        assert!(T::EXACT, "MultiPoly: reduction requires an exact field");
        let reducers: Vec<_> = divisors
            .map(|d| {
                self.check_vars(d);
                let (exp, c) = d.leading_term(order).expect("MultiPoly: division by zero");
                (d, exp, c.inv().expect("noninvertible leading coefficient"))
            })
            .collect();
        let mut pending = self.clone();
        let mut remainder = Self::zero(self.nvars);
        while let Some((exp, c)) = pending.leading_term(order) {
            if let Some((i, (d, lead, inv))) = reducers
                .iter()
                .enumerate()
                .find(|(_, (_, lead, _))| divides(lead, exp))
            {
                let shift: Vec<_> = exp.iter().zip(*lead).map(|(a, b)| a - b).collect();
                let factor = c.clone() * inv.clone();
                pending.add_multiple(d, &shift, &-factor.clone());
                if let Some(q) = quotients.as_deref_mut() {
                    q[i].terms.insert(shift, factor);
                }
            } else {
                let exp = exp.to_vec();
                let term = pending.terms.remove(&exp).expect("leading term");
                remainder.terms.insert(exp, term);
            }
        }
        remainder
    }

    /// S-polynomial of two nonzero polynomials in the same exact field.
    /// Shifts and scales their leading terms to their monic least common
    /// multiple and subtracts, cancelling the leading terms.
    pub fn s_polynomial(&self, rhs: &Self, order: MonomialOrder) -> Self {
        self.check_vars(rhs);
        assert!(T::EXACT, "MultiPoly: S-polynomials require an exact field");
        let (a, c) = self.leading_term(order).expect("zero S-polynomial operand");
        let (b, d) = rhs.leading_term(order).expect("zero S-polynomial operand");
        let left: Vec<_> = a.iter().zip(b).map(|(i, j)| j.saturating_sub(*i)).collect();
        let right: Vec<_> = a.iter().zip(b).map(|(i, j)| i.saturating_sub(*j)).collect();
        let mut out = Self::zero(self.nvars);
        out.add_multiple(
            self,
            &left,
            &c.inv().expect("noninvertible leading coefficient"),
        );
        out.add_multiple(
            rhs,
            &right,
            &-d.inv().expect("noninvertible leading coefficient"),
        );
        out
    }
}

/// Computes the reduced Gröbner basis of the ideal generated by `generators`
/// using Buchberger's algorithm with the relatively-prime criterion.
/// Results are monic and sorted by decreasing leading monomial. The zero
/// ideal gives an empty basis, and the unit ideal gives `[1]`.
///
/// Intended for small exact systems. The number of terms and critical pairs
/// can grow rapidly. Panics on inconsistent variable counts, inexact
/// coefficient types or exponents too large to represent.
pub fn groebner_basis<T: Field>(
    generators: &[MultiPoly<T>],
    order: MonomialOrder,
) -> Vec<MultiPoly<T>> {
    assert!(
        T::EXACT,
        "Gröbner basis computation requires an exact field"
    );
    let mut basis: Vec<MultiPoly<T>> = Vec::new();
    for g in generators {
        generators[0].check_vars(g);
        let r = g.normal_form(&basis, order);
        if !r.is_zero() {
            basis.push(r.monic(order));
        }
    }

    // Every new nonzero remainder adds a leading monomial outside the
    // previous leading ideal. Visiting pairs by larger index also covers
    // all pairs introduced during the loop without a separate queue.
    let mut j = 1;
    while j < basis.len() {
        for i in 0..j {
            let (a, _) = basis[i].leading_term(order).unwrap();
            let (b, _) = basis[j].leading_term(order).unwrap();
            if a.iter().zip(b).all(|(&x, &y)| x == 0 || y == 0) {
                continue;
            }
            let s = basis[i].s_polynomial(&basis[j], order);
            let r = s.normal_form(&basis, order);
            if !r.is_zero() {
                if r.total_degree() == Some(0) {
                    return vec![r.monic(order)];
                }
                basis.push(r.monic(order));
            }
        }
        j += 1;
    }

    // Remove redundant leading monomials before reducing the tails.
    let leads: Vec<_> = basis
        .iter()
        .map(|p| p.leading_term(order).unwrap().0)
        .collect();
    let minimal: Vec<_> = basis
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            !leads
                .iter()
                .enumerate()
                .any(|(j, lead)| i != &j && divides(lead, leads[*i]))
        })
        .map(|(_, p)| p)
        .collect();
    let mut reduced: Vec<_> = minimal
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let others = minimal
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, q)| *q);
            p.reduce(others, order, None)
        })
        .collect();
    reduced.sort_by(|a, b| {
        order.compare(
            b.leading_term(order).unwrap().0,
            a.leading_term(order).unwrap().0,
        )
    });
    reduced
}
