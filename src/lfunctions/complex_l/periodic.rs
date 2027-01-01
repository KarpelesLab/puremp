//! Periodic Dirichlet series with exact Gaussian rational coefficients.
use super::{Complex, DirichletCharacter, Error, Int, Rational, Result};
use crate::{
    lfunctions::characters::{check_modulus, primes},
    rational::bernoulli::HurwitzPolynomial,
};
use alloc::vec::Vec;

mod evaluate;
mod zeros;

type Q = Complex<Rational>;

/// A periodic Dirichlet series ∑ a(n) n^(−s), with exact coefficients
/// a(1), …, a(q) in the Gaussian rationals. The sequence can be arbitrary.
#[doc = include_str!("../../../docs/periodic_dirichlet.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeriodicDirichletSeries {
    coefficients: Vec<Q>,
    active: Vec<usize>,
    residue: Q,
    principal: bool,
}

// A sum with many unrelated denominators is cheaper in a balanced tree.
fn sum(indices: &[usize], term: &impl Fn(usize) -> Q) -> Q {
    match indices {
        [] => Q::default(),
        [a] => term(*a),
        _ => {
            let (left, right) = indices.split_at(indices.len() / 2);
            sum(left, term).add(&sum(right, term))
        }
    }
}

fn divide(c: Q, d: Int) -> Q {
    let den = Rational::from(d);
    Q::new(c.re.div(&den), c.im.div(&den))
}

impl PeriodicDirichletSeries {
    /// Repeat a nonempty period of integer coefficients, starting at n=1.
    /// See [`Self::from_complex`] for the size limits.
    pub fn new(coefficients: Vec<Int>) -> Result<Self> {
        check_modulus(coefficients.len())?;
        Self::from_complex(
            coefficients
                .into_iter()
                .map(|x| Q::from_real(x.into()))
                .collect(),
        )
    }

    /// Repeat a nonempty period of real rational coefficients, starting at n=1.
    /// See [`Self::from_complex`] for the size limits.
    pub fn from_rationals(coefficients: Vec<Rational>) -> Result<Self> {
        check_modulus(coefficients.len())?;
        Self::from_complex(coefficients.into_iter().map(Q::from_real).collect())
    }

    /// Repeat the supplied period, starting at n=1. An empty input gives
    /// [`Error::Domain`]. At most 65,536 coefficients are accepted. Each
    /// numerator and denominator can have up to 131,072 bits, with a total
    /// budget of 2²² bits. Exceeding a limit gives [`Error::ResourceLimit`].
    /// Repetitions reduce to the shortest period.
    pub fn from_complex(mut coefficients: Vec<Q>) -> Result<Self> {
        check_modulus(coefficients.len())?;
        let mut bits = 0u64;
        for c in &coefficients {
            for x in [&c.re, &c.im] {
                let a = x.numerator().bit_len();
                let b = x.denominator().bit_len();
                bits += u64::from(a) + u64::from(b);
                if a.max(b) > 131_072 || bits > 1 << 22 {
                    return Err(Error::ResourceLimit);
                }
            }
        }
        // The least period divides the supplied length. Strip all
        // redundant prime factors, including repeated ones.
        for p in primes(coefficients.len()) {
            while coefficients.len().is_multiple_of(p) {
                let n = coefficients.len() / p;
                if coefficients[n..] != coefficients[..coefficients.len() - n] {
                    break;
                }
                coefficients.truncate(n);
            }
        }
        let active: Vec<_> = (1..=coefficients.len())
            .filter(|&j| !coefficients[j - 1].is_zero())
            .collect();
        let total = sum(&active, &|j| coefficients[j - 1].clone());
        let residue = divide(total, Int::from(coefficients.len()));
        // A principal period is the indicator of the units. Check
        // both the support and every value, including complex phases.
        let q = coefficients.len();
        let factors = primes(q);
        let principal = active.len() == super::laurent::totient(q, &factors)
            && active.iter().all(|&i| {
                let z = &coefficients[i - 1];
                z.re.is_one() && z.im.is_zero() && factors.iter().all(|p| i % p != 0)
            });
        Ok(Self {
            principal,
            coefficients,
            active,
            residue,
        })
    }

    /// Use a real or quartic Dirichlet character. Returns [`Error::Domain`]
    /// when the character takes values outside the Gaussian rationals.
    pub fn from_character(chi: &DirichletCharacter) -> Result<Self> {
        if !4usize.is_multiple_of(chi.order()) {
            return Err(Error::Domain);
        }
        let period = (1..=chi.modulus())
            .map(|n| match chi.exponent(n).map(|e| 4 * e / chi.order()) {
                None => Q::default(),
                Some(0) => Q::from_real(Rational::ONE),
                Some(1) => Q::imaginary(Rational::ONE),
                Some(2) => Q::from_real(Rational::MINUS_ONE),
                Some(3) => Q::imaginary(Rational::MINUS_ONE),
                _ => unreachable!(),
            })
            .collect();
        Self::from_complex(period)
    }

    /// Least positive period of the sequence.
    pub fn period(&self) -> usize {
        self.coefficients.len()
    }

    /// One shortest period a(1), …, a(q).
    pub fn coefficients(&self) -> &[Q] {
        &self.coefficients
    }

    /// The coefficient a(n), or `None` for the invalid index zero.
    pub fn coefficient(&self, n: usize) -> Option<&Q> {
        Some(&self.coefficients[n.checked_sub(1)? % self.period()])
    }

    /// Whether all coefficients are real.
    pub fn is_real(&self) -> bool {
        self.coefficients.iter().all(Q::is_real)
    }

    /// Residue at s=1, the exact mean of a period. A zero residue
    /// means the series extends to an entire function.
    pub fn residue(&self) -> &Q {
        &self.residue
    }

    /// Exact analytic continuation at s=−n, using a single scaled
    /// Bernoulli polynomial for all active residue classes.
    /// Requires n ≤ 512 and at most 2²⁵ for the product of the number
    /// of nonzero coefficients and (n+1)².
    pub fn value_at_nonpositive(&self, n: u64) -> Result<Q> {
        if n > 512 || self.active.len() as u64 * (n + 1).pow(2) > 1 << 25 {
            return Err(Error::ResourceLimit);
        }
        if self.active.is_empty() {
            return Ok(Q::default());
        }
        let poly = HurwitzPolynomial::new(n + 1, &Int::from(self.period()));
        let total = sum(&self.active, &|j| {
            let a = &self.coefficients[j - 1];
            let b = Rational::from(poly.at_word(j as u32));
            Q::new(a.re.mul(&b), a.im.mul(&b))
        });
        Ok(divide(total, poly.denominator))
    }
}
