//! Dedekind zeta functions of quadratic fields.

use super::{DirichletCharacter, DirichletSeries, EulerFactor, euler::MAX_ORDER};
use crate::{Error, Int, Rational, Result};
use alloc::{vec, vec::Vec};

mod ideals;
pub use ideals::QuadraticIdealPlan;

/// Arithmetic and special values of the Dedekind zeta function of a
/// quadratic field, specified by its fundamental discriminant.
#[doc = include_str!("../../docs/quadratic_zeta.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuadraticZeta {
    chi: DirichletCharacter,
}

impl QuadraticZeta {
    /// Construct from a fundamental discriminant D other than 1.
    /// The bound |D| ≤ 65,536 is the character period limit.
    /// A radicand or a discriminant of a nonmaximal order may differ from D.
    pub fn new(discriminant: i64) -> Result<Self> {
        let chi = DirichletCharacter::quadratic(discriminant)?;
        // A nonprincipal Kronecker character is primitive exactly when
        // its discriminant is fundamental.
        if chi.is_principal() || !chi.is_primitive() {
            return Err(Error::Domain);
        }
        Ok(Self { chi })
    }

    /// The signed field discriminant.
    pub fn discriminant(&self) -> i64 {
        let q = self.chi.modulus() as i64;
        if self.chi.parity() == 0 { q } else { -q }
    }

    /// The primitive real character χ_D(n) = (D/n).
    pub fn character(&self) -> &DirichletCharacter {
        &self.chi
    }

    /// Local factor 1 / ((1−X)(1−χ_D(p)X)) at a prime p.
    pub fn euler_factor(&self, p: usize) -> Result<EulerFactor> {
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let c = self.chi.real_value(p)?;
        EulerFactor::new(vec![Int::ONE, Int::from(-1 - c), Int::from(c)])
    }

    /// Count integral ideals of each positive norm through N ≤ 2²⁰.
    pub fn coefficients(&self, through: usize) -> Result<DirichletSeries> {
        let a = sieve(through, |p| self.chi.real_value(p))?;
        DirichletSeries::new(a)
    }

    /// Count integral ideals of a single norm given its prime powers.
    /// Each pair (p, e) contributes pᵉ to the norm. The empty slice represents 1.
    ///
    /// Requires strictly increasing primes accepted by [`Int::is_prime_bpsw`]
    /// and positive exponents, otherwise returns [`Error::Domain`]. More
    /// than 2²⁰ pairs gives [`Error::ResourceLimit`]. The norm itself is
    /// never expanded.
    pub fn coefficient_from_prime_powers(&self, factors: &[(u64, u64)]) -> Result<Int> {
        if factors.len() > MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        match factors {
            [] => Ok(Int::ONE),
            &[(p, e)] => {
                if e == 0 || !Int::from(p).is_prime_bpsw() {
                    return Err(Error::Domain);
                }
                // Reduce before converting to usize on 32-bit targets.
                let residue = (p % self.chi.modulus() as u64) as usize;
                Ok(match self.chi.real_value(residue)? {
                    1 => Int::from(e).add_u64(1),
                    -1 if e % 2 != 0 => Int::ZERO,
                    _ => Int::ONE,
                })
            }
            _ => {
                // Every adjacent pair straddles exactly one split. Validate
                // both halves even when the first count is zero. The tree
                // keeps products balanced with at most 20 levels.
                let mid = factors.len() / 2;
                if factors[mid - 1].0 >= factors[mid].0 {
                    return Err(Error::Domain);
                }
                let left = self.coefficient_from_prime_powers(&factors[..mid])?;
                let right = self.coefficient_from_prime_powers(&factors[mid..])?;
                Ok(left.mul(&right))
            }
        }
    }

    /// Total number of nonzero integral ideals of norm at most N ≤ 2⁴⁸.
    ///
    /// Uses at most 2²⁴ hyperbola pairs and a prefix through
    /// min(N, |D|). For repeated or larger queries through 2⁵⁶
    /// use [`QuadraticIdealPlan`].
    pub fn summatory(&self, through: u64) -> Result<Int> {
        if through > 1 << 48 {
            return Err(Error::ResourceLimit);
        }
        if through == 0 {
            return Ok(Int::ZERO);
        }
        if through < 16 {
            // Tiny endpoints need no allocation or period table.
            let mut sum = through as i32;
            for d in 2..=through {
                sum += self.chi.real_value(d as usize)? * (through / d) as i32;
            }
            return Ok(Int::from(sum));
        }
        QuadraticIdealPlan::new(self, through)?.summatory(through)
    }

    /// Exact ζ_K(−n) = ζ(−n)L(−n,χ_D), for 0 ≤ n ≤ 512.
    pub fn zeta_at_nonpositive(&self, n: u64) -> Result<Rational> {
        if n > 512 {
            return Err(Error::ResourceLimit);
        }
        if n > 0 && (n.is_multiple_of(2) || self.chi.parity() == 1) {
            return Ok(Rational::ZERO);
        }
        Ok(Rational::riemann_zeta_at_nonpositive(n)?.mul(&self.chi.l_at_nonpositive(n)?))
    }
}

// a(n) = Σ_{d|n} χ_D(d) ≤ τ(n) ≤ 2√n ≤ 2048. Given a prime p
// dividing n = pm the degree-two Euler factor gives
// a(n) = a(p)a(m) − χ_D(p)a(m/p), interpreting nonintegral indices as 0.
// Only primes need a character evaluation. Each composite needs one
// small divisor and at most two preceding terms.
pub(super) fn sieve(through: usize, chi: impl Fn(usize) -> Result<i32>) -> Result<Vec<Int>> {
    if through > MAX_ORDER {
        return Err(Error::ResourceLimit);
    }
    if through == 0 {
        return Ok(Vec::new());
    }
    let mut divisor = vec![0u16; through + 1];
    for p in 2..=through.isqrt() {
        if divisor[p] == 0 {
            for j in (p * p..=through).step_by(p) {
                divisor[j] = p as u16;
            }
        }
    }
    let mut a = vec![0i32; through + 1];
    a[1] = 1;
    for n in 2..=through {
        let p = usize::from(divisor[n]);
        a[n] = if let Some(m) = n.checked_div(p) {
            let b = if m.is_multiple_of(p) { a[m / p] } else { 0 };
            a[p] * a[m] - (a[p] - 1) * b
        } else {
            1 + chi(n)?
        };
    }
    Ok(a.into_iter().skip(1).map(Int::from).collect())
}

#[cfg(feature = "numberfield")]
impl crate::Order {
    /// Dedekind zeta of a quadratic field from its field discriminant.
    /// The order must have degree two and fundamental discriminant of
    /// magnitude at most 65,536.
    pub fn quadratic_zeta(&self) -> Result<QuadraticZeta> {
        if self.degree() != 2 {
            return Err(Error::Domain);
        }
        QuadraticZeta::new(self.discriminant().to_i64().ok_or(Error::ResourceLimit)?)
    }
}
