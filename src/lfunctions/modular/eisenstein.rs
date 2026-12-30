//! Eisenstein series with two primitive real Dirichlet characters.
use super::{MAX_LIMBS, MAX_ORDER, MAX_WEIGHT, QExpansion, charge, check_order, hecke};
use crate::{
    Error, Int, Rational, Result,
    lfunctions::{DirichletCharacter, DirichletSeries, EulerFactor, euler},
};
use alloc::{vec, vec::Vec};

/// The Eisenstein series Eₖ(χ₁,χ₂) normalized by a(1) = 1.
///
/// The coefficient of qⁿ for n > 0 is ∑_{d | n} χ₁(n/d) χ₂(d) d^(k−1).
#[doc = include_str!("../../../docs/eisenstein_series.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EisensteinSeries {
    weight: u32,
    first: DirichletCharacter,
    second: DirichletCharacter,
}

impl EisensteinSeries {
    /// Construct a series of weight 1 through 512. The two characters
    /// must be real and primitive with χ₁(−1)χ₂(−1) = (−1)ᵏ.
    /// Weight two with two trivial characters gives the quasimodular
    /// series −E₂/24.
    pub fn new(
        weight: u32,
        first: &DirichletCharacter,
        second: &DirichletCharacter,
    ) -> Result<Self> {
        if weight == 0
            || !first.is_real()
            || !second.is_real()
            || first.parity() ^ second.parity() != (weight % 2) as usize
            || !first.is_primitive()
            || !second.is_primitive()
        {
            return Err(Error::Domain);
        }
        if weight > MAX_WEIGHT {
            return Err(Error::ResourceLimit);
        }
        Ok(Self {
            weight,
            first: first.clone(),
            second: second.clone(),
        })
    }

    /// Weight k.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Product of the two conductors, including common prime factors.
    pub fn level(&self) -> u64 {
        self.first.modulus() as u64 * self.second.modulus() as u64
    }

    /// The character χ₁ on n/d in the divisor sum.
    pub fn first_character(&self) -> &DirichletCharacter {
        &self.first
    }

    /// The character χ₂ on d in the divisor sum.
    pub fn second_character(&self) -> &DirichletCharacter {
        &self.second
    }

    /// True precisely in weight two at level one.
    pub fn is_quasimodular(&self) -> bool {
        self.weight == 2 && self.level() == 1
    }

    /// Constant term at infinity. Nonzero terms use the generalized
    /// Bernoulli calculation with modulus × k² ≤ 2²⁵.
    pub fn constant_term(&self) -> Result<Rational> {
        let character = if self.first.is_principal() {
            &self.second
        } else if self.weight == 1 && self.second.is_principal() {
            &self.first
        } else {
            return Ok(Rational::ZERO);
        };
        let value = character.l_at_nonpositive(u64::from(self.weight - 1))?;
        Ok(value.div(&Rational::from(2)))
    }

    fn sieve(&self) -> DivisorSieve<'_> {
        DivisorSieve {
            exponent: self.weight - 1,
            twist: Some(self),
        }
    }

    /// Local denominator (1 − χ₁(p) X)(1 − χ₂(p) p^(k−1) X).
    /// Requires a prime accepted by [`Int::is_prime_bpsw`].
    pub fn euler_factor(&self, p: usize) -> Result<EulerFactor> {
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let (u, v) = self.sieve().parameters(p)?;
        EulerFactor::from_parameters(&[u, v])
    }

    /// A single coefficient, including the constant at n = 0.
    /// After removing all prime factors up to 65,536 the cofactor must
    /// be one or a prime accepted by [`Int::is_prime_bpsw`]. A larger
    /// composite cofactor gives [`Error::ResourceLimit`].
    pub fn coefficient(&self, n: usize) -> Result<Rational> {
        if n == 0 {
            return self.constant_term();
        }
        let (factors, last) = hecke::split_prime_powers(n);
        if last > MAX_ORDER && !Int::from(last).is_prime_bpsw() {
            return Err(Error::ResourceLimit);
        }
        let mut value = Int::ONE;
        for (p, e) in factors.into_iter().chain((last > 1).then_some((last, 1))) {
            let (u, v) = self.sieve().parameters(p)?;
            let local = if e == 1 {
                u + v
            } else {
                EulerFactor::from_parameters(&[u, v])?.coefficient(e as u64)?
            };
            value = value.mul(&local);
            if value.is_zero() {
                break;
            }
        }
        Ok(Rational::from(value))
    }

    /// Positive coefficients a(1), …, a(N), with N ≤ 2²⁰ and at most
    /// 2²² limbs in the table. Does not evaluate the constant term.
    pub fn coefficients(&self, through: usize) -> Result<DirichletSeries> {
        self.sieve().coefficients(through)
    }

    /// Fourier expansion from q⁰ through qᴺ for N ≤ 65,536. The
    /// constant term and overall [`QExpansion`] size limits apply.
    pub fn q_expansion(&self, through: usize) -> Result<QExpansion> {
        check_order(through)?;
        let constant = self.constant_term()?;
        let values = self.coefficients(through)?.into_coefficients();
        let mut coefficients = Vec::with_capacity(through + 1);
        coefficients.push(constant);
        coefficients.extend(values.into_iter().map(Rational::from));
        QExpansion::new(0, coefficients)
    }
}

// Untwisted divisor sums make sense for every exponent 0 through 512,
// including those without a corresponding level-one Eisenstein series.
pub(in crate::lfunctions) fn divisor_sigma(k: u32, through: usize) -> Result<DirichletSeries> {
    if k > MAX_WEIGHT {
        return Err(Error::ResourceLimit);
    }
    DivisorSieve {
        exponent: k,
        twist: None,
    }
    .coefficients(through)
}

struct DivisorSieve<'a> {
    exponent: u32,
    twist: Option<&'a EisensteinSeries>,
}

impl DivisorSieve<'_> {
    fn signs(&self, p: usize) -> Result<(i32, i32)> {
        match self.twist {
            Some(f) => Ok((f.first.real_value(p)?, f.second.real_value(p)?)),
            None => Ok((1, 1)),
        }
    }

    fn parameters(&self, p: usize) -> Result<(Int, Int)> {
        let (first, second) = self.signs(p)?;
        let u = Int::from(first);
        let v = match second {
            0 => Int::ZERO,
            sign => {
                let power = Int::from(p).pow(u64::from(self.exponent));
                if sign == 1 { power } else { -power }
            }
        };
        Ok((u, v))
    }

    fn coefficients(&self, through: usize) -> Result<DirichletSeries> {
        if through > euler::MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        if through <= 1 {
            return DirichletSeries::unit(through);
        }
        let divisors = prime_divisors(through);
        // For divisor exponent r, |a(n)| ≤ 2√N N^r by pairing
        // divisors. The recurrence
        // multiplies a(p) by a(n/p) and possibly subtracts a term of
        // size ≤ 2√N N^r. Their sum of magnitudes is ≤ 6√N N^r.
        let bound = i128::MAX / (6 * (through.isqrt() as i128 + 1));
        let coefficients = if (through as i128)
            .checked_pow(self.exponent)
            .is_some_and(|x| x <= bound)
        {
            self.native(&divisors)?
        } else {
            self.wide(&divisors)?
        };
        DirichletSeries::new(coefficients)
    }

    // For p prime put u=χ₁(p) and v=χ₂(p)p^r. Then a(p)=u+v and
    // a(pm)=a(p)a(m)−uv a(m/p), with the last term absent unless p | m.
    // Only p ≤ √N can occur twice, so only those need a cached product.
    fn native(&self, divisors: &[u16]) -> Result<Vec<Int>> {
        let through = divisors.len() - 1;
        let mut products = vec![0i128; through.isqrt() + 1];
        let mut a = vec![0i128; through + 1];
        a[1] = 1;
        for n in 2..=through {
            let p = usize::from(divisors[n]);
            a[n] = if let Some(m) = n.checked_div(p) {
                let mut x = a[p] * a[m];
                if m.is_multiple_of(p) {
                    x -= products[p] * a[m / p];
                }
                x
            } else {
                let (first, second) = self.signs(n)?;
                let u = i128::from(first);
                let v = i128::from(second) * (n as i128).pow(self.exponent);
                if n < products.len() {
                    products[n] = u * v;
                }
                u + v
            };
        }
        Ok(a.into_iter().skip(1).map(Int::from).collect())
    }

    fn wide(&self, divisors: &[u16]) -> Result<Vec<Int>> {
        let through = divisors.len() - 1;
        let mut products = vec![Int::ZERO; through.isqrt() + 1];
        let mut a = Vec::with_capacity(through);
        a.push(Int::ONE);
        let mut remaining = MAX_LIMBS - 1;
        for (n, &p) in divisors.iter().enumerate().skip(2) {
            let p = usize::from(p);
            let x = if let Some(m) = n.checked_div(p) {
                let mut x = a[p - 1].mul(&a[m - 1]);
                if m.is_multiple_of(p) {
                    x.submul(&products[p], &a[m / p - 1]);
                }
                x
            } else {
                let (u, v) = self.parameters(n)?;
                if n < products.len() {
                    products[n] = u.mul(&v);
                }
                u + v
            };
            charge(&mut remaining, &x)?;
            a.push(x);
        }
        Ok(a)
    }
}

// A single prime divisor suffices for the Euler recurrence. Only
// divisors ≤ √N ≤ 1024 are recorded. Zero marks the primes for n ≥ 2.
fn prime_divisors(through: usize) -> Vec<u16> {
    let mut divisors = vec![0u16; through + 1];
    for p in 2..=through.isqrt() {
        if divisors[p] == 0 {
            for n in (p * p..=through).step_by(p) {
                divisors[n] = p as u16;
            }
        }
    }
    divisors
}
