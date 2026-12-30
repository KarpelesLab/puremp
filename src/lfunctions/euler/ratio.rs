//! Rational local factors, including factors with zeros.

use super::{EulerFactor, LocalExpansion, MAX_LIMBS, MAX_ORDER, charge};
use crate::{Error, Int, Poly, Result};
use alloc::vec::Vec;

/// A local generating function A(X)/B(X) with integral coefficients
/// and A(0) = B(0) = 1. Both polynomials use ascending degree order.
///
/// Equality and hashing compare the stored polynomials, retaining common
/// factors. Use [`Self::reduced`] before comparing rational functions.
///
/// ```
/// use puremp::{Int, lfunctions::{EulerFactor, EulerRatio, EulerProductPlan}};
/// let zeta = EulerFactor::new(vec![Int::ONE, Int::MINUS_ONE])?;
/// // ζ(s)/ζ(2s) has local factor (1−X²)/(1−X) = 1+X.
/// let ratio = zeta.quotient(&zeta.substitute_power(2)?).reduced()?;
/// assert_eq!(ratio.numerator().coeffs(), &[Int::ONE, Int::ONE]);
/// let plan = EulerProductPlan::new(100)?;
/// let squarefree = plan.expand_ratios(|_| Ok(ratio.clone()))?;
/// assert_eq!(squarefree.summatory(100)?, Int::from(61));
/// # Ok::<(), puremp::Error>(())
/// ```
#[doc = include_str!("../../../docs/euler_ratios.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EulerRatio {
    numerator: EulerFactor,
    denominator: EulerFactor,
}

impl EulerFactor {
    /// Divide two local factors, retaining a possibly nonconstant numerator.
    /// If self is 1/B and rhs is 1/A the result is A/B.
    pub fn quotient(&self, rhs: &Self) -> EulerRatio {
        EulerRatio {
            numerator: rhs.clone(),
            denominator: self.clone(),
        }
    }
}

impl LocalExpansion for EulerRatio {
    fn parts(&self) -> (&EulerFactor, &[Int]) {
        (&self.denominator, self.numerator().coeffs())
    }
}

impl EulerRatio {
    /// Construct A/B from ascending coefficient lists. Both must begin
    /// with one. Each side has the degree and size limits of [`EulerFactor`].
    pub fn new(numerator: Vec<Int>, denominator: Vec<Int>) -> Result<Self> {
        Ok(Self {
            numerator: EulerFactor::new(numerator)?,
            denominator: EulerFactor::new(denominator)?,
        })
    }

    /// Polynomial A in the supplied representation.
    pub fn numerator(&self) -> &Poly<Int> {
        self.numerator.polynomial()
    }

    /// Polynomial B in the supplied representation.
    pub fn denominator(&self) -> &Poly<Int> {
        self.denominator.polynomial()
    }

    /// Remove the polynomial GCD, preserving both constant terms.
    /// The general subresultant step requires maximum degree d ≤ 128,
    /// height h ≤ 16,384 bits and d³(h + 16) ≤ 2²⁷.
    pub fn reduced(&self) -> Result<Self> {
        let a = self.numerator().coeffs();
        let b = self.denominator().coeffs();
        if a.len() == 1 || b.len() == 1 {
            return Ok(self.clone());
        }
        if a == b {
            return Self::new(alloc::vec![Int::ONE], alloc::vec![Int::ONE]);
        }
        let d = (a.len().max(b.len()) - 1) as u64;
        let h = a.iter().chain(b).map(Int::bit_len).max().unwrap();
        if d > 128 || h > 16_384 || d.pow(3) * (u64::from(h) + 16) > 1 << 27 {
            return Err(Error::ResourceLimit);
        }
        let mut g = crate::poly::ip_subresultant_gcd(a, b);
        // A primitive divisor of a polynomial with unit constant term
        // has constant term ±1 by Gauss's lemma.
        if g[0].is_negative() {
            for c in &mut g {
                *c = -core::mem::take(c);
            }
        }
        let gcd = EulerFactor::new(g)?;
        Ok(Self {
            numerator: self.numerator.exact_quotient(&gcd)?,
            denominator: self.denominator.exact_quotient(&gcd)?,
        })
    }

    /// Return 1/P for P = B/A if the division is exact.
    pub fn to_euler_factor(&self) -> Result<EulerFactor> {
        self.denominator.exact_quotient(&self.numerator)
    }

    /// Swap numerator and denominator.
    pub fn reciprocal(&self) -> Self {
        self.numerator.quotient(&self.denominator)
    }

    /// Multiply two rational functions, retaining common factors.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.direct_sum(&other.numerator)?,
            denominator: self.denominator.direct_sum(&other.denominator)?,
        })
    }

    /// Divide two rational functions, retaining common factors.
    pub fn div(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.direct_sum(&other.denominator)?,
            denominator: self.denominator.direct_sum(&other.numerator)?,
        })
    }

    /// Multiply the signed power sums term by term. On virtual
    /// parameter lists this is the distributive tensor product.
    pub fn tensor(&self, other: &Self) -> Result<Self> {
        let (a, b) = (&self.numerator, &self.denominator);
        let (c, d) = (&other.numerator, &other.denominator);
        Ok(Self {
            numerator: a.tensor(d)?.direct_sum(&b.tensor(c)?)?,
            denominator: b.tensor(d)?.direct_sum(&a.tensor(c)?)?,
        })
    }

    /// Replace each parameter on both sides by its fth power.
    pub fn base_change(&self, f: usize) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.base_change(f)?,
            denominator: self.denominator.base_change(f)?,
        })
    }

    /// Substitute X^f for X in both polynomials.
    pub fn substitute_power(&self, f: usize) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.substitute_power(f)?,
            denominator: self.denominator.substitute_power(f)?,
        })
    }

    /// Substitute aX for X in both polynomials.
    pub fn scale_parameters(&self, a: &Int) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.scale_parameters(a)?,
            denominator: self.denominator.scale_parameters(a)?,
        })
    }

    /// Expand A/B through X^through, including the constant term.
    pub fn coefficients(&self, through: usize) -> Result<Vec<Int>> {
        self.denominator
            .expand_with(through, false, self.numerator().coeffs())
    }

    /// Coefficient at a single nonnegative index. Uses Bostan–Mori
    /// decimation for distant terms, without building the full prefix.
    pub fn coefficient(&self, index: u64) -> Result<Int> {
        let a = self.numerator().coeffs();
        let b = &self.denominator;
        if index == 0 {
            return Ok(Int::ONE);
        }
        if b.degree() == 0 {
            return Ok(usize::try_from(index)
                .ok()
                .and_then(|i| a.get(i))
                .cloned()
                .unwrap_or_default());
        }
        if a.len() == 1 {
            return b.coefficient(index);
        }
        if index <= 24 {
            return Ok(self.coefficients(index as usize)?.pop().unwrap());
        }
        let step = crate::nat::u64_gcd(
            self.numerator.support_step() as u64,
            b.support_step() as u64,
        );
        if step > 1 {
            if !index.is_multiple_of(step) {
                return Ok(Int::ZERO);
            }
            let smaller = Self {
                numerator: self.numerator.deflate(step as usize)?,
                denominator: b.deflate(step as usize)?,
            };
            return smaller.coefficient(index / step);
        }
        let count = index.min(self.numerator.degree() as u64) as usize + 1;
        b.decimate(a[..count].to_vec(), index)
    }

    /// Coefficient of X^j in X F′/F for F=A/B and j>0.
    /// At zero return the signed rank deg B − deg A.
    pub fn power_sum(&self, index: u64) -> Result<Int> {
        Ok(self.denominator.power_sum(index)? - self.numerator.power_sum(index)?)
    }

    /// Signed rank and logarithmic derivative coefficients through the
    /// given exponent, subject to the local expansion limits.
    pub fn power_sums(&self, through: usize) -> Result<Vec<Int>> {
        if through > MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        let mut sums = self.denominator.power_sums(through)?;
        let mut remaining = MAX_LIMBS;
        for (x, y) in sums.iter_mut().zip(self.numerator.power_sums(through)?) {
            *x -= y;
            charge(&mut remaining, x)?;
        }
        Ok(sums)
    }
}

// Bound work before converting to rationals or applying the Newton
// recurrence. Entries after the reconstruction order are checked by
// expanding the candidate, not used in the Euclidean divisions.
fn reconstruction_order(data: &[Int], m: usize, n: usize) -> Result<usize> {
    let d = m.checked_add(n).ok_or(Error::ResourceLimit)?;
    if d > 128 || data.len() > MAX_ORDER + 1 {
        return Err(Error::ResourceLimit);
    }
    let prefix = data.get(..=d).ok_or(Error::Domain)?;
    let bits = prefix.iter().map(Int::bit_len).max().unwrap();
    if bits > 16_384 || (d as u64).pow(3) * (u64::from(bits) + 16) > 1 << 27 {
        return Err(Error::ResourceLimit);
    }
    Ok(d)
}

impl EulerRatio {
    /// Reconstruct A/B from an integer coefficient prefix beginning
    /// with one, with degree bounds m for A and n for B. Uses exact
    /// Padé approximation at zero and verifies every extra term.
    ///
    /// At least m+n+1 coefficients are required. Missing data,
    /// nonintegral polynomials or inconsistent extra terms give
    /// [`Error::Domain`]. This determines the rational function within
    /// the supplied degree bounds, without assuming that later terms
    /// of an unknown series will follow its recurrence.
    pub fn from_coefficients(coefficients: &[Int], m: usize, n: usize) -> Result<Self> {
        use crate::Rational;
        let d = reconstruction_order(coefficients, m, n)?;
        if coefficients[0] != Int::ONE {
            return Err(Error::Domain);
        }
        let data: Vec<_> = coefficients[..=d]
            .iter()
            .cloned()
            .map(Rational::from)
            .collect();
        let (a, b) = crate::pade::polynomials(&data, m)?;
        let integers = |v: Vec<Rational>| -> Result<Vec<Int>> {
            v.into_iter()
                .map(|q| q.to_integer().ok_or(Error::Domain))
                .collect()
        };
        let result = Self::new(integers(a)?, integers(b)?)?;
        if coefficients.len() > d + 1
            && result.coefficients(coefficients.len() - 1)? != coefficients
        {
            return Err(Error::Domain);
        }
        Ok(result)
    }

    /// As [`Self::from_coefficients`], given signed power sums
    /// starting with the signed rank. Newton's identities recover
    /// the expansion of A/B. Also verifies the rank and extra traces.
    pub fn from_power_sums(sums: &[Int], m: usize, n: usize) -> Result<Self> {
        let d = reconstruction_order(sums, m, n)?;
        let prefix = super::newton(sums, d, 1, true)?;
        let result = Self::from_coefficients(&prefix, m, n)?;
        if result.power_sum(0)? != sums[0]
            || (sums.len() > d + 1 && result.power_sums(sums.len() - 1)? != sums)
        {
            return Err(Error::Domain);
        }
        Ok(result)
    }
}
