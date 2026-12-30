//! Exact Fourier expansions in q = exp(2πiτ).

use super::{
    DirichletSeries,
    euler::{MAX_LIMBS, charge},
};
use crate::{
    Error, Int, Poly, Rational, Result,
    float::bernoulli_coefficients,
    poly::{KRONECKER_THRESHOLD, packed},
};
use alloc::{vec, vec::Vec};

mod arithmetic;
mod basis;
mod cusp;
mod eisenstein;
mod hecke;
mod products;

pub use basis::ModularFormBasis;
pub use cusp::{
    CriticalPeriods, HeckeEigenforms, HeckeEmbeddings, HeckePeriodRelations, LevelOneCuspForm,
    ManinRelations,
};
pub use eisenstein::EisensteinSeries;
pub(super) use eisenstein::divisor_sigma;
pub use hecke::ramanujan_tau;

const MAX_ORDER: usize = 65_536;
const MAX_J_ORDER: usize = 8192;
const MAX_WEIGHT: u32 = 512;
const MAX_PACKED_BITS: u64 = 1 << 26;

fn check_order(through: usize) -> Result<()> {
    if through > MAX_ORDER {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

fn check_range(first: i32, through: i32) -> Result<()> {
    if first > through {
        return Err(Error::Domain);
    }
    check_order(first.unsigned_abs().max(through.unsigned_abs()) as usize)
}

fn charge_rational(remaining: &mut usize, x: &Rational) -> Result<()> {
    charge(remaining, x.numerator())?;
    charge(remaining, x.denominator())
}

/// Exact rational coefficients of a truncated Laurent series in q.
///
/// The first stored exponent is explicit. Lower powers are zero, and
/// coefficients beyond the last stored exponent are unknown.
#[doc = include_str!("../../docs/modular_forms.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QExpansion {
    first: i32,
    coefficients: Vec<Rational>,
}

impl QExpansion {
    /// Store consecutive coefficients starting at `first`. Empty input gives
    /// [`Error::Domain`]. The exponent range is −65,536 through 65,536.
    pub fn new(first: i32, coefficients: Vec<Rational>) -> Result<Self> {
        if coefficients.is_empty() {
            return Err(Error::Domain);
        }
        if coefficients.len() > 2 * MAX_ORDER + 1 || first.unsigned_abs() as usize > MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        check_range(first, first + coefficients.len() as i32 - 1)?;
        let mut remaining = MAX_LIMBS;
        for c in &coefficients {
            charge_rational(&mut remaining, c)?;
        }
        Ok(Self {
            first,
            coefficients,
        })
    }

    /// Smallest stored exponent, which can be negative.
    pub fn first_exponent(&self) -> i32 {
        self.first
    }

    /// Largest stored exponent, inclusive.
    pub fn through(&self) -> i32 {
        self.first + self.coefficients.len() as i32 - 1
    }

    /// Coefficient of qⁿ, or `None` outside the stored range.
    pub fn coefficient(&self, n: i32) -> Option<&Rational> {
        let offset = n.checked_sub(self.first)?;
        self.coefficients.get(usize::try_from(offset).ok()?)
    }

    /// The stored coefficients in ascending exponent order.
    pub fn coefficients(&self) -> &[Rational] {
        &self.coefficients
    }

    /// Keep the current first exponent and end at `through`. An exponent
    /// outside the stored range gives [`Error::Domain`].
    pub fn truncate(&self, through: i32) -> Result<Self> {
        if !(self.first..=self.through()).contains(&through) {
            return Err(Error::Domain);
        }
        Ok(Self {
            first: self.first,
            coefficients: self.coefficients[..=(through - self.first) as usize].to_vec(),
        })
    }

    /// Extract the positive-index coefficients a(1), …, a(N) as a Dirichlet
    /// series. The constant and principal part are omitted. Returns
    /// [`Error::Domain`] if any selected coefficient is nonintegral.
    pub fn to_dirichlet_series(&self) -> Result<DirichletSeries> {
        let mut coefficients = Vec::with_capacity(self.through().max(0) as usize);
        for n in 1..=self.through() {
            coefficients.push(match self.coefficient(n) {
                Some(x) => x.to_integer().ok_or(Error::Domain)?,
                None => Int::ZERO,
            });
        }
        DirichletSeries::new(coefficients)
    }

    /// Normalized level-one Eisenstein series Eₖ with constant term one.
    /// The weight must be positive and even, at most 512. E₂ is quasimodular.
    pub fn eisenstein(weight: u32, through: usize) -> Result<Self> {
        if weight == 0 || !weight.is_multiple_of(2) {
            return Err(Error::Domain);
        }
        if weight > MAX_WEIGHT {
            return Err(Error::ResourceLimit);
        }
        check_order(through)?;
        // The shared Bernoulli generator gives B_k/k.
        let bernoulli = bernoulli_coefficients(u64::from(weight / 2))
            .nth((weight / 2 - 1) as usize)
            .expect("positive even weight");
        let scale = Rational::from(-2).div(&bernoulli);
        let sigma = divisor_sigma(weight - 1, through)?;
        Self::tabulate(0, through as i32, |n| {
            if n == 0 {
                return Rational::ONE;
            }
            let a = &sigma.coefficients()[n as usize - 1];
            Rational::new(a.mul(scale.numerator()), scale.denominator().clone())
        })
    }

    /// The weight-12 modular discriminant Δ = q ∏_{m≥1} (1−qᵐ)²⁴.
    /// Its coefficient of qⁿ for n > 0 is Ramanujan's τ(n).
    pub fn discriminant(through: usize) -> Result<Self> {
        let tau = DirichletSeries::ramanujan_tau(through)?;
        let coefficients = core::iter::once(Rational::ZERO)
            .chain(tau.into_coefficients().into_iter().map(Rational::from))
            .collect();
        Self::new(0, coefficients)
    }

    /// Classical j-invariant E₄³/Δ from q⁻¹ through the given exponent.
    /// The constant term is 744. Orders above 8192 give [`Error::ResourceLimit`].
    pub fn j_invariant(through: usize) -> Result<Self> {
        if through > MAX_J_ORDER {
            return Err(Error::ResourceLimit);
        }
        // 691 E₄³ = 691 E₁₂ + 432000 Δ. Multiply 691 E₁₂ by q/Δ
        // and add 432000 q. The shift by q requires one extra term.
        let order = through + 1;
        let sigma = divisor_sigma(11, order)?.into_coefficients();
        let e12 = core::iter::once(Int::from(691))
            .chain(sigma.into_iter().map(|c| c.mul_u64(65520)))
            .collect();
        let mut scaled = product(e12, jacobi_power(-8, order)?, order + 1)?;
        scaled[1].add_assign_u64(432000);
        let d = Int::from(691);
        let coefficients = scaled
            .into_iter()
            .map(|x| Rational::from(x.div_exact(&d)))
            .collect();
        Self::new(-1, coefficients)
    }
}

impl DirichletSeries {
    /// Ramanujan coefficients τ(1), …, τ(N) of the modular discriminant.
    /// The inclusive upper bound N can be at most 65,536.
    pub fn ramanujan_tau(through: usize) -> Result<Self> {
        check_order(through)?;
        if through == 0 {
            return Self::new(Vec::new());
        }
        Self::new(jacobi_power(8, through - 1)?)
    }
}

// Jacobi's identity F(q) = ∏(1−q^m)^3 = Σ (-1)^k (2k+1) q^{k(k+1)/2}.
// For G = F^r we have F G' = r F' G. The resulting recurrence uses only
// the triangular indices of F. Its nth numerator is exactly n [q^n]G.
fn jacobi_power(power: i64, through: usize) -> Result<Vec<Int>> {
    let mut terms = Vec::new();
    for k in 1usize.. {
        let t = k * (k + 1) / 2;
        if t > through {
            break;
        }
        let c = (2 * k + 1) as i64;
        terms.push((t, if k.is_multiple_of(2) { c } else { -c }));
    }
    sparse_power(&terms, power, through)
}

// Start in native arithmetic. Even when the coefficients fit, an
// intermediate product or sum may need more bits. On the first such
// term promote the known prefix and recompute that row using Int.
fn sparse_power(terms: &[(usize, i64)], power: i64, through: usize) -> Result<Vec<Int>> {
    if power == 0 || power == 1 {
        let mut values = vec![Int::ZERO; through + 1];
        values[0] = Int::ONE;
        if power == 1 {
            for &(t, c) in terms {
                values[t] = Int::from(c);
            }
        }
        return Ok(values);
    }
    let mut small = Vec::with_capacity(through + 1);
    small.push(1i128);
    'native: for n in 1..=through {
        let mut x = 0i128;
        for &(t, c) in terms {
            if t > n {
                break;
            }
            let weight = ((power + 1) * t as i64 - n as i64) * c;
            let Some(product) = small[n - t].checked_mul(i128::from(weight)) else {
                break 'native;
            };
            let Some(sum) = x.checked_add(product) else {
                break 'native;
            };
            x = sum;
        }
        small.push(x / n as i128);
    }
    let mut values = Vec::with_capacity(through + 1);
    let mut remaining = MAX_LIMBS;
    for x in small {
        let value = Int::from(x);
        charge(&mut remaining, &value)?;
        values.push(value);
    }
    for n in values.len()..=through {
        let mut x = Int::ZERO;
        for &(t, c) in terms {
            if t > n {
                break;
            }
            let weight = ((power + 1) * t as i64 - n as i64) * c;
            x.addmul(&values[n - t], &Int::from_i64(weight));
        }
        let value = x.div_exact(&Int::from(n));
        charge(&mut remaining, &value)?;
        values.push(value);
    }
    Ok(values)
}

// A bound on the packed coefficient slots used by integer polynomial
// multiplication prevents one huge term from magnifying every slot.
fn product(a: Vec<Int>, b: Vec<Int>, len: usize) -> Result<Vec<Int>> {
    let (a, b) = (Poly::new(a), Poly::new(b));
    if a.is_zero() || b.is_zero() {
        return Ok(vec![Int::ZERO; len]);
    }
    let (n, m) = (a.coeffs().len(), b.coeffs().len());
    let slot = packed::slot_bits(a.coeffs(), b.coeffs());
    if u64::from(slot) * (n + m - 1) as u64 > MAX_PACKED_BITS {
        return Err(Error::ResourceLimit);
    }
    if n.min(m) >= KRONECKER_THRESHOLD {
        return Ok(packed::prefix(a.coeffs(), b.coeffs(), slot, len));
    }
    let result = a.mul(&b);
    let mut out = result.coeffs()[..len.min(result.coeffs().len())].to_vec();
    out.resize(len, Int::ZERO);
    Ok(out)
}
