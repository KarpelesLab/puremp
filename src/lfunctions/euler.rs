//! Exact local factors and finite Dirichlet coefficient tables.

use crate::poly::{KRONECKER_THRESHOLD, packed};
use crate::{Error, Int, Matrix, Poly, Result, RingMatrix, int_roots::primes_up_to};
use alloc::{vec, vec::Vec};

// A small degree or truncation index can encode an enormous expansion.
// Check dimensions before allocation, then count actual limbs so that
// cancellation and small coefficients still permit long expansions.
mod dual;
#[cfg(test)]
mod exterior_tests;
mod finite_inertia;
pub use finite_inertia::{InertiaGroup, MatrixWeilDeligne, RamificationPiece};
mod isolated;
mod quadratic;
mod ratio;
pub use ratio::EulerRatio;
mod residue;
mod schur;
mod tensor;
mod transforms;
mod weil;
mod weil_deligne;
pub use weil_deligne::{WeilDeligne, WeilDeligneBlock};

const MAX_DEGREE: usize = 4096;
pub(super) const MAX_ORDER: usize = 1 << 20;
const MAX_PRODUCTS: usize = 1 << 24;
pub(super) const MAX_LIMBS: usize = 1 << 22;

pub(super) fn charge(remaining: &mut usize, x: &Int) -> Result<()> {
    *remaining = remaining
        .checked_sub(x.limbs().len())
        .ok_or(Error::ResourceLimit)?;
    Ok(())
}

/// An Euler factor `1/P(X)` with integer coefficients and `P(0) = 1`.
///
#[doc = include_str!("../../docs/euler_factors.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EulerFactor {
    polynomial: Poly<Int>,
}

impl EulerFactor {
    /// Builds a factor from the denominator coefficients in ascending order.
    /// Returns [`Error::Domain`] for an empty input or a constant other than one.
    /// Trailing zeros are discarded.
    pub fn new(coefficients: Vec<Int>) -> Result<Self> {
        if coefficients.first() != Some(&Int::ONE) {
            return Err(Error::Domain);
        }
        let polynomial = Poly::new(coefficients);
        if polynomial.coeffs().len() > MAX_DEGREE + 1 {
            return Err(Error::ResourceLimit);
        }
        let mut remaining = MAX_LIMBS;
        for c in polynomial.coeffs() {
            charge(&mut remaining, c)?;
        }
        Ok(Self { polynomial })
    }

    /// Constructs the denominator `∏ᵢ (1 − αᵢ X)` from integer parameters αᵢ.
    /// Repeated parameters retain their multiplicities. The empty product is one.
    pub fn from_parameters(parameters: &[Int]) -> Result<Self> {
        let mut nonzero = parameters.iter().filter(|a| !a.is_zero());
        let degree = nonzero.clone().count();
        if degree > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if degree >= KRONECKER_THRESHOLD {
            let mut it = nonzero.clone();
            let first = it.next().unwrap();
            if it.all(|x| x == first) {
                return Self::repeated_parameter(first, degree);
            }
        }
        Self::parameter_product(&mut nonzero, degree)
    }

    fn repeated_parameter(a: &Int, degree: usize) -> Result<Self> {
        let lower = u64::from(a.bit_len() - 1) * degree as u64 * (degree + 1) as u64 / 2;
        if lower >= 64 * MAX_LIMBS as u64 {
            return Err(Error::ResourceLimit);
        }
        // (1−aX)^degree. The binomial ratio divides exactly
        // before we multiply by another possibly large a.
        let mut c = Vec::with_capacity(degree + 1);
        let mut remaining = MAX_LIMBS - 1;
        c.push(Int::ONE);
        for j in 1..=degree {
            let next = c[j - 1]
                .mul_u64((degree + 1 - j) as u64)
                .div_exact(&Int::from(j));
            let next = -next.mul(a);
            charge(&mut remaining, &next)?;
            c.push(next);
        }
        Self::new(c)
    }

    // Build large products as a balanced tree. Count nonzero entries
    // first so padding by zero parameters preserves the same splits.
    fn parameter_product<'a>(
        nonzero: &mut impl Iterator<Item = &'a Int>,
        degree: usize,
    ) -> Result<Self> {
        if degree >= 2 * KRONECKER_THRESHOLD {
            let a = Self::parameter_product(nonzero, degree / 2)?;
            let b = Self::parameter_product(nonzero, degree - degree / 2)?;
            return a.direct_sum(&b);
        }
        let mut c = Vec::with_capacity(degree + 1);
        c.push(Int::ONE);
        for a in nonzero.take(degree) {
            c.push(Int::ZERO);
            let mut remaining = MAX_LIMBS - 1;
            for j in (1..c.len()).rev() {
                let (left, right) = c.split_at_mut(j);
                right[0].submul(a, &left[j - 1]);
                charge(&mut remaining, &right[0])?;
            }
        }
        Self::new(c)
    }

    /// Constructs the denominator `det(I − XA)` by reversing the characteristic
    /// polynomial. The empty square matrix gives one. A nonsquare matrix
    /// returns [`Error::Domain`]. The dimension is limited to 128.
    pub fn from_matrix(matrix: &Matrix<Int>) -> Result<Self> {
        if !matrix.is_square() {
            return Err(Error::Domain);
        }
        if matrix.rows() == 0 {
            return Self::new(vec![Int::ONE]);
        }
        if matrix.rows() > 128 {
            return Err(Error::ResourceLimit);
        }
        let mut c = matrix.charpoly();
        c.reverse();
        Self::new(c)
    }

    /// The denominator `P(X)`, including its unit constant term.
    pub fn polynomial(&self) -> &Poly<Int> {
        &self.polynomial
    }

    /// The number of nonzero parameters, counted with multiplicity.
    pub fn degree(&self) -> usize {
        self.polynomial.coeffs().len() - 1
    }

    // For a nonconstant denominator, find the largest r such that
    // P(X) = Q(X^r). Exponents at zero coefficients impose no condition.
    fn support_step(&self) -> usize {
        let mut r = self.degree();
        for (i, x) in self.polynomial.coeffs().iter().enumerate().skip(1) {
            if r == 1 {
                break;
            }
            if !x.is_zero() {
                r = crate::nat::u64_gcd(r as u64, i as u64) as usize;
            }
        }
        r
    }

    fn deflate(&self, r: usize) -> Result<Self> {
        Self::new(
            self.polynomial
                .coeffs()
                .iter()
                .step_by(r)
                .cloned()
                .collect(),
        )
    }

    /// Coefficients of `1/P(X)` from degree zero through `through`, inclusive.
    /// At a prime p the entry at index j is the coefficient of pʲ.
    pub fn coefficients(&self, through: usize) -> Result<Vec<Int>> {
        self.expand(through, false)
    }

    /// Power sums `sⱼ = ∑ᵢ αᵢʲ` through the given exponent, inclusive.
    /// Entry zero is the degree, excluding any zero parameters.
    pub fn power_sums(&self, through: usize) -> Result<Vec<Int>> {
        self.expand(through, true)
    }

    // Both series have denominator P. The power sums for j >= 1 have
    // generating function -XP'(X)/P(X), by logarithmic differentiation.
    fn expand(&self, through: usize, powers: bool) -> Result<Vec<Int>> {
        self.expand_with(through, powers, &[])
    }

    fn expand_with(&self, through: usize, powers: bool, numerator: &[Int]) -> Result<Vec<Int>> {
        let n = self.degree();
        if through > MAX_ORDER || through.saturating_mul(n.min(through)) > MAX_PRODUCTS {
            return Err(Error::ResourceLimit);
        }
        let c = self.polynomial.coeffs();
        // For a sparse denominator use only its nonconstant support.
        // Retain the original product bound on all requests.
        let support = if n.min(through) >= KRONECKER_THRESHOLD {
            let v: Vec<_> = (1..=n.min(through)).filter(|&i| !c[i].is_zero()).collect();
            (2 * v.len() <= n.min(through)).then_some(v)
        } else {
            None
        };
        let mut out = Vec::with_capacity(through + 1);
        out.push(if powers { Int::ZERO } else { Int::ONE });
        let mut remaining = MAX_LIMBS - 1;
        for j in 1..=through {
            let mut x = if powers && j <= n {
                -c[j].mul_u64(j as u64)
            } else {
                numerator.get(j).cloned().unwrap_or_default()
            };
            if let Some(indices) = &support {
                for &k in indices {
                    if k > j {
                        break;
                    }
                    x.submul(&c[k], &out[j - k]);
                }
            } else {
                for k in 1..=n.min(j) {
                    x.submul(&c[k], &out[j - k]);
                }
            }
            charge(&mut remaining, &x)?;
            out.push(x);
        }
        if powers {
            out[0] = Int::from(n);
        }
        Ok(out)
    }

    /// Multiplies the two local factors by taking the multiset union of
    /// their parameters.
    pub fn direct_sum(&self, rhs: &Self) -> Result<Self> {
        let degree = self.degree() + rhs.degree();
        if degree > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        Self::new(product(self.polynomial.coeffs(), rhs.polynomial.coeffs())?)
    }

    /// Substitutes χ(p) X for X in this local denominator. At a prime
    /// dividing the character modulus the resulting factor is one.
    /// A nonreal character or an index that fails [`Int::is_prime_bpsw`]
    /// gives [`Error::Domain`].
    pub fn twist(&self, chi: &super::DirichletCharacter, p: usize) -> Result<Self> {
        let value = chi.real_value(p)?;
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        match value {
            0 => Self::new(vec![Int::ONE]),
            1 => Ok(self.clone()),
            _ => {
                let mut c = self.polynomial.coeffs().to_vec();
                for x in c.iter_mut().skip(1).step_by(2) {
                    *x = x.neg();
                }
                Self::new(c)
            }
        }
    }

    /// Products of k parameters with nondecreasing indices, allowing
    /// repetition. The zeroth power has denominator `1 − X`.
    pub fn symmetric_power(&self, k: usize) -> Result<Self> {
        if self.degree() == 2 && k >= 2 {
            self.quadratic_symmetric(k)
        } else {
            self.power(k, false)
        }
    }

    /// Products of k parameters with strictly increasing indices. The
    /// zeroth power has denominator `1 − X`. For k above the degree the
    /// factor is one.
    pub fn exterior_power(&self, k: usize) -> Result<Self> {
        let n = self.degree();
        if k < n && k > n / 2 {
            self.complementary_exterior_power(n - k)
        } else {
            self.power(k, true)
        }
    }

    fn power(&self, k: usize, exterior: bool) -> Result<Self> {
        let n = self.degree();
        if k == 0 {
            return Self::new(vec![Int::ONE, -Int::ONE]);
        }
        if n == 0 || (exterior && k > n) {
            return Self::new(vec![Int::ONE]);
        }
        if k == 1 {
            return Ok(self.clone());
        }
        if n == 1 {
            let a = -&self.polynomial.coeffs()[1];
            let value = crate::Limits::new(0, 1 << 24, 0).pow(&a, k as u64)?;
            return Self::new(vec![Int::ONE, -value]);
        }
        if exterior && k == n {
            let c = self.polynomial.coeffs()[n].clone();
            return Self::new(vec![Int::ONE, if n.is_multiple_of(2) { -c } else { c }]);
        }

        // For n >= 2 the symmetric power has at least k + 1 parameters.
        if k > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        let top = if exterior { n } else { n + k - 1 };
        let mut degree = 1;
        for i in 1..=k.min(top - k) {
            degree = degree * (top + 1 - i) / i;
            if degree > MAX_DEGREE {
                return Err(Error::ResourceLimit);
            }
        }
        if (degree * k).saturating_mul(k) > MAX_PRODUCTS {
            return Err(Error::ResourceLimit);
        }

        // The j-th power sum of the transformed parameters equals e_k
        // or h_k on α₁ʲ,…,αₙʲ. Their i-th power sum is s_{ij}.
        let sums = self.power_sums(degree * k)?;
        let mut transformed = Vec::with_capacity(degree + 1);
        transformed.push(Int::from(degree));
        let mut remaining = MAX_LIMBS - 1;
        for j in 1..=degree {
            let mut x = newton(&sums, k, j, !exterior)?.swap_remove(k);
            if exterior && !k.is_multiple_of(2) {
                x = -x;
            }
            charge(&mut remaining, &x)?;
            transformed.push(x);
        }
        Self::new(newton(&transformed, degree, 1, false)?)
    }
}

// Both slices are nonempty. Preserve trailing zeros for the
// even/odd splitting used in local base change.
fn product(a: &[Int], b: &[Int]) -> Result<Vec<Int>> {
    let degree = a.len() + b.len() - 2;
    if a.len().min(b.len()) >= KRONECKER_THRESHOLD {
        let slot = packed::slot_bits(a, b);
        if u64::from(slot) * (degree + 1) as u64 <= 64 * MAX_LIMBS as u64 {
            return Ok(packed::prefix(a, b, slot, degree + 1));
        }
    }
    // Finish one coefficient at a time for short inputs or when a
    // single large parameter would exhaust the packing budget.
    let mut c = Vec::with_capacity(degree + 1);
    let mut remaining = MAX_LIMBS;
    for j in 0..=degree {
        let mut x = Int::ZERO;
        for i in j.saturating_sub(b.len() - 1)..=(a.len() - 1).min(j) {
            x.addmul(&a[i], &b[j - i]);
        }
        charge(&mut remaining, &x)?;
        c.push(x);
    }
    Ok(c)
}

// Newton identities for the denominator (−) or its reciprocal (+).
// Given the power sums of the input parameters, solve
// j cⱼ = ± Σ_{i=1}^j s_{i·stride} c_{j−i} for the powered parameters.
// These symmetric polynomials are integral in the input coefficients,
// so each of the divisions is exact even when the parameters are nonreal.
fn newton(sums: &[Int], degree: usize, stride: usize, reciprocal: bool) -> Result<Vec<Int>> {
    let mut out = Vec::with_capacity(degree + 1);
    out.push(Int::ONE);
    let mut remaining = MAX_LIMBS - 1;
    for j in 1..=degree {
        let mut x = Int::ZERO;
        for i in 1..=j {
            x.addmul(&sums[i * stride], &out[j - i]);
        }
        // Externally supplied traces need not give integral coefficients.
        let (q, r) = x.div_rem_trunc(&Int::from(j));
        if !r.is_zero() {
            return Err(Error::Domain);
        }
        charge(&mut remaining, &q)?;
        out.push(if reciprocal { q } else { -q });
    }
    Ok(out)
}

// Both public product APIs share their prime-power loop. A missing
// numerator represents one without allocating a unit at each prime.
pub(super) trait LocalExpansion {
    fn parts(&self) -> (&EulerFactor, &[Int]);

    fn visit_prime_powers(
        &self,
        p: usize,
        through: usize,
        mut visit: impl FnMut(usize, Int) -> Result<()>,
    ) -> Result<()> {
        let (denominator, numerator) = self.parts();
        // Most primes occur only to the first power. For A/P the
        // coefficient at the prime itself is A'(0) − P'(0).
        if p > through / p {
            let a = numerator.get(1);
            let b = denominator.polynomial.coeffs().get(1);
            match (a, b) {
                (Some(x), Some(y)) => visit(p, x.sub(y))?,
                (None, Some(y)) => visit(p, -y)?,
                (Some(x), None) => visit(p, x.clone())?,
                (None, None) => {}
            }
            return Ok(());
        }
        let local = denominator.expand_with(through.ilog(p) as usize, false, numerator)?;
        let mut q = 1;
        for value in local.into_iter().skip(1) {
            q *= p;
            visit(q, value)?;
        }
        Ok(())
    }
}

impl LocalExpansion for EulerFactor {
    fn parts(&self) -> (&EulerFactor, &[Int]) {
        (self, &[])
    }
}

/// Builds the multiplicative Dirichlet coefficients `a(1), …, a(through)`.
/// Index `n − 1` holds `a(n)`. A bound of zero gives an empty vector.
///
/// Calls `factor(p)` once per prime up to the bound, in increasing order,
/// stopping on the first error. The input convention is `X = p^(−s)`.
/// The size limits of [`EulerFactor`] apply.
pub fn dirichlet_coefficients(
    through: usize,
    factor: impl FnMut(usize) -> Result<EulerFactor>,
) -> Result<Vec<Int>> {
    multiplicative_table(through, factor)
}

pub(super) fn multiplicative_table<F: LocalExpansion>(
    through: usize,
    mut factor: impl FnMut(usize) -> Result<F>,
) -> Result<Vec<Int>> {
    if through > MAX_ORDER {
        return Err(Error::ResourceLimit);
    }
    if through == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![Int::ZERO; through];
    out[0] = Int::ONE;
    let mut remaining = MAX_LIMBS - 1;
    for p in primes_up_to(through as u64) {
        let p = p as usize;
        factor(p)?.visit_prime_powers(p, through, |q, value| {
            if value.is_zero() {
                return Ok(());
            }
            // Every n > 1 is reached once as m·q with q the full power of
            // its largest prime p. Entries depending on later primes are
            // still zero. Excluding p | m avoids using this same factor twice.
            for m in 2..=through / q {
                if (m >= p && m.is_multiple_of(p)) || out[m - 1].is_zero() {
                    continue;
                }
                let x = out[m - 1].mul(&value);
                charge(&mut remaining, &x)?;
                out[m * q - 1] = x;
            }
            charge(&mut remaining, &value)?;
            out[q - 1] = value;
            Ok(())
        })?;
    }
    Ok(out)
}

#[cfg(feature = "numberfield")]
impl crate::Order {
    /// Local factor of the Dedekind zeta function at a positive rational prime.
    /// Returns [`Error::Domain`] if `p` fails [`Int::is_prime_bpsw`].
    ///
    /// Each distinct prime ideal of residue degree f contributes one
    /// denominator `1 − Xᶠ`, independent of its ramification index.
    pub fn dedekind_zeta_factor(&self, p: &Int) -> Result<EulerFactor> {
        if !p.is_prime_bpsw() {
            return Err(Error::Domain);
        }
        self.zeta_factor_at_prime(p)
    }

    /// Numbers of nonzero integral ideals of each norm from 1 through
    /// `through`. Uses the same indexing as [`dirichlet_coefficients`].
    pub fn dedekind_zeta_coefficients(&self, through: usize) -> Result<Vec<Int>> {
        if self.degree() == 2 {
            let d = self.discriminant();
            return super::quadratic::sieve(through, |p| Ok(d.kronecker(&Int::from(p))));
        }
        dirichlet_coefficients(through, |p| self.zeta_factor_at_prime(&Int::from(p)))
    }

    fn zeta_factor_at_prime(&self, p: &Int) -> Result<EulerFactor> {
        if self.degree() == 2 {
            // ζ_K(s) = ζ(s) L(s, χ_D) for the field discriminant D.
            let chi = Int::from(self.discriminant().kronecker(p));
            return EulerFactor::new(vec![Int::ONE, -&chi - Int::ONE, chi]);
        }
        if self.degree() > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        let mut c = vec![Int::ONE];
        for (prime, _) in self.factor_prime(p) {
            let f = prime.residue_degree();
            let n = c.len();
            c.resize(n + f, Int::ZERO);
            for j in (0..n).rev() {
                let (left, right) = c.split_at_mut(j + f);
                right[0] -= &left[j];
            }
        }
        EulerFactor::new(c)
    }
}
