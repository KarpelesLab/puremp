//! Integer arithmetic functions with a common truncation bound.

use super::{
    DirichletCharacter, EulerFactor, EulerRatio, dirichlet_coefficients,
    euler::{LocalExpansion, MAX_LIMBS, MAX_ORDER, charge, multiplicative_table},
};
use crate::{Error, Int, Limits, Result, int_roots::primes_up_to};
use alloc::{vec, vec::Vec};

mod local;
mod log_derivative;
mod mertens;
mod native;
mod power_free;
mod summatory;
#[cfg(test)]
mod tests;

use local::Operation;
pub use mertens::MertensPlan;
pub use power_free::PowerFreePlan;

/// A prefix of a formal Dirichlet series with integer coefficients.
///
/// The entries are `a(1), …, a(N)`. The series is known through N.
/// Arithmetic discards terms with index greater than N.
#[doc = include_str!("../../docs/dirichlet_series.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DirichletSeries {
    coefficients: Vec<Int>,
}

fn check_order(n: usize) -> Result<()> {
    if n > MAX_ORDER {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

// Count the new magnitude of every modified coefficient, even during
// accumulation. A large partial sum may later vanish by cancellation.
fn accumulate(
    remaining: &mut usize,
    target: &mut Int,
    a: &Int,
    b: &Int,
    subtract: bool,
) -> Result<()> {
    *remaining += target.limbs().len();
    if subtract {
        target.submul(a, b);
    } else {
        target.addmul(a, b);
    }
    charge(remaining, target)
}

impl DirichletSeries {
    /// Takes the coefficients in order from index 1. An empty prefix is valid.
    pub fn new(coefficients: Vec<Int>) -> Result<Self> {
        check_order(coefficients.len())?;
        let mut remaining = MAX_LIMBS;
        for c in &coefficients {
            charge(&mut remaining, c)?;
        }
        Ok(Self { coefficients })
    }

    /// The coefficient slice starting with a(1).
    pub fn coefficients(&self) -> &[Int] {
        &self.coefficients
    }

    /// The coefficient a(n). Returns `None` for zero or an unknown index.
    pub fn coefficient(&self, n: usize) -> Option<&Int> {
        self.coefficients.get(n.checked_sub(1)?)
    }

    /// Consumes this series without copying the coefficients.
    pub fn into_coefficients(self) -> Vec<Int> {
        self.coefficients
    }

    /// Inclusive upper bound N on known indices.
    pub fn through(&self) -> usize {
        self.coefficients.len()
    }

    /// Keeps the first `through` entries. Increasing the bound gives [`Error::Domain`].
    pub fn truncate(&self, through: usize) -> Result<Self> {
        Ok(Self {
            coefficients: self
                .coefficients
                .get(..through)
                .ok_or(Error::Domain)?
                .to_vec(),
        })
    }

    /// Unit for Dirichlet convolution, with a(1) = 1 and a(n) = 0 for n > 1.
    pub fn unit(through: usize) -> Result<Self> {
        check_order(through)?;
        let mut coefficients = vec![Int::ZERO; through];
        if let Some(first) = coefficients.first_mut() {
            *first = Int::ONE;
        }
        Ok(Self { coefficients })
    }

    /// Riemann zeta coefficients, all equal to one.
    pub fn zeta(through: usize) -> Result<Self> {
        check_order(through)?;
        Ok(Self {
            coefficients: vec![Int::ONE; through],
        })
    }

    /// Values of a real Dirichlet character, with zeros retained at nonunits.
    pub fn from_character(chi: &DirichletCharacter, through: usize) -> Result<Self> {
        check_order(through)?;
        if !chi.is_real() {
            return Err(Error::Domain);
        }
        let coefficients = (1..=through)
            .map(|n| match chi.exponent(n) {
                None => Int::ZERO,
                Some(0) => Int::ONE,
                _ => -Int::ONE,
            })
            .collect();
        Ok(Self { coefficients })
    }

    /// Coefficients of `ζ(s) ζ(s−k)`, the divisor sums `σₖ(n) = ∑_{d|n} dᵏ`.
    /// The exponent k must be at most 512.
    pub fn divisor_sigma(k: u32, through: usize) -> Result<Self> {
        super::modular::divisor_sigma(k, through)
    }

    /// Expands a multiplicative series using one local factor per prime.
    /// The callback follows the contract of [`dirichlet_coefficients`].
    pub fn from_euler_product(
        through: usize,
        factor: impl FnMut(usize) -> Result<EulerFactor>,
    ) -> Result<Self> {
        Ok(Self {
            coefficients: dirichlet_coefficients(through, factor)?,
        })
    }

    /// Expand a multiplicative series with rational local factors A(X)/P(X).
    /// Calls the callback once per prime through the inclusive bound, in order.
    pub fn from_euler_ratios(
        through: usize,
        factor: impl FnMut(usize) -> Result<EulerRatio>,
    ) -> Result<Self> {
        Ok(Self {
            coefficients: multiplicative_table(through, factor)?,
        })
    }

    fn at_prime(&self, p: usize) -> Result<EulerFactor> {
        if p > self.through() / p {
            return EulerFactor::new(vec![Int::ONE, -&self.coefficients[p - 1]]);
        }
        let order = self.through().ilog(p) as usize;
        let mut local = Vec::with_capacity(order + 1);
        local.push(Int::ONE);
        let mut q = 1;
        for _ in 0..order {
            q *= p;
            local.push(self.coefficients[q - 1].clone());
        }
        // Recover P modulo X^(order + 1) by inverting the known local series.
        EulerFactor::new(EulerFactor::new(local)?.coefficients(order)?)
    }

    /// Denominator determined by a(1), a(p), a(p²), … through the bound.
    /// Higher powers are unknown. This operation checks only the prime-power
    /// subsequence. Use [`Self::to_euler_product`] to check multiplicativity.
    ///
    /// Returns [`Error::Domain`] unless p is a prime in the table and a(1) = 1.
    pub fn euler_factor(&self, p: usize) -> Result<EulerFactor> {
        if p > self.through()
            || self.coefficients.first() != Some(&Int::ONE)
            || !Int::from(p).is_prime_bpsw()
        {
            return Err(Error::Domain);
        }
        self.at_prime(p)
    }

    /// Whether a(1) = 1 and a(mn) = a(m) a(n) for all known coprime pairs.
    /// Returns false for an empty prefix.
    pub fn is_multiplicative(&self) -> bool {
        EulerProductPlan::for_order(self.through()).matches(self)
    }

    /// Recover the local denominators in increasing prime order. Each agrees
    /// through the largest known power of its prime. Returns [`Error::Domain`]
    /// for an empty prefix, a(1) ≠ 1 or a failure of multiplicativity.
    pub fn to_euler_product(&self) -> Result<Vec<(usize, EulerFactor)>> {
        let plan = EulerProductPlan::for_order(self.through());
        if !plan.matches(self) {
            return Err(Error::Domain);
        }
        let mut factors = Vec::with_capacity(plan.primes.len());
        let mut remaining = MAX_LIMBS;
        for p in plan.primes {
            let factor = self.at_prime(p as usize)?;
            for c in factor.polynomial().coeffs() {
                charge(&mut remaining, c)?;
            }
            factors.push((p as usize, factor));
        }
        Ok(factors)
    }

    /// Dirichlet convolution `c(n) = ∑_{d|n} a(d) b(n/d)`.
    /// Unequal bounds give [`Error::Domain`].
    pub fn convolve(&self, rhs: &Self) -> Result<Self> {
        let n = self.through();
        if n != rhs.through() {
            return Err(Error::Domain);
        }
        let dense = native::dense(self);
        if dense && native::dense(rhs) {
            if let Some(series) = native::convolve(self, rhs) {
                return Ok(series);
            }
            if let Some(result) = self.local(Operation::Product(rhs)) {
                return result;
            }
        } else if dense {
            // A sparse outer operand skips whole rows of multiples.
            return rhs.general_product(self);
        }
        if core::ptr::eq(self, rhs) {
            return self.symmetric_square();
        }
        self.general_product(rhs)
    }

    // Pair (i,j) with (j,i) off the diagonal, including for wide
    // coefficients. Only i ≤ √N can contribute at or above i².
    fn symmetric_square(&self) -> Result<Self> {
        let n = self.through();
        let mut coefficients = vec![Int::ZERO; n];
        let mut remaining = MAX_LIMBS;
        for i in 1..=n.isqrt() {
            let a = &self.coefficients[i - 1];
            if a.is_zero() {
                continue;
            }
            let mut row = coefficients[i * i - 1..].iter_mut().step_by(i);
            accumulate(&mut remaining, row.next().unwrap(), a, a, false)?;
            let twice = a.mul_u64(2);
            for (c, b) in row.zip(&self.coefficients[i..]) {
                if !b.is_zero() {
                    accumulate(&mut remaining, c, &twice, b, false)?;
                }
            }
        }
        Ok(Self { coefficients })
    }

    fn general_product(&self, rhs: &Self) -> Result<Self> {
        let n = self.through();
        let mut coefficients = vec![Int::ZERO; n];
        let mut remaining = MAX_LIMBS;
        for (i, a) in self.coefficients.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            let multiples = coefficients[i..].iter_mut().step_by(i + 1);
            for (c, b) in multiples.zip(&rhs.coefficients) {
                if !b.is_zero() {
                    accumulate(&mut remaining, c, a, b, false)?;
                }
            }
        }
        Ok(Self { coefficients })
    }

    fn unit_constant(&self) -> Result<&Int> {
        let c = self.coefficients.first().ok_or(Error::Domain)?;
        if c.is_zero() {
            return Err(Error::DivisionByZero);
        }
        if !c.is_one() && !c.is_minus_one() {
            return Err(Error::Domain);
        }
        Ok(c)
    }

    /// Inverse for convolution, solving a * b = 1 by increasing index.
    /// Over the integers a(1) must be ±1. Zero gives [`Error::DivisionByZero`]
    /// and other nonunits or an empty prefix give [`Error::Domain`].
    pub fn inverse(&self) -> Result<Self> {
        let c = self.unit_constant()?;
        if native::dense(self) {
            if let Some(series) = native::inverse(self) {
                return Ok(series);
            }
            if let Some(result) = self.local(Operation::Inverse) {
                return result;
            }
        }
        self.general_inverse(c)
    }

    fn general_inverse(&self, c: &Int) -> Result<Self> {
        let n = self.through();
        let mut coefficients = vec![Int::ZERO; n];
        coefficients[0] = c.clone();
        let mut remaining = MAX_LIMBS - 1;
        for m in 1..=n / 2 {
            // b(m) is complete. Subtract a(1) a(d) b(m) from b(md) for d > 1.
            let (head, tail) = coefficients.split_at_mut(m);
            let b = &head[m - 1];
            if b.is_zero() {
                continue;
            }
            let targets = tail[m - 1..].iter_mut().step_by(m);
            for (x, a) in targets.zip(&self.coefficients[1..]) {
                if !a.is_zero() {
                    accumulate(&mut remaining, x, a, b, c.is_one())?;
                }
            }
        }
        Ok(Self { coefficients })
    }

    /// Exact normalized root for Dirichlet convolution.
    ///
    /// For degree k returns b with b(1) = 1 and bᵏ = self through [`Self::through`].
    /// Only the known prefix is tested. More terms can invalidate the root.
    /// A zero degree, an empty prefix, a(1) ≠ 1, or a nonintegral
    /// coefficient gives [`Error::Domain`]. The usual table and
    /// accumulation limits apply.
    ///
    /// ```
    /// use puremp::{Error, lfunctions::DirichletSeries};
    /// let d = DirichletSeries::divisor_sigma(0, 100)?;
    /// let zeta = DirichletSeries::zeta(100)?;
    /// assert_eq!(d.root(2)?, zeta);
    /// assert_eq!(zeta.root(2), Err(Error::Domain));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn root(&self, degree: u64) -> Result<Self> {
        self.pow_ratio(1, degree)
    }

    /// Normalized rational power for convolution, with exact integer output.
    ///
    /// The result b has b(1) = 1 and bᵠ = aᵖ through the known bound,
    /// where p is the numerator and q the denominator. The input must
    /// have a(1) = 1, even for exponent zero or an integral exponent.
    /// Use [`Self::pow`] for ordinary powers without this restriction.
    ///
    /// Returns [`Error::Domain`] for an empty or unnormalized input,
    /// q = 0 or any nonintegral coefficient, and [`Error::ResourceLimit`]
    /// when a coefficient table or intermediate exceeds the limb budget.
    pub fn pow_ratio(&self, numerator: i64, denominator: u64) -> Result<Self> {
        if denominator == 0 || self.coefficients.first() != Some(&Int::ONE) {
            return Err(Error::Domain);
        }
        let (mut g, mut b) = (numerator.unsigned_abs(), denominator);
        while b != 0 {
            (g, b) = (b, g % b);
        }
        // The gcd may be 2^63 for i64::MIN or even larger when p = 0.
        let p = (i128::from(numerator) / i128::from(g)) as i64;
        let q = denominator / g;
        if q == 1 {
            return self.pow(p);
        }
        self.power_recurrence(p, q)
    }

    /// Signed convolution power. Exponent zero gives [`Self::unit`] even for
    /// the zero series. Negative exponents require an invertible first
    /// coefficient as in [`Self::inverse`].
    pub fn pow(&self, exponent: i64) -> Result<Self> {
        let n = self.through();
        match exponent {
            0 => return Self::unit(n),
            1 => return Ok(self.clone()),
            2 => return self.convolve(self),
            -1 => return self.inverse(),
            _ => {}
        }
        if exponent < 0 {
            self.unit_constant()?;
        }
        if self.coefficients.first().is_none_or(Int::is_zero) {
            // Every nonzero product has index at least 2^exponent.
            if n == 0 || exponent as u64 > u64::from(n.ilog2()) {
                return Ok(Self {
                    coefficients: vec![Int::ZERO; n],
                });
            }
            let mut power = self.clone();
            let mut result = Self::unit(n)?;
            let mut k = exponent;
            loop {
                if k & 1 != 0 {
                    result = result.convolve(&power)?;
                }
                k >>= 1;
                if k == 0 {
                    return Ok(result);
                }
                power = power.convolve(&power)?;
            }
        }

        self.power_recurrence(exponent, 1)
    }

    fn power_recurrence(&self, numerator: i64, denominator: u64) -> Result<Self> {
        if self.coefficients[0].is_one() {
            let Some(first) = self.coefficients[1..].iter().find(|x| !x.is_zero()) else {
                return Self::unit(self.through());
            };
            // At the first nonzero index m > 1 we need q b(m) = p a(m).
            // Since gcd(p,q) = 1, reject q ∤ a(m) before building a table.
            if denominator > 1 && !first.rem_trunc(&Int::from(denominator)).is_zero() {
                return Err(Error::Domain);
            }
        }
        let omega = prime_counts(self.through());
        if native::dense(self) {
            if let Some(result) = native::power(self, numerator, denominator, &omega) {
                return result;
            }
            if let Some(result) = self.local(Operation::Power(numerator, denominator)) {
                return result;
            }
        }
        self.general_power(numerator, denominator, &omega)
    }

    // Ω counts prime factors with multiplicity. D(a)(n) = Ω(n) a(n)
    // is a derivation under convolution. For bᵠ = aᵖ solve
    // q a * D(b) = p D(a) * b, checking exact division for q > 1.
    fn general_power(&self, numerator: i64, denominator: u64, omega: &[u8]) -> Result<Self> {
        let n = self.through();
        let c = &self.coefficients[0];
        let mut coefficients = vec![Int::ZERO; n];
        coefficients[0] = Limits::new(0, 1 << 24, 0).pow(c, numerator.unsigned_abs())?;
        let mut remaining = MAX_LIMBS;
        charge(&mut remaining, &coefficients[0])?;
        let mut scaled = Vec::with_capacity(n.ilog2() as usize);
        for m in 1..=n {
            let (head, tail) = coefficients.split_at_mut(m);
            let b = &mut head[m - 1];
            if b.is_zero() {
                continue;
            }
            let count = omega[m];
            if m > 1 && !(denominator == 1 && count == 1 && c.is_one()) {
                remaining += b.limbs().len();
                *b = divide_power(b, c, count, denominator)?;
                charge(&mut remaining, b)?;
            }
            if m > n / 2 {
                continue;
            }
            // For fixed m, p Ω(d) − q Ω(m) takes at most log₂(N/m) values.
            // Scaling b(m) once per distinct weight saves repeated products.
            scaled.clear();
            let mut budget = MAX_LIMBS;
            for k in 1..=(n / m).ilog2() {
                let weight = i128::from(numerator) * i128::from(k)
                    - i128::from(denominator) * i128::from(count);
                let value = b.mul(&Int::from_i128(weight));
                charge(&mut budget, &value)?;
                scaled.push(value);
            }
            let targets = tail[m - 1..].iter_mut().step_by(m);
            for (d, x) in (2..).zip(targets) {
                let a = &self.coefficients[d - 1];
                if !a.is_zero() {
                    let index = usize::from(omega[d]) - 1;
                    accumulate(&mut remaining, x, a, &scaled[index], false)?;
                }
            }
        }
        Ok(Self { coefficients })
    }

    /// Multiplies each a(n) by χ(n). A nonreal character gives [`Error::Domain`].
    pub fn twist(&self, chi: &DirichletCharacter) -> Result<Self> {
        if !chi.is_real() {
            return Err(Error::Domain);
        }
        let coefficients = self
            .coefficients
            .iter()
            .enumerate()
            .map(|(i, x)| match chi.exponent(i + 1) {
                None => Int::ZERO,
                Some(0) => x.clone(),
                _ => -x,
            })
            .collect();
        Ok(Self { coefficients })
    }

    /// Sum of a(1), …, a(n). Returns zero for n = 0 and [`Error::Domain`] if
    /// n is above the truncation bound.
    pub fn summatory(&self, n: usize) -> Result<Int> {
        Ok(self
            .coefficients
            .get(..n)
            .ok_or(Error::Domain)?
            .iter()
            .sum())
    }

    /// All prefix sums, with the sum through n at index n−1.
    pub fn partial_sums(&self) -> Result<Vec<Int>> {
        let mut values = Vec::with_capacity(self.through());
        let mut sum = Int::ZERO;
        let mut remaining = MAX_LIMBS;
        for x in &self.coefficients {
            sum += x;
            charge(&mut remaining, &sum)?;
            values.push(sum.clone());
        }
        Ok(values)
    }

    /// The exact twisted sum ∑ a(m) χ(m) for 1 ≤ m ≤ n. For a character
    /// of order r, entry e multiplies exp(2πi e/r). As in
    /// [`DirichletCharacter::l_at_nonpositive_coefficients`], the result
    /// retains all r entries even if some roots are linearly dependent.
    pub fn twisted_summatory(&self, chi: &DirichletCharacter, n: usize) -> Result<Vec<Int>> {
        let mut sums = vec![Int::ZERO; chi.order()];
        for (i, x) in self
            .coefficients
            .get(..n)
            .ok_or(Error::Domain)?
            .iter()
            .enumerate()
        {
            if let Some(e) = chi.exponent(i + 1) {
                sums[e] += x;
            }
        }
        Ok(sums)
    }
}

// Divide by q a(1) Ω(n). For q=1 integrality follows from the
// signed power contract. For q>1 we have a(1)=1 and Ω(n)≤20,
// so q Ω(n) fits in u128 even at the largest denominator.
fn divide_power(value: &Int, first: &Int, count: u8, denominator: u64) -> Result<Int> {
    if denominator == 1 {
        return Ok(value.div_exact(&first.mul_u64(u64::from(count))));
    }
    debug_assert!(first.is_one());
    let divisor = Int::from_u128(u128::from(denominator) * u128::from(count));
    let (v, rem) = value.div_rem_trunc(&divisor);
    if !rem.is_zero() {
        return Err(Error::Domain);
    }
    Ok(v)
}

// Every prime power dividing m contributes one to Ω(m).
fn prime_counts(n: usize) -> Vec<u8> {
    let mut counts = vec![0; n + 1];
    for p in primes_up_to(n as u64) {
        let p = p as usize;
        let mut q = p;
        loop {
            for x in counts[q..].iter_mut().step_by(q) {
                *x += 1;
            }
            if q > n / p {
                break;
            }
            q *= p;
        }
    }
    counts
}

/// Reusable factorization of the indices 1 through N for Euler products.
/// Prepares all splits n = q·m, where q is the full power of n's largest
/// prime divisor and q and m are coprime. The factors can change from
/// call to call.
#[derive(Clone, Debug)]
pub struct EulerProductPlan {
    primes: Vec<u64>,
    splits: Vec<[u32; 2]>,
}

impl EulerProductPlan {
    /// Prepare a table through the inclusive bound N, at most 2²⁰.
    /// The table stores two 32-bit indices per coefficient and the primes.
    pub fn new(through: usize) -> Result<Self> {
        check_order(through)?;
        Ok(Self::for_order(through))
    }

    fn for_order(through: usize) -> Self {
        let primes = primes_up_to(through as u64);
        let mut splits = vec![[0, 0]; through];
        for &p in &primes {
            let p = p as usize;
            let mut q = p;
            loop {
                for (i, entry) in splits[q - 1..].iter_mut().step_by(q).enumerate() {
                    *entry = [q as u32, (i + 1) as u32];
                }
                if q > through / p {
                    break;
                }
                q *= p;
            }
        }
        Self { primes, splits }
    }

    // Testing a(qm) = a(q) a(m) for the stored split is sufficient.
    // Repeatedly splitting m expresses every value as a product over
    // maximal prime powers. This gives multiplicativity for all coprime pairs.
    fn matches(&self, series: &DirichletSeries) -> bool {
        let c = series.coefficients();
        c.first() == Some(&Int::ONE)
            && self
                .splits
                .iter()
                .zip(c)
                .all(|(&[q, m], x)| m <= 1 || *x == c[q as usize - 1].mul(&c[m as usize - 1]))
    }

    /// Largest index in the table.
    pub fn through(&self) -> usize {
        self.splits.len()
    }

    /// Expand one local factor per prime in ascending order.
    pub fn expand(
        &self,
        factor: impl FnMut(usize) -> Result<EulerFactor>,
    ) -> Result<DirichletSeries> {
        self.expand_local(factor)
    }

    /// Expand one rational local factor per prime in ascending order.
    pub fn expand_ratios(
        &self,
        factor: impl FnMut(usize) -> Result<EulerRatio>,
    ) -> Result<DirichletSeries> {
        self.expand_local(factor)
    }

    fn expand_local<F: LocalExpansion>(
        &self,
        mut factor: impl FnMut(usize) -> Result<F>,
    ) -> Result<DirichletSeries> {
        let mut coefficients = vec![Int::ZERO; self.through()];
        if self.through() == 0 {
            return Ok(DirichletSeries { coefficients });
        }
        let mut remaining = MAX_LIMBS - 1;
        coefficients[0] = Int::ONE;
        for &p in &self.primes {
            let p = p as usize;
            let local = factor(p)?;
            local.visit_prime_powers(p, self.through(), |q, x| {
                charge(&mut remaining, &x)?;
                coefficients[q - 1] = x;
                Ok(())
            })?;
        }
        self.fill_mixed(&mut coefficients, &mut remaining)?;
        Ok(DirichletSeries { coefficients })
    }

    // Given every prime power, recover the other coefficients in increasing
    // order. Both q and m in a nontrivial split are smaller than the index.
    fn fill_mixed(&self, coefficients: &mut [Int], remaining: &mut usize) -> Result<()> {
        for (i, &[q, m]) in self.splits.iter().enumerate() {
            if m > 1 {
                let x = coefficients[q as usize - 1].mul(&coefficients[m as usize - 1]);
                charge(remaining, &x)?;
                coefficients[i] = x;
            }
        }
        Ok(())
    }
}
