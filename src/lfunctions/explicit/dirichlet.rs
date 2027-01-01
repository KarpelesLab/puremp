//! Signed zero tables and both sides of the explicit formula for χ.
use super::{
    B, Complex, Error, Float, Interval, Result, Up, Vec, WeilKernel, bounds, finish, valid,
    verify_brackets, work,
};
use crate::lfunctions::{DirichletCharacter, complex_l::root_of_unity};
use alloc::borrow::Cow;
use core::cell::OnceCell;

/// Certified critical-line ordinates of a primitive Dirichlet character.
/// Heights can be positive or negative. Each stored ordinate contributes
/// once. In general χ and its conjugate have different positive zeros.
#[derive(Clone, Debug)]
pub struct DirichletZeroTable<'a> {
    chi: Cow<'a, DirichletCharacter>,
    ordinates: Vec<Interval>,
    precision: u64,
    complete_through: Option<Float>,
}

impl<'a> DirichletZeroTable<'a> {
    /// Isolate all critical-line zeros in the supplied window. See
    /// [`DirichletCharacter::hardy_z_zeros`] for work and accuracy limits.
    pub fn isolate(
        chi: &'a DirichletCharacter,
        window: &Interval,
        tolerance: &Float,
        budget: usize,
    ) -> Result<Self> {
        let precision = valid(window)?;
        let ordinates = chi.hardy_z_zeros(window, tolerance, budget)?;
        Ok(Self {
            chi: Cow::Borrowed(chi),
            ordinates,
            precision,
            complete_through: None,
        })
    }

    /// Verify a nonempty, sorted list of up to 8192 disjoint brackets.
    /// Each must certify a sign change and exclude zero from the derivative
    /// range. No assumption is made about gaps in the table.
    pub fn from_brackets(chi: &'a DirichletCharacter, brackets: &[Interval]) -> Result<Self> {
        let precision = verify_brackets(
            brackets,
            |t| chi.checked_hardy_z_interval(t),
            |t| chi.checked_hardy_z_derivative_interval(t),
        )?;
        Ok(Self {
            chi: Cow::Borrowed(chi),
            ordinates: brackets.to_vec(),
            precision,
            complete_through: None,
        })
    }

    /// Character whose zeros were certified.
    pub fn character(&self) -> &DirichletCharacter {
        &self.chi
    }

    /// Keep the certificates independently of the original character.
    /// The ordinate buffer is moved without copying or recertification.
    pub fn into_owned(self) -> DirichletZeroTable<'static> {
        DirichletZeroTable {
            chi: Cow::Owned(self.chi.into_owned()),
            ordinates: self.ordinates,
            precision: self.precision,
            complete_through: self.complete_through,
        }
    }

    /// Sum a real weight over the stored signed ordinates, each once.
    /// The callback must enclose the weight on the whole bracket.
    pub fn checked_weighted_sum(
        &self,
        weight: impl FnMut(&Interval) -> Result<Interval>,
    ) -> Result<Interval> {
        super::weighted_sum(self.ordinates(), self.precision, weight)
    }

    /// Enclosures in increasing order, with both signs of height allowed.
    pub fn ordinates(&self) -> &[Interval] {
        &self.ordinates
    }

    /// Precision used for the output intervals.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Check that all zeros in the full strip for |Im ρ| ≤ height are
    /// accounted for. Uses [`DirichletCharacter::critical_strip_zero_count`].
    /// Failure to match the count leaves earlier certificates intact.
    pub fn certify_through(&mut self, height: &Float, budget: usize) -> Result<bool> {
        if !height.is_finite() || height.is_sign_negative() || height.is_zero() {
            return Err(Error::Domain);
        }
        let window = Interval::new(height.neg(), height.clone(), height.precision());
        let all = self.chi.critical_strip_zero_count(&window, budget)?;
        let known = self
            .ordinates
            .iter()
            .filter(|z| z.lower() >= window.lower() && z.upper() <= height)
            .count();
        if known != all {
            return Ok(false);
        }
        if self
            .complete_through
            .as_ref()
            .is_none_or(|old| old < height)
        {
            self.complete_through = Some(height.clone());
        }
        Ok(true)
    }

    /// Highest symmetric cutoff certified by [`Self::certify_through`].
    pub fn complete_through(&self) -> Option<&Float> {
        self.complete_through.as_ref()
    }

    // For the completed function F, reflection about 1/2 implies
    // Re(F′/F)(2) = Σ Re(1/(2−ρ)). The real Hadamard constant
    // cancels by reflection, including for nonreal characters.
    // The completed principal function needs both polynomial factors.
    fn mass(&self, w: u64) -> Result<B> {
        let chi = self.character();
        let num = |x| B::integer(x, w);
        let two = num(2);
        let s = Complex::new(B::integer(2, 2).lo, Float::zero(1));
        let mut total = B::at(|m| {
            let value = chi.checked_complex_l_log_derivative(&s, w.min(8160), m)?;
            Ok(value.re.round(w, m))
        })?;
        let log_q = B::at(|m| num(chi.modulus() as u64).lo.checked_ln(w, m))?;
        let log_pi = B::at(|m| Float::checked_pi(w, m)?.checked_ln(w, m))?;
        let mut psi = B::at(|m| Float::checked_euler_gamma(w, m))?.neg();
        if chi.parity() == 1 {
            psi = psi
                .add(&two)
                .sub(&B::at(|m| two.lo.checked_ln(w, m)?.checked_ldexp(1))?);
        }
        total = total.add(&log_q.sub(&log_pi).add(&psi).div(&two)?);
        if chi.modulus() == 1 {
            total = total.add(&num(3).div(&two)?);
        }
        // Re(1/(2−(1/2+iγ))) = 6/(9+4γ²).
        for t in &self.ordinates {
            let h = bounds(t, w);
            let square = super::square(&h)?;
            total = total.sub(&num(6).div(&num(9).add(&num(4).mul(&square)?))?);
        }
        if total.hi.is_sign_negative() {
            return Err(Error::NoConvergence);
        }
        if total.lo.is_sign_negative() {
            total.lo = Float::zero(w);
        }
        Ok(total)
    }

    /// Sum of Re(1/(2−ρ)) over all omitted nontrivial zeros with
    /// multiplicities. Each term dominates |σ−ρ|^(−2) for σ ≥ 2.
    pub fn remaining_reciprocal_mass(&self) -> Result<Interval> {
        Ok(finish(&self.mass(work(self.precision)?)?, self.precision))
    }
}

/// Arithmetic and spectral terms for a primitive Dirichlet L-function.
/// The tail bounds control the complex modulus, hence either component.
#[derive(Clone, Debug)]
pub struct DirichletWeilComparison {
    /// Pole contribution, zero except at conductor one.
    pub poles: Interval,
    /// Archimedean term with the character's parity shift.
    pub archimedean: Interval,
    /// Finite weighted prime sum with the factor χ(m).
    pub primes: Complex<Interval>,
    /// Bound on the missing prime powers.
    pub prime_tail: Float,
    /// Finite transform sum at all signed ordinates in the table.
    pub zeros: Complex<Interval>,
    /// Bound on all omitted zeros.
    pub zero_tail: Float,
}

impl DirichletWeilComparison {
    /// Enclose the infinite sum from the prime powers.
    pub fn arithmetic(&self) -> Complex<Interval> {
        let e = Interval::new(
            self.prime_tail.neg(),
            self.prime_tail.clone(),
            self.prime_tail.precision(),
        );
        Complex::new(self.primes.re.add(&e), self.primes.im.add(&e))
    }

    /// Enclose the same complex quantity using the zeros.
    pub fn spectral(&self) -> Complex<Interval> {
        let e = Interval::new(
            self.zero_tail.neg(),
            self.zero_tail.clone(),
            self.zero_tail.precision(),
        );
        Complex::new(
            self.poles
                .sub(&self.archimedean)
                .sub(&self.zeros.re)
                .add(&e),
            e.sub(&self.zeros.im),
        )
    }

    /// Intersect the componentwise enclosures from both sides.
    pub fn intersection(&self) -> Result<Complex<Interval>> {
        let (a, b) = (self.arithmetic(), self.spectral());
        Ok(Complex::new(
            a.re.intersect(&b.re).ok_or(Error::NoConvergence)?,
            a.im.intersect(&b.im).ok_or(Error::NoConvergence)?,
        ))
    }
}

impl WeilKernel {
    /// Finite prime sum weighted by χ(m). Shares one logarithm per prime
    /// and caches small-order roots of unity across primes and powers.
    pub fn character_prime_sum(
        &self,
        chi: &DirichletCharacter,
        through: usize,
        p: u64,
    ) -> Result<Complex<Interval>> {
        let w = work(p)?;
        let mut re = B::integer(0, w);
        let mut im = B::integer(0, w);
        let cache = (0..chi.order().min(256))
            .map(|_| OnceCell::new())
            .collect::<Vec<_>>();
        let factorial = self.terms(through, w, |n, weight| {
            let Some(e) = chi.exponent(n) else {
                return Ok(());
            };
            if e == 0 {
                re = re.add(&weight);
            } else if e * 2 == chi.order() {
                re = re.sub(&weight);
            } else {
                let phase = || root_of_unity(e as u64, chi.order() as u64, w);
                let uncached;
                let v = if let Some(cell) = cache.get(e) {
                    cell.get_or_init(phase).as_ref().map_err(|err| *err)?
                } else {
                    uncached = phase()?;
                    &uncached
                };
                re = re.add(&weight.mul(&v.0)?);
                im = im.add(&weight.mul(&v.1)?);
            }
            Ok(())
        })?;
        Ok(Complex::new(
            finish(&re.div(&factorial)?, p),
            finish(&im.div(&factorial)?, p),
        ))
    }

    /// Transform of all stored signed ordinates. No automatic reflection.
    pub fn character_zero_sum(&self, table: &DirichletZeroTable<'_>) -> Result<Complex<Interval>> {
        let p = table.precision;
        let (re, im) = self.spectral_sum(&table.ordinates, p)?;
        Ok(Complex::new(finish(&re, p), finish(&im, p)))
    }

    /// Compare Σ χ(m) Λ(m) (log m)^k / (k! m^σ) against the
    /// signed zero sum with both tails bounded. A table with gaps is
    /// valid. [`DirichletZeroTable::certify_through`] can reduce the error.
    pub fn compare_character(
        &self,
        table: &DirichletZeroTable<'_>,
        through: usize,
    ) -> Result<DirichletWeilComparison> {
        let p = table.precision;
        let w = work(p)?;
        let primes = self.character_prime_sum(table.character(), through, p)?;
        let mass = table.mass(w)?;
        Ok(DirichletWeilComparison {
            primes,
            prime_tail: self.prime_tail_bound(through, p)?,
            poles: if table.chi.modulus() == 1 {
                self.pole_term(p)?
            } else {
                Interval::point(Float::zero(p))
            },
            archimedean: self.gamma_term(table.chi.parity(), p)?,
            zeros: self.character_zero_sum(table)?,
            zero_tail: self
                .tail(&B::point(&mass.hi), table.complete_through())?
                .round(p, Up),
        })
    }
}
