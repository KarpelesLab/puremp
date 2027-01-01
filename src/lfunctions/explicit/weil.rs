//! A smooth one-sided test of the logarithmic derivative.
//! Differentiating the Hadamard product at σ removes the linear term.
use super::{B, Error, Float, Interval, Result, Up, Vec, ZetaZeroTable, bounds, finish, vec, work};
use crate::{complex::certified::mul, int_roots::primes_up_to, lfunctions::DirichletSeries};

/// Test function h(x) = x^k exp(−(σ−1/2)x)/k! for x ≥ 0, zero for x < 0.
/// Its transform at a zero ρ is (σ−ρ)^(−k−1). Use [`Self::compare`] to
/// enclose the same infinite sum from primes and from zeros.
///
/// Requires `interval` and `lfunctions`. All precision arguments are in
/// bits, from 1 through 8160. Invalid parameters give [`Error::Domain`]
/// and size limits give [`Error::ResourceLimit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeilKernel {
    sigma: u32,
    power: u32,
}

/// Components of the zeta explicit formula for a [`WeilKernel`].
/// The two infinite-sum enclosures use independent remainder bounds.
#[derive(Clone, Debug)]
pub struct WeilComparison {
    /// Contribution of the poles of the completed zeta function at 0 and 1.
    pub poles: Interval,
    /// Positive contribution of the gamma factor, subtracted from the poles.
    pub archimedean: Interval,
    /// Weighted von Mangoldt sum through the chosen cutoff.
    pub primes: Interval,
    /// Upper bound for the nonnegative omitted prime-power sum.
    pub prime_tail: Float,
    /// Contribution of the supplied zeros and their conjugates.
    pub zeros: Interval,
    /// Absolute bound for the remaining zeros, including possible off-line zeros.
    pub zero_tail: Float,
}

impl WeilComparison {
    /// Enclosure of the infinite prime sum using the arithmetic remainder.
    pub fn arithmetic(&self) -> Interval {
        let p = self.primes.precision();
        Interval::new(
            self.primes.lower().clone(),
            self.primes.upper().add(&self.prime_tail, p, Up),
            p,
        )
    }

    /// Enclosure of the same quantity from the poles, gamma factor and zeros.
    pub fn spectral(&self) -> Interval {
        self.poles
            .sub(&self.archimedean)
            .sub(&self.zeros)
            .add(&Interval::new(
                self.zero_tail.neg(),
                self.zero_tail.clone(),
                self.zeros.precision(),
            ))
    }

    /// Intersection of the two enclosures. Disjoint results would signal
    /// an inconsistency and give [`Error::NoConvergence`].
    pub fn intersection(&self) -> Result<Interval> {
        self.arithmetic()
            .intersect(&self.spectral())
            .ok_or(Error::NoConvergence)
    }
}

pub(super) fn pow(a: &B, n: u32) -> Result<B> {
    if n == 0 {
        return Ok(B::integer(1, a.lo.precision()));
    }
    let mut v = a.clone();
    for j in (0..n.ilog2()).rev() {
        v = v.mul(&v)?;
        if n >> j & 1 != 0 {
            v = v.mul(a)?;
        }
    }
    Ok(v)
}

pub(super) fn sqrt(x: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: x.lo.checked_sqrt(w, super::Down)?,
        hi: x.hi.checked_sqrt(w, Up)?,
    })
}

impl WeilKernel {
    /// Integer σ in 2..=256 and power k in 1..=256. The zero sum is
    /// absolutely convergent for every supported pair.
    pub fn new(sigma: u32, power: u32) -> Result<Self> {
        if sigma < 2 || power == 0 {
            return Err(Error::Domain);
        }
        if sigma > 256 || power > 256 {
            return Err(Error::ResourceLimit);
        }
        Ok(Self { sigma, power })
    }

    /// Real evaluation point σ.
    pub fn sigma(&self) -> u32 {
        self.sigma
    }

    /// Polynomial degree k of the test function.
    pub fn power(&self) -> u32 {
        self.power
    }

    /// σ^(−n) + (σ−1)^(−n), where n = k+1.
    pub fn pole_term(&self, p: u64) -> Result<Interval> {
        let w = work(p)?;
        let one = B::integer(1, w);
        let term = |x| one.div(&pow(&B::integer(x, w), self.power + 1)?);
        Ok(finish(
            &term(self.sigma as u64)?.add(&term(self.sigma as u64 - 1)?),
            p,
        ))
    }

    /// Gamma-factor contribution Σ_{j≥0} (σ+2j)^(−k−1).
    pub fn archimedean_term(&self, p: u64) -> Result<Interval> {
        self.gamma_term(0, p)
    }

    pub(super) fn gamma_term(&self, parity: usize, p: u64) -> Result<Interval> {
        let w = work(p)?;
        let n = self.power + 1;
        let exponent = B::integer(n as u64, w).lo;
        let shift = B::integer(self.sigma as u64 + parity as u64, w)
            .lo
            .checked_ldexp(-1)?;
        let sum = B::at(|m| {
            exponent
                .checked_hurwitz_zeta(&shift, w, m)?
                .checked_ldexp(-i64::from(n))
        })?;
        Ok(finish(&sum, p))
    }

    /// Σ Λ(m) (log m)^k / (k! m^σ) for 1 ≤ m ≤ through ≤ 2²⁰.
    pub fn prime_sum(&self, through: usize, p: u64) -> Result<Interval> {
        Ok(self.prime_sums(through, self.power, p)?.remove(0))
    }

    /// Finite prime sums for consecutive powers from this kernel's
    /// power through `last_power` inclusive. Reuses every prime logarithm.
    pub fn prime_sums(&self, through: usize, last_power: u32, p: u64) -> Result<Vec<Interval>> {
        self.sums(through, None, last_power, p)
    }

    /// Finite sum with the same weight, replacing Λ(p^j) by
    /// b(p^j) log p from [`DirichletSeries::log_derivative_coefficients`].
    /// The zeta tail bound does not apply to arbitrary series.
    pub fn series_sum(&self, series: &DirichletSeries, p: u64) -> Result<Interval> {
        Ok(self.series_sums(series, self.power, p)?.remove(0))
    }

    /// As [`Self::series_sum`] for each power through `last_power` inclusive.
    /// The logarithmic derivative coefficients are computed once.
    pub fn series_sums(
        &self,
        series: &DirichletSeries,
        last_power: u32,
        p: u64,
    ) -> Result<Vec<Interval>> {
        work(p)?;
        self.count(last_power)?;
        self.sums(
            series.through(),
            Some(&series.log_derivative_coefficients()?),
            last_power,
            p,
        )
    }

    pub(super) fn count(&self, last: u32) -> Result<usize> {
        if last < self.power {
            return Err(Error::Domain);
        }
        Self::new(self.sigma, last)?;
        Ok((last - self.power + 1) as usize)
    }

    fn sums(
        &self,
        through: usize,
        coefficients: Option<&[crate::Int]>,
        last: u32,
        p: u64,
    ) -> Result<Vec<Interval>> {
        let w = work(p)?;
        let mut totals = vec![B::integer(0, w); self.count(last)?];
        let factorials = self.terms(through, last, w, |j, x, weight| {
            let total = &mut totals[j];
            if let Some(b) = coefficients {
                let value = &b[x - 1];
                *total = total.add(&weight.mul(&B::at(|m| Ok(Float::from_int(value, w, m)))?)?);
            } else {
                *total = total.add(weight);
            }
            Ok(())
        })?;
        totals
            .into_iter()
            .zip(factorials)
            .map(|(sum, f)| Ok(finish(&sum.div(&f)?, p)))
            .collect()
    }

    // Supply unnormalized weights to the accumulators. Only the final
    // sums need division by k!, returned once for each requested power.
    pub(super) fn terms(
        &self,
        through: usize,
        last: u32,
        w: u64,
        mut add: impl FnMut(usize, usize, &B) -> Result<()>,
    ) -> Result<Vec<B>> {
        if through == 0 {
            return Err(Error::Domain);
        }
        if through > 1 << 20 {
            return Err(Error::ResourceLimit);
        }
        let n = through as u64;
        let num = |x| B::integer(x, w);
        let mut factorial = num(1);
        for i in 2..=self.power {
            factorial = factorial.mul(&num(i as u64))?;
        }
        let mut factorials = vec![factorial];
        for i in self.power + 1..=last {
            factorials.push(factorials.last().unwrap().mul(&num(i as u64))?);
        }
        for prime in primes_up_to(n) {
            // Each prime needs one logarithm, including all its powers.
            let base = num(prime);
            let log = B::at(|m| base.lo.checked_ln(w, m))?;
            let step = num(1).div(&pow(&base, self.sigma)?)?;
            let mut term = pow(&log, self.power + 1)?.mul(&step)?;
            let (mut j, mut x) = (1, prime);
            loop {
                let mut weight = if j == 1 {
                    term.clone()
                } else {
                    term.mul(&pow(&num(j), self.power)?)?
                };
                add(0, x as usize, &weight)?;
                if last > self.power {
                    // Moving from k to k+1 multiplies by log(p^j).
                    let step = if j == 1 {
                        log.clone()
                    } else {
                        log.mul(&num(j))?
                    };
                    for i in 1..factorials.len() {
                        weight = weight.mul(&step)?;
                        add(i, x as usize, &weight)?;
                    }
                }
                if x > n / prime {
                    break;
                }
                x *= prime;
                j += 1;
                term = term.mul(&step)?;
            }
        }
        Ok(factorials)
    }

    /// Upper bound on the omitted nonnegative prime sum after through ≥ 1.
    /// Uses Λ(m) ≤ log m and integrates the majorant on each unit interval.
    pub fn prime_tail_bound(&self, through: usize, p: u64) -> Result<Float> {
        let w = work(p)?;
        if through == 0 {
            return Err(Error::Domain);
        }
        if through > 1 << 20 {
            return Err(Error::ResourceLimit);
        }
        let num = |x| B::integer(x, w);
        let n = self.power + 1;
        let a = num(self.sigma as u64 - 1);
        let t = num(through as u64);
        let mut log = B::at(|m| t.lo.checked_ln(w, m))?;
        if log.mul(&num(self.sigma as u64))?.lo < num(n as u64).lo {
            // Before the peak, log x + log(1+1/N) ≥ log m on
            // [m−1,m] for m>N. Otherwise the unshifted weight decreases.
            log = B::at(|m| num(through as u64 + 1).lo.checked_ln(w, m))?;
        }
        let d = log.mul(&a)?;
        let mut poly = num(1);
        for j in (1..=n).rev() {
            poly = num(1).add(&poly.mul(&d)?.div(&num(j as u64))?);
        }
        let denominator = pow(&a, n + 1)?.mul(&pow(&t, self.sigma - 1)?)?;
        Ok(poly.mul(&num(n as u64))?.div(&denominator)?.hi.round(p, Up))
    }

    /// Sum 2 Re(σ−1/2−iγ)^(−k−1) over stored positive ordinates γ.
    pub fn zero_sum(&self, table: &ZetaZeroTable) -> Result<Interval> {
        Ok(self.zero_sums(table, self.power)?.remove(0))
    }

    /// Zero transforms for each power through `last_power` inclusive.
    /// All transforms share the same complex reciprocal at each ordinate.
    pub fn zero_sums(&self, table: &ZetaZeroTable, last_power: u32) -> Result<Vec<Interval>> {
        let p = table.precision;
        Ok(self
            .spectral_sums(&table.ordinates, last_power, p)?
            .into_iter()
            .map(|(re, _)| finish(&re.add(&re), p))
            .collect())
    }

    pub(super) fn spectral_sums(
        &self,
        ordinates: &[Interval],
        last: u32,
        p: u64,
    ) -> Result<Vec<(B, B)>> {
        let count = self.count(last)?;
        let n = self.power + 1;
        let w = (work(p)? + u64::from(last + 1) / 2).min(8192);
        let a = B::integer(2 * u64::from(self.sigma) - 1, w).div(&B::integer(2, w))?;
        let square = a.mul(&a)?;
        let mut sums = vec![(B::integer(0, w), B::integer(0, w)); count];
        for t in ordinates {
            let b = bounds(t, w);
            let norm = square.add(&super::square(&b)?);
            let z = (a.div(&norm)?, b.div(&norm)?);
            let mut v = z.clone();
            for j in (0..n.ilog2()).rev() {
                v = mul(&v, &v)?;
                if n >> j & 1 != 0 {
                    v = mul(&v, &z)?;
                }
            }
            sums[0].0 = sums[0].0.add(&v.0);
            sums[0].1 = sums[0].1.add(&v.1);
            if count > 1 {
                // Track a disk about the lower corner. Multiplication
                // by the true z scales the radius by |z|. The new
                // rectangle's two widths bound the additional error.
                let modulus = B::integer(1, w).div(&sqrt(&norm, w)?)?.hi;
                let mut radius = Float::zero(w);
                for sum in &mut sums[1..] {
                    radius = radius
                        .add(&v.0.hi.sub(&v.0.lo, w, Up), w, Up)
                        .add(&v.1.hi.sub(&v.1.lo, w, Up), w, Up)
                        .checked_mul(&modulus, w, Up)?;
                    v = mul(&(B::point(&v.0.lo), B::point(&v.1.lo)), &z)?;
                    sum.0 = sum.0.add(&v.0.widen(&radius));
                    sum.1 = sum.1.add(&v.1.widen(&radius));
                }
            }
        }
        Ok(sums)
    }

    /// Bound all remaining nontrivial zeros by 2 R^((k+1)/2), using
    /// [`ZetaZeroTable::remaining_reciprocal_mass`]. This also covers
    /// gaps, possible off-line zeros and multiplicities. A successful
    /// [`ZetaZeroTable::certify_through`] can tighten this further.
    pub fn zero_tail_bound(&self, table: &ZetaZeroTable) -> Result<Float> {
        let p = table.precision;
        let w = work(p)?;
        let r = B::point(&table.mass(w)?.hi);
        Ok(self
            .tail(&r, table.complete_through())?
            .checked_ldexp(1)?
            .round(p, Up))
    }

    pub(super) fn tail(&self, r: &B, complete: Option<&Float>) -> Result<Float> {
        let w = r.lo.precision();
        let n = self.power + 1;
        let mut cap = r.clone();
        if let Some(t) = complete {
            // Each omitted ordinate exceeds t, hence |σ−ρ|² ≥ 1+t².
            let one = B::integer(1, w);
            let h = B::point(t);
            let limit = one.div(&one.add(&h.mul(&h)?))?;
            if limit.hi < cap.hi {
                cap = B::point(&limit.hi);
            }
        }
        let mut v = r.mul(&pow(&cap, (n - 2) / 2)?)?;
        if n % 2 == 1 {
            v = v.mul(&sqrt(&cap, w)?)?;
        }
        Ok(v.hi)
    }

    /// Compare both sides of the zeta explicit formula. Each side
    /// encloses the infinite weighted von Mangoldt sum independently.
    pub fn compare(&self, table: &ZetaZeroTable, through: usize) -> Result<WeilComparison> {
        Ok(self.compare_powers(table, through, self.power)?.remove(0))
    }

    /// Compare both sides for all powers from [`Self::power`] through
    /// `last_power` inclusive, with one reciprocal-mass calculation.
    pub fn compare_powers(
        &self,
        table: &ZetaZeroTable,
        through: usize,
        last_power: u32,
    ) -> Result<Vec<WeilComparison>> {
        let p = table.precision;
        let primes = self.prime_sums(through, last_power, p)?;
        let zeros = self.zero_sums(table, last_power)?;
        let mass = B::point(&table.mass(work(p)?)?.hi);
        (self.power..=last_power)
            .zip(primes.into_iter().zip(zeros))
            .map(|(power, (primes, zeros))| {
                let kernel = Self { power, ..*self };
                Ok(WeilComparison {
                    primes,
                    prime_tail: kernel.prime_tail_bound(through, p)?,
                    poles: kernel.pole_term(p)?,
                    archimedean: kernel.archimedean_term(p)?,
                    zeros,
                    zero_tail: kernel
                        .tail(&mass, table.complete_through())?
                        .checked_ldexp(1)?
                        .round(p, Up),
                })
            })
            .collect()
    }
}

impl ZetaZeroTable {
    pub(super) fn mass(&self, w: u64) -> Result<B> {
        let num = |x| B::integer(x, w);
        let gamma = B::at(|m| Float::checked_euler_gamma(w, m))?;
        let log = B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(2)?.checked_ln(w, m))?;
        let mut r = num(1).add(&gamma.sub(&log).div(&num(2))?);
        let quarter = num(1).div(&num(4))?;
        for t in &self.ordinates {
            let x = bounds(t, w);
            r = r.sub(&num(1).div(&quarter.add(&x.mul(&x)?))?);
        }
        if r.hi.is_sign_negative() {
            return Err(Error::NoConvergence);
        }
        if r.lo.is_sign_negative() {
            r.lo = Float::zero(w);
        }
        Ok(r)
    }

    /// Remaining sum R of Re(1/ρ) over nontrivial zeta zeros after
    /// removing the stored conjugate pairs. The full sum equals ξ′(1)/ξ(1).
    ///
    /// By symmetry, each omitted conjugate pair on the line contributes
    /// ≥ 1/(1+γ²), and a quartet off the line contributes ≥ 2/(1+γ²).
    /// For σ ≥ 2, |σ−ρ|² ≥ 1+γ². Thus the sum of |σ−ρ|^(−2) over
    /// omitted zeros is ≤ 2R and each inverse square is ≤ R.
    pub fn remaining_reciprocal_mass(&self) -> Result<Interval> {
        Ok(finish(&self.mass(work(self.precision)?)?, self.precision))
    }
}
