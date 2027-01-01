//! Finite exponential sums and Landau's asymptotic coefficient recovery.
use super::{
    B, Complex, DirichletZeroTable, Error, Float, Int, Interval, Result, Up, Vec, ZetaZeroTable,
    bounds, exp_bounds, finish, vec, work,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sample {
    Positive,
    Signed,
    Paired,
}

struct Spectrum<'a> {
    ordinates: &'a [Interval],
    precision: u64,
    sample: Sample,
}

impl Spectrum<'_> {
    fn exponential(&self, x: &B, w: u64) -> Result<(B, B)> {
        let zero = B::integer(0, w);
        let (mut c, mut s) = (zero.clone(), zero.clone());
        for t in self.ordinates {
            let (re, im) = exp_bounds(&zero, &bounds(t, w).mul(x)?)?;
            c = c.add(&re);
            s = s.add(&im);
        }
        if self.sample == Sample::Paired {
            // Exact reflection of a certified zero. In particular the
            // imaginary part vanishes even when the brackets are wide.
            Ok((c.add(&c), zero))
        } else {
            Ok((c, s))
        }
    }

    fn checked_exponential_sum(&self, x: &Float) -> Result<Complex<Interval>> {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(x.precision()))?;
        if x.exponent().is_some_and(|e| e.unsigned_abs() > 65536)
            || x.abs() > B::integer(1 << 30, w).lo
        {
            return Err(Error::ResourceLimit);
        }
        let (c, s) = self.exponential(&B::point(x), w)?;
        Ok(Complex::new(finish(&c, p), finish(&s, p)))
    }

    fn scale(&self, height: &Float, w: u64) -> Result<B> {
        if !height.is_finite()
            || height.is_zero()
            || height.is_sign_negative()
            || self.ordinates.last().is_some_and(|t| t.upper() > height)
            || self
                .ordinates
                .first()
                .is_some_and(|t| t.lower() < &height.neg())
        {
            return Err(Error::Domain);
        }
        if height.exponent().is_some_and(|e| e.unsigned_abs() > 65536) {
            return Err(Error::ResourceLimit);
        }
        let shift = i64::from(self.sample == Sample::Positive);
        B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(shift))?
            .neg()
            .div(&B::point(height))
    }

    fn checked_landau_sum(&self, m: u64, height: &Float) -> Result<Complex<Interval>> {
        if m < 2 {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(height.precision()))?;
        let n = B::integer(m, w);
        let scale = self
            .scale(height, w)?
            .mul(&B::at(|r| n.lo.checked_sqrt(w, r))?)?;
        let (c, s) = self.exponential(&B::at(|r| n.lo.checked_ln(w, r))?, w)?;
        Ok(Complex::new(
            finish(&scale.mul(&c)?, p),
            finish(&scale.mul(&s)?, p),
        ))
    }

    fn checked_landau_coefficients(
        &self,
        prime: usize,
        through: usize,
        height: &Float,
    ) -> Result<Vec<Complex<Interval>>> {
        if through > 256 {
            return Err(Error::ResourceLimit);
        }
        if !Int::from(prime).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(height.precision()))?;
        let base = B::integer(prime as u64, w);
        let log = B::at(|r| base.lo.checked_ln(w, r))?;
        let mut factor = self.scale(height, w)?.div(&log)?;
        let root = B::at(|r| base.lo.checked_sqrt(w, r))?;
        let zero = B::integer(0, w);
        let mut sums = vec![zero.clone(); through];
        let mut imaginary = if self.sample == Sample::Signed {
            vec![zero.clone(); through]
        } else {
            Vec::new()
        };
        if self.sample == Sample::Paired {
            factor = factor.add(&factor);
        }
        for t in self.ordinates {
            let phase = bounds(t, w).mul(&log)?;
            let (c, s) = exp_bounds(&zero, &phase)?;
            // Use point rotations. The exact multiplier has norm one,
            // so the previous error propagates unchanged. Add the new
            // interval widths after each rotation as an l1 error bound.
            let (mut x, mut y) = (B::integer(1, w), zero.clone());
            let mut error = Float::zero(w);
            for (j, sum) in sums.iter_mut().enumerate() {
                let a = x.mul(&c)?.sub(&y.mul(&s)?);
                let b = x.mul(&s)?.add(&y.mul(&c)?);
                *sum = sum.add(&a.widen(&error));
                if let Some(im) = imaginary.get_mut(j) {
                    *im = im.add(&b.widen(&error));
                }
                error =
                    error
                        .add(&a.hi.sub(&a.lo, w, Up), w, Up)
                        .add(&b.hi.sub(&b.lo, w, Up), w, Up);
                x = B::point(&a.lo);
                y = B::point(&b.lo);
            }
        }
        sums.into_iter()
            .enumerate()
            .map(|(j, v)| {
                factor = factor.mul(&root)?;
                let im = match imaginary.get(j) {
                    Some(y) => finish(&factor.mul(y)?, p),
                    None => Interval::point(Float::zero(p)),
                };
                Ok(Complex::new(finish(&factor.mul(&v)?, p), im))
            })
            .collect()
    }
}

impl ZetaZeroTable {
    fn spectrum(&self) -> Spectrum<'_> {
        Spectrum {
            ordinates: self.ordinates(),
            precision: self.precision(),
            sample: Sample::Positive,
        }
    }

    /// Enclose Σ exp(iγx) over the stored ordinates γ for a real x.
    /// In particular x = 0 gives the number of entries.
    pub fn checked_exponential_sum(&self, x: &Float) -> Result<Complex<Interval>> {
        self.spectrum().checked_exponential_sum(x)
    }

    /// Enclose −(2π√m/T) Σ exp(iγ log m), m ≥ 2. The supplied height T
    /// must be positive and at least the last interval's upper endpoint.
    /// The real part estimates Λ(m) when the ordinates sample the positive
    /// zeros through T. The enclosure covers **only the finite expression**.
    /// For a bound on the target itself, see [`Self::mangoldt_plan`].
    pub fn checked_landau_sum(&self, m: u64, height: &Float) -> Result<Complex<Interval>> {
        self.spectrum().checked_landau_sum(m, height)
    }

    /// Real Landau estimates at p, p², …, p^through divided by **log p**.
    /// The target is the unweighted logarithmic derivative coefficient
    /// (one at every prime power for ζ). Shares the trigonometric work
    /// across all powers. Requires a prime and through ≤ 256.
    ///
    /// As for [`Self::checked_landau_sum`], these intervals enclose
    /// finite sums. They do not certify the recovered coefficients.
    pub fn checked_landau_coefficients(
        &self,
        prime: usize,
        through: usize,
        height: &Float,
    ) -> Result<Vec<Interval>> {
        Ok(self
            .spectrum()
            .checked_landau_coefficients(prime, through, height)?
            .into_iter()
            .map(|z| z.re)
            .collect())
    }
}

impl DirichletZeroTable<'_> {
    fn spectrum(&self) -> Spectrum<'_> {
        let all = self.ordinates();
        let (left, right) = all.split_at(all.len() / 2);
        let paired = self.character().is_real()
            && left.len() == right.len()
            && left
                .iter()
                .rev()
                .zip(right)
                .all(|(a, b)| a.lower().neg() == *b.upper() && a.upper().neg() == *b.lower());
        let (ordinates, sample) = if paired {
            (right, Sample::Paired)
        } else {
            (all, Sample::Signed)
        };
        Spectrum {
            ordinates,
            precision: self.precision(),
            sample,
        }
    }

    /// Enclose Σ exp(iγx) over the stored signed ordinates, each once.
    /// For real characters with exactly reflected brackets the imaginary
    /// component is identically zero.
    pub fn checked_exponential_sum(&self, x: &Float) -> Result<Complex<Interval>> {
        self.spectrum().checked_exponential_sum(x)
    }

    /// Enclose −(π√m/T) Σ exp(iγ log m) for m ≥ 2 and T positive.
    /// The table must fit in [−T,T]. With a symmetric cutoff this is an
    /// asymptotic estimate of χ(m)Λ(m). The box encloses the finite sum
    /// only. For the target itself, see [`Self::mangoldt_plan`].
    pub fn checked_landau_sum(&self, m: u64, height: &Float) -> Result<Complex<Interval>> {
        self.spectrum().checked_landau_sum(m, height)
    }

    /// Complex Landau estimates at p, p², …, p^through divided by log p.
    /// The target values are χ(p), χ(p)², … . Requires a prime and
    /// through ≤ 256. As for [`Self::checked_landau_sum`], these boxes
    /// enclose finite sums only. All powers share the base rotations.
    pub fn checked_landau_coefficients(
        &self,
        prime: usize,
        through: usize,
        height: &Float,
    ) -> Result<Vec<Complex<Interval>>> {
        self.spectrum()
            .checked_landau_coefficients(prime, through, height)
    }
}
