//! Generalized Stieltjes constants from a common Euler–Maclaurin
//! expansion of ζ(1+z,a)−1/z. Keep (−1)^j j! times each coefficient
//! so the output is already in the conventional normalization.
use crate::{
    Error, Float, Int, Rational, Result, RoundingMode, rational::bernoulli::bernoulli_coefficients,
    special::bounds::Bounds as B,
};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::{vec, vec::Vec};

fn offset(a: &Float) -> Result<Rational> {
    if !a.is_finite() || a.is_zero() || a.is_sign_negative() {
        return Err(Error::Domain);
    }
    if a.precision() > 8192 || a.exponent().unwrap().unsigned_abs() > 65536 {
        return Err(Error::ResourceLimit);
    }
    a.to_rational().ok_or(Error::ResourceLimit)
}

fn log(x: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: x.lo.checked_ln(w, Down)?,
        hi: x.hi.checked_ln(w, Up)?,
    })
}

fn power(x: &B, j: usize) -> Result<B> {
    debug_assert!(j > 0);
    let mut v = x.clone();
    for i in (0..j.ilog2()).rev() {
        v = v.mul(&v)?;
        if j >> i & 1 != 0 {
            v = v.mul(x)?;
        }
    }
    Ok(v)
}

// Advance to the kth Bernoulli correction. At k=1 multiply the
// series by 1+z. Thereafter combine (1+z/(2k−2))(1+z/(2k−1)) to
// use one division per entry. Descending updates retain the two
// lower coefficients needed by the quadratic factor.
fn advance(row: &mut [B], k: u64) -> Result<()> {
    // For n ≤ 256 and w ≤ 8192, k < 2048. Every integer multiplier
    // and divisor fits in one word. The left operand sets the precision.
    let (a, b) = (2 * k - 2, 2 * k - 1);
    let divisor = B::integer(a * b, 32);
    for j in (1..row.len()).rev() {
        let r = j as u64;
        let mut change = row[j - 1].mul(&B::integer((a + b) * r, 32))?;
        if k > 1 {
            if j > 1 {
                change = change.sub(&row[j - 2].mul(&B::integer(r * (r - 1), 32))?);
            }
            change = change.div(&divisor)?;
        }
        row[j] = row[j].sub(&change);
    }
    Ok(())
}

fn enclose(a: &Rational, first: usize, n: usize, w: u64) -> Result<Vec<B>> {
    let one = B::integer(1, w);
    let offset = B::at(|r| Ok(Float::from_rational(a, w, r)))?;
    let factorial = Int::factorial(n as u64);
    // For high derivatives a larger Cauchy circle offsets most of
    // the factorial loss. Pick a power of two near n/8 so the rescaling
    // is exact. The explicit remainder below decides sufficiency.
    let log_radius = u64::from(n.max(1).ilog2().saturating_sub(3));
    let radius = 1 << log_radius;
    let loss = u64::from(factorial.bit_len()).saturating_sub(n as u64 * log_radius);
    let terms = ((w + loss).div_ceil(6) + 4).max(radius);
    let shift = terms + 8;
    let mut sums = vec![B::integer(0, w); n + 1 - first];
    // The finite terms are (ln x)^j / x. For a single high order,
    // avoid generating all preceding powers at each x.
    for i in 0..shift {
        let x = offset.add(&B::integer(i, w));
        let mut term = one.div(&x)?;
        if n == 0 {
            sums[0] = sums[0].add(&term);
        } else {
            let l = log(&x, w)?;
            if first > 0 {
                term = term.mul(&power(&l, first)?)?;
            }
            for (j, sum) in sums.iter_mut().enumerate() {
                if j != 0 {
                    term = term.mul(&l)?;
                }
                *sum = sum.add(&term);
            }
        }
    }
    let t = offset.add(&B::integer(shift, w));
    let l = log(&t, w)?;
    let half = one.div(&t.add(&t))?;
    let indices: Vec<_> = (0..=n + 1).map(|i| B::integer(i as u64, w)).collect();
    let mut row = Vec::with_capacity(n + 1);
    let mut term = one.clone();
    for j in 0..=n {
        let next = term.mul(&l)?;
        if j >= first {
            // Half the endpoint plus the analytic part of the integral.
            let value = term.mul(&half)?.sub(&next.div(&indices[j + 1])?);
            sums[j - first] = sums[j - first].add(&value);
        }
        row.push(term);
        term = next;
    }

    // The kth correction is B_{2k}/(2k) t^(−2k) times
    // exp(−z ln t) ∏_{h=1}^{2k−1} (1+z/h).
    let inverse_square = one.div(&t.mul(&t)?)?;
    let mut factor = one;
    for (i, c) in bernoulli_coefficients(terms).enumerate() {
        let k = i as u64 + 1;
        advance(&mut row, k)?;
        factor = factor.mul(&inverse_square)?;
        let weight = B::at(|r| Ok(Float::from_rational(&c, w, r)))?.mul(&factor)?;
        for (sum, x) in sums.iter_mut().zip(&row[first..]) {
            *sum = sum.add(&x.mul(&weight)?);
        }
        if k == terms {
            // On |z|=r, |(1+z)_{2k}|/(2k)! ≤ binom(2k+r,r).
            // Integrating x^(−1−2k+r) gives t^(r−2k)/(2k−r).
            // The weight includes t^(−2k)/(2k), and 2k/(2k−r) ≤ 2.
            // Cauchy's bound for the jth derivative adds j!/r^j.
            let binomial = Int::binomial(2 * k + radius, radius);
            let mut power = t.hi.clone();
            for _ in 0..log_radius {
                power = power.checked_mul(&power, w, Up)?;
            }
            let mut error = weight
                .magnitude()
                .checked_mul(&power, w, Up)?
                .checked_mul(&Float::from_int(&binomial, w, Up), w, Up)?
                .checked_ldexp(1)?;
            if first != 0 {
                error = error
                    .checked_mul(&Float::from_int(&factorial, w, Up), w, Up)?
                    .checked_ldexp(-((n as u64 * log_radius) as i64))?;
            }
            for (j, sum) in sums.iter_mut().enumerate() {
                if j != 0 {
                    error = error
                        .checked_mul(&indices[j].hi, w, Up)?
                        .checked_ldexp(-(log_radius as i64))?;
                }
                *sum = sum.widen(&error);
            }
        }
    }
    Ok(sums)
}

fn evaluate(a: &Rational, n: u64, through: bool, p: u64, mode: RoundingMode) -> Result<Vec<Float>> {
    if p == 0 || !a.is_positive() {
        return Err(Error::Domain);
    }
    if n > 256 || p > 8160 || a.numerator().bit_len().max(a.denominator().bit_len()) > 131072 {
        return Err(Error::ResourceLimit);
    }
    if n == 0 && *a == Rational::ONE {
        return Ok(vec![Float::checked_euler_gamma(p, mode)?]);
    }
    // Reserve headroom for cancellation against (ln t)^(n+1)/(n+1).
    let base = (p + 40 + 3 * n / 2).clamp(48, 8192);
    let first = if through { 0 } else { n as usize };
    // At a tiny offset γ₀(a) = 1/a + γ − Σ a/(k(k+a)), k≥1.
    // For a<1/4 the residual lies strictly between 0 and 1, since
    // 1/2<γ<1 and ζ(2)<2. If 1/a is exactly a p-bit breakpoint and
    // the next breakpoint is farther than one, round an interior
    // representative. This handles exact midpoints as well as ties
    // in directed modes, even thousands of bits below the leading term.
    let tiny = if first == 0 && a.denominator().bit_len() > a.numerator().bit_len() + p as u32 + 2 {
        let (lead, exact) = Float::from_rational_ternary(&a.recip(), p + 1, Down);
        exact.is_eq().then(|| lead.round(p + 2, Down).next_up())
    } else {
        None
    };
    for extra in [0, 64, 256, 1024, 4096] {
        let w = (base + extra).min(8192);
        let mut sums = enclose(a, first, n as usize, w)?;
        if let Some(above) = &tiny {
            sums[0] = B::point(above);
        }
        let rounded: Option<Vec<_>> = sums
            .into_iter()
            .map(|s| {
                let x = s.lo.round(p, mode);
                let y = s.hi.round(p, mode);
                (x == y && x.is_sign_negative() == y.is_sign_negative()).then_some(x)
            })
            .collect();
        if let Some(values) = rounded {
            return Ok(values);
        }
        if w == 8192 {
            break;
        }
    }
    Err(Error::ResourceLimit)
}

impl Float {
    // Internal series arithmetic can consume the original enclosures
    // directly. The caller controls refinement for the entire expression.
    #[cfg(feature = "complex")]
    pub(crate) fn stieltjes_bounds(a: &Rational, n: usize, w: u64) -> Result<Vec<B>> {
        debug_assert!(a.is_positive() && n <= 256 && (48..=8192).contains(&w));
        enclose(a, 0, n, w)
    }

    /// Correctly rounded nth Stieltjes constant γₙ = γₙ(1). Order zero
    /// gives Euler's constant. For the sign and factorial convention
    /// and the work limits see [`Self::checked_generalized_stieltjes`].
    pub fn checked_stieltjes(n: u64, p: u64, mode: RoundingMode) -> Result<Self> {
        Self::checked_generalized_stieltjes_rational(n, &Rational::ONE, p, mode)
    }

    /// Correctly rounded Stieltjes constants γ₀ through γₙ inclusive.
    /// See [`Self::checked_generalized_stieltjes_constants`].
    pub fn checked_stieltjes_constants(n: u64, p: u64, mode: RoundingMode) -> Result<Vec<Self>> {
        Self::checked_generalized_stieltjes_constants_rational(n, &Rational::ONE, p, mode)
    }

    /// Correctly rounded generalized Stieltjes constant γₙ(a) for a = self.
    /// The Laurent expansion is ζ(1+z,a) = 1/z + ∑ γⱼ(a) (−z)ʲ/j!.
    /// In particular γ₀(a) = −ψ(a).
    ///
    /// The offset must be positive and finite and the requested precision
    /// must be positive. Otherwise returns [`Error::Domain`]. Supports
    /// n ≤ 256 and at most 8192 working bits including guards. A floating
    /// offset may have up to 8192 bits and stored exponent magnitude
    /// at most 65536. An exact rational offset supports up to 131072 bits
    /// per component. Excessive work and unresolved rounding give
    /// [`Error::ResourceLimit`].
    pub fn checked_generalized_stieltjes(
        &self,
        n: u64,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::checked_generalized_stieltjes_rational(n, &offset(self)?, p, mode)
    }

    /// Correctly rounded γ₀(a) through γₙ(a) inclusive for a = self.
    /// The orders share one Euler–Maclaurin expansion and one Taylor
    /// recurrence. See [`Self::checked_generalized_stieltjes`] for limits.
    pub fn checked_generalized_stieltjes_constants(
        &self,
        n: u64,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Self>> {
        Self::checked_generalized_stieltjes_constants_rational(n, &offset(self)?, p, mode)
    }

    /// Like [`Self::checked_generalized_stieltjes`] with a positive
    /// exact rational offset.
    pub fn checked_generalized_stieltjes_rational(
        n: u64,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Ok(evaluate(a, n, false, p, mode)?.pop().unwrap())
    }

    /// Like [`Self::checked_generalized_stieltjes_constants`] with a
    /// positive exact rational offset.
    ///
    /// ```
    /// use puremp::{Float, Rational, RoundingMode::Nearest};
    /// let a: Rational = "1/3".parse()?;
    /// let values = Float::checked_generalized_stieltjes_constants_rational(4, &a, 100, Nearest)?;
    /// assert_eq!(values.len(), 5);
    /// assert_eq!(values[1].to_f64(), -3.25955751591791);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_generalized_stieltjes_constants_rational(
        n: u64,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Self>> {
        evaluate(a, n, true, p, mode)
    }
}
