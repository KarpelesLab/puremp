//! Automatic precision selection and certified scalar roots.
use super::{Float, Interval, RoundingMode};
use crate::{Error, Result};

impl Interval {
    /// If the two finite bounds round identically, every value between
    /// them has that same rounding. Opposite signed zeros are ambiguous.
    pub fn unique_rounding(&self, bits: u64, mode: RoundingMode) -> Result<Option<Float>> {
        if bits == 0 || !self.lo.is_finite() || !self.hi.is_finite() || self.lo > self.hi {
            return Err(Error::Domain);
        }
        if bits >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let lo = self.lo.checked_round(bits, mode)?;
        let hi = self.hi.checked_round(bits, mode)?;
        Ok((lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo))
    }
}

impl Float {
    /// Certifies a rounded result by increasing the working precision
    /// of an interval computation. Each callback must enclose the *same*
    /// exact value. Rebuild constants and inputs at the supplied bit count.
    /// Working precision starts with up to 16 guard bits and doubles up
    /// to `limit` (an absolute ceiling below 2³⁰). An ambiguous final
    /// interval yields [`Error::ResourceLimit`]. Callback errors propagate.
    ///
    /// ```
    /// use puremp::{Float, Interval, Rational, RoundingMode::Nearest};
    /// let x = Float::checked_adaptive(80, Nearest, 512, |bits| {
    ///     Ok(Interval::from_rational(&Rational::from(2), bits).sqrt())
    /// })?;
    /// assert_eq!(x, Float::from_f64(2., 80, Nearest).sqrt(80, Nearest));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_adaptive(
        bits: u64,
        mode: RoundingMode,
        limit: u64,
        mut enclosure: impl FnMut(u64) -> Result<Interval>,
    ) -> Result<Self> {
        if bits == 0 {
            return Err(Error::Domain);
        }
        if limit < bits || limit >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let mut w = (bits + 16).min(limit);
        loop {
            if let Some(x) = enclosure(w)?.unique_rounding(bits, mode)? {
                return Ok(x);
            }
            if w == limit {
                return Err(Error::ResourceLimit);
            }
            w = (2 * w).min(limit);
        }
    }
}

/// A closed interval containing at least one root of a continuous function.
#[derive(Clone, Debug)]
pub struct CertifiedZero {
    /// The final bracket, of width at most the requested absolute tolerance.
    pub enclosure: Interval,
    /// True if strict monotonicity or a singleton proves uniqueness in the final bracket.
    pub unique: bool,
    /// Number of function and derivative calls, including endpoint checks.
    pub evaluations: usize,
}

fn validate(x: &Interval) -> Result<()> {
    if !x.lo.is_finite() || !x.hi.is_finite() || x.lo > x.hi {
        return Err(Error::Domain);
    }
    if x.precision() == 0 {
        return Err(Error::Domain);
    }
    if x.precision().max(x.lo.precision()).max(x.hi.precision()) >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    for endpoint in [&x.lo, &x.hi] {
        if endpoint
            .exponent()
            .is_some_and(|e| e.unsigned_abs() >= 1 << 58)
        {
            return Err(Error::Overflow);
        }
    }
    Ok(())
}

type Joint<'a> = dyn FnMut(&Interval, &Interval) -> Result<(Interval, Interval)> + 'a;
type Extension<'a> = dyn FnMut(&Interval) -> Result<Interval> + 'a;
impl Interval {
    /// Bisects a closed bracket for a continuous function. Each callback
    /// must enclose the exact image of its input. Requires a proven sign
    /// change or an exact endpoint zero. The returned interval certifies
    /// existence, even when the function has more than one root.
    ///
    /// Invalid brackets, nonpositive tolerances or nonfinite intervals
    /// give [`Error::Domain`]. An unresolved sign or exhausted precision
    /// gives [`Error::NoConvergence`]. The callback budget and a 2³⁰-bit
    /// precision ceiling give [`Error::ResourceLimit`]. Stored exponents
    /// of magnitude at least 2⁵⁸ give [`Error::Overflow`].
    pub fn bisect_root(
        &self,
        mut f: impl FnMut(&Self) -> Result<Self>,
        tolerance: &Float,
        budget: usize,
    ) -> Result<CertifiedZero> {
        self.refine_zero(&mut f, None, None, tolerance, budget)
    }

    /// Intersects a bracket with the interval Newton image
    /// `m − f(m) / derivative(bracket)` for a differentiable function.
    /// The derivative callback must enclose every derivative on the
    /// bracket. Falls back to bisection when the derivative includes
    /// zero or the Newton image fails to contract. The same sign and
    /// budget rules as [`Self::bisect_root`] apply.
    ///
    /// ```
    /// use puremp::{Float, Interval, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 128, Nearest);
    /// let range = Interval::new(f(1.), f(2.), 128);
    /// let two = Interval::point(f(2.));
    /// let r = range.newton_root(|x| Ok(x.square().sub(&two)),
    ///     |x| Ok(two.mul(x)), &f(1e-28), 32)?;
    /// assert!(r.unique && r.enclosure.contains(&f(2.).sqrt(160, Nearest)));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn newton_root(
        &self,
        mut f: impl FnMut(&Self) -> Result<Self>,
        mut derivative: impl FnMut(&Self) -> Result<Self>,
        tolerance: &Float,
        budget: usize,
    ) -> Result<CertifiedZero> {
        self.refine_zero(&mut f, Some(&mut derivative), None, tolerance, budget)
    }

    /// Interval Newton iteration with a shared evaluation of the
    /// midpoint value and derivative range. The first callback encloses
    /// f at the original endpoints. The second receives a midpoint
    /// singleton and its full bracket, and must return enclosures of
    /// f at that point and f′ **throughout the bracket**, respectively.
    ///
    /// Each joint call counts as two evaluations, even at an exact zero.
    /// All other guarantees and limits are as for [`Self::newton_root`].
    pub fn newton_root_joint(
        &self,
        mut endpoint: impl FnMut(&Self) -> Result<Self>,
        mut pair: impl FnMut(&Self, &Self) -> Result<(Self, Self)>,
        tolerance: &Float,
        budget: usize,
    ) -> Result<CertifiedZero> {
        self.refine_zero(&mut endpoint, None, Some(&mut pair), tolerance, budget)
    }

    fn refine_zero(
        &self,
        f: &mut Extension<'_>,
        mut derivative: Option<&mut Extension<'_>>,
        mut joint: Option<&mut Joint<'_>>,
        tolerance: &Float,
        budget: usize,
    ) -> Result<CertifiedZero> {
        validate(self)?;
        if !tolerance.is_finite() || tolerance.is_zero() || tolerance.is_sign_negative() {
            return Err(Error::Domain);
        }
        let p = self
            .precision
            .max(self.lo.precision())
            .max(self.hi.precision());
        let mut bracket = Self::new(
            self.lo.round(p, RoundingMode::Nearest),
            self.hi.round(p, RoundingMode::Nearest),
            p,
        );
        let mut evaluations = 0;
        let eval = |fun: &mut Extension<'_>, arg: &Self, n: &mut usize| {
            if *n >= budget {
                return Err(Error::ResourceLimit);
            }
            *n += 1;
            let y = fun(arg)?;
            validate(&y)?;
            Ok(y)
        };
        let mut left_negative = false;
        for (i, x) in [&bracket.lo, &bracket.hi].into_iter().enumerate() {
            let point = Self::point(x.clone());
            let y = eval(f, &point, &mut evaluations)?;
            if y.lo.is_zero() && y.hi.is_zero() {
                return Ok(CertifiedZero {
                    enclosure: point,
                    unique: true,
                    evaluations,
                });
            }
            if y.contains_zero() {
                return Err(Error::NoConvergence);
            }
            if i == 0 {
                left_negative = y.lo.is_sign_negative();
            } else if left_negative == y.lo.is_sign_negative() {
                return Err(Error::Domain);
            }
        }
        let mut unique = false;
        while bracket.width() > *tolerance {
            let mid = bracket.midpoint();
            if mid <= bracket.lo || mid >= bracket.hi {
                return Err(Error::NoConvergence);
            }
            let point = Self::point(mid.clone());
            let (y, mut slope) = if let Some(both) = joint.as_deref_mut() {
                if budget - evaluations < 2 {
                    return Err(Error::ResourceLimit);
                }
                evaluations += 2;
                let (value, range) = both(&point, &bracket)?;
                validate(&value)?;
                validate(&range)?;
                (value, Some(range))
            } else {
                (eval(f, &point, &mut evaluations)?, None)
            };
            if y.lo.is_zero() && y.hi.is_zero() {
                return Ok(CertifiedZero {
                    enclosure: point,
                    unique: true,
                    evaluations,
                });
            }
            if let Some(df) = derivative.as_deref_mut() {
                slope = Some(eval(df, &bracket, &mut evaluations)?);
            }
            if let Some(slope) = slope
                && let Some(step) = y.checked_div(&slope)
            {
                unique = true;
                let next = bracket.intersect(&point.sub(&step)).ok_or(Error::Domain)?;
                if next.lo > bracket.lo || next.hi < bracket.hi {
                    bracket = next;
                    continue;
                }
            }
            if y.contains_zero() {
                return Err(Error::NoConvergence);
            }
            if left_negative == y.lo.is_sign_negative() {
                bracket.lo = mid;
            } else {
                bracket.hi = mid;
            }
        }
        Ok(CertifiedZero {
            enclosure: bracket,
            unique,
            evaluations,
        })
    }
}
