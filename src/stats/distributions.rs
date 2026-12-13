//! Continuous distributions with real degrees of freedom. Inverses work
//! with the smaller probability throughout, including in extreme tails.
use super::{Normal, half, num, probability, top, working};
use crate::{Error, Float, Int, Result, RoundingMode::Nearest};

impl Normal {
    /// Inverse survival probability. Reflection preserves tiny probabilities.
    pub fn isf(&self, q: &Float, precision: u64) -> Result<Float> {
        Ok(-Self::new(self.mean.neg(), self.std_dev.clone())?.quantile(q, precision)?)
    }
}

/// Student's t distribution centered at zero with unit scale.
#[derive(Debug, Clone, PartialEq)]
pub struct StudentT(Float);
/// Chi-squared distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct ChiSquared(Float);
/// Fisher–Snedecor F distribution with numerator and denominator degrees of freedom.
#[derive(Debug, Clone, PartialEq)]
pub struct FisherF(Float, Float);

fn degrees(v: &Float) -> Result<()> {
    working(1, [v])?;
    if v.is_zero() || v.is_sign_negative() {
        return Err(Error::Domain);
    }
    if top(v).unwrap().abs() > 65536 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

fn ln_beta(a: &Float, b: &Float, w: u64) -> Result<Float> {
    Ok(
        a.checked_ln_gamma(w, Nearest)? + b.checked_ln_gamma(w, Nearest)?
            - (a + b).checked_ln_gamma(w, Nearest)?,
    )
}

// P = I_{x/(x+y)}(a,b). Compute the smaller argument directly so
// rounding a fraction near one cannot erase the opposite tail.
fn beta_tail(a: &Float, b: &Float, x: &Float, y: &Float, upper: bool, w: u64) -> Result<Float> {
    if x > y {
        return beta_tail(b, a, y, x, !upper, w);
    }
    let z = x / (x + y);
    if upper {
        a.regularized_beta_complement(b, &z, w)
    } else {
        a.regularized_beta(b, &z, w)
    }
}

impl StudentT {
    /// Creates a Student distribution for finite positive degrees of freedom.
    pub fn new(df: Float) -> Result<Self> {
        degrees(&df)?;
        Ok(Self(df))
    }
    /// Degrees of freedom.
    pub fn df(&self) -> &Float {
        &self.0
    }
    fn work(&self, x: &Float, p: u64) -> Result<u64> {
        working(p, [&self.0, x])
    }
    fn tail(&self, x: &Float, upper: bool, w: u64) -> Result<Float> {
        let v = self.0.round(w, Nearest);
        let a = &v * half(w);
        let z = x.mul(x, w, Nearest);
        let small = beta_tail(&a, &half(w), &v, &z, false, w)? * half(w);
        Ok(if x.is_sign_negative() == upper {
            num(1, w) - small
        } else {
            small
        })
    }
    fn density(&self, x: &Float, w: u64) -> Result<Float> {
        let v = self.0.round(w, Nearest);
        let h = half(w);
        let a = &v * &h;
        let log = -ln_beta(&a, &h, w)?
            - v.checked_ln(w, Nearest)? * &h
            - (a + h) * (x.mul(x, w, Nearest) / v).checked_log1p(w, Nearest)?;
        log.checked_exp(w, Nearest)
    }
}

impl ChiSquared {
    /// Creates a chi-squared distribution for finite positive degrees of freedom.
    pub fn new(df: Float) -> Result<Self> {
        degrees(&df)?;
        Ok(Self(df))
    }
    /// Degrees of freedom.
    pub fn df(&self) -> &Float {
        &self.0
    }
    fn work(&self, x: &Float, p: u64) -> Result<u64> {
        working(p, [&self.0, x])
    }
    fn tail(&self, x: &Float, upper: bool, w: u64) -> Result<Float> {
        let a = &self.0 * half(w);
        let z = x * half(w);
        if upper {
            a.gamma_q(&z, w)
        } else {
            a.gamma_p(&z, w)
        }
    }
    fn density(&self, x: &Float, w: u64) -> Result<Float> {
        let a = &self.0 * half(w);
        if x.is_zero() {
            return Ok(origin(&a, half(w), w));
        }
        let z = x * half(w);
        let log =
            (&a - num(1, w)) * z.checked_ln(w, Nearest)? - z - a.checked_ln_gamma(w, Nearest)?;
        Ok(log.checked_exp(w, Nearest)? * half(w))
    }
}

impl FisherF {
    /// Creates an F distribution for finite positive degrees of freedom.
    pub fn new(numerator: Float, denominator: Float) -> Result<Self> {
        degrees(&numerator)?;
        degrees(&denominator)?;
        Ok(Self(numerator, denominator))
    }
    /// Numerator and denominator degrees of freedom.
    pub fn df(&self) -> (&Float, &Float) {
        (&self.0, &self.1)
    }
    fn work(&self, x: &Float, p: u64) -> Result<u64> {
        working(p, [&self.0, &self.1, x])
    }
    fn tail(&self, x: &Float, upper: bool, w: u64) -> Result<Float> {
        let a = &self.0 * half(w);
        let b = &self.1 * half(w);
        beta_tail(&a, &b, &(&a * x), &b, upper, w)
    }
    fn density(&self, x: &Float, w: u64) -> Result<Float> {
        let a = &self.0 * half(w);
        let b = &self.1 * half(w);
        if x.is_zero() {
            return Ok(origin(&a, num(1, w), w));
        }
        let z = &a * x / &b;
        let log = &a * z.checked_ln(w, Nearest)?
            - x.checked_ln(w, Nearest)?
            - (&a + &b) * z.checked_log1p(w, Nearest)?
            - ln_beta(&a, &b, w)?;
        log.checked_exp(w, Nearest)
    }
}

fn origin(a: &Float, at_one: Float, w: u64) -> Float {
    let one = num(1, w);
    if a < &one {
        Float::infinity(w)
    } else if a == &one {
        at_one
    } else {
        Float::zero(w)
    }
}

// First bracket in exponent space. This also works for probabilities
// far below the smallest positive f64. Then bisect a single binade.
fn invert(
    target: &Float,
    upper: bool,
    w: u64,
    tail: impl Fn(&Float) -> Result<Float>,
) -> Result<Float> {
    let before = |x: &Float| -> Result<bool> {
        let v = tail(x)?;
        Ok(if upper { v > *target } else { v < *target })
    };
    let power = |e| Float::from_int_exp(&Int::ONE, e, w, Nearest);
    let up = before(&power(0))?;
    let (mut l, mut r) = if up { (0, 1) } else { (-1, 0) };
    while before(&power(if up { r } else { l }))? == up {
        if r >= 65536 || l <= -65536 {
            return Err(Error::ResourceLimit);
        }
        if up {
            l = r;
            r *= 2;
        } else {
            r = l;
            l *= 2;
        }
    }
    while r - l > 1 {
        let m = l + (r - l) / 2;
        if before(&power(m))? {
            l = m;
        } else {
            r = m;
        }
    }
    let (mut lo, mut hi) = (power(l), power(r));
    let h = half(w);
    for _ in 0..w {
        let m = (&lo + &hi) * &h;
        if m == lo || m == hi {
            break;
        }
        if before(&m)? {
            lo = m;
        } else {
            hi = m;
        }
    }
    Ok((lo + hi) * h)
}

macro_rules! distribution {
    ($name:ident,$symmetric:literal) => {
        impl $name {
            /// Probability density, including the right-hand limit at zero for positive support.
            pub fn pdf(&self, x: &Float, p: u64) -> Result<Float> {
                let w = self.work(x, p)?;
                if !$symmetric && x.is_sign_negative() && !x.is_zero() {
                    return Ok(Float::zero(p));
                }
                Ok(self.density(x, w)?.round(p, Nearest))
            }
            fn evaluate(&self, x: &Float, p: u64, upper: bool) -> Result<Float> {
                let w = self.work(x, p)?;
                if !$symmetric && (x.is_zero() || x.is_sign_negative()) {
                    return Ok(if upper { num(1, p) } else { Float::zero(p) });
                }
                Ok(self.tail(x, upper, w)?.round(p, Nearest))
            }
            /// Cumulative probability P(X ≤ x).
            pub fn cdf(&self, x: &Float, p: u64) -> Result<Float> {
                self.evaluate(x, p, false)
            }
            /// Survival probability P(X > x), without subtracting a near-unit CDF.
            pub fn sf(&self, x: &Float, p: u64) -> Result<Float> {
                self.evaluate(x, p, true)
            }
            /// Inverse CDF for q in `[0, 1]`. Endpoints return the limits of the support.
            pub fn quantile(&self, q: &Float, p: u64) -> Result<Float> {
                self.inverse(q, p, false)
            }
            /// Inverse survival function for q in `[0, 1]`.
            pub fn isf(&self, q: &Float, p: u64) -> Result<Float> {
                self.inverse(q, p, true)
            }
            fn inverse(&self, q: &Float, p: u64, upper: bool) -> Result<Float> {
                let mut w = self.work(q, p)?;
                let q = probability(q, w)?;
                if $symmetric && q == half(w) {
                    return Ok(Float::zero(p));
                }
                let flip = q > half(w);
                let t = if flip { num(1, w) - q } else { q };
                let right = upper ^ flip;
                if t.is_zero() {
                    return Ok(if right {
                        Float::infinity(p)
                    } else if $symmetric {
                        Float::neg_infinity(p)
                    } else {
                        Float::zero(p)
                    });
                }
                // Near the median the Student quantile can lose as many
                // leading bits as the distance of q to one half.
                if $symmetric && let Some(e) = top(&(half(w) - &t)) {
                    w = working(w.saturating_add(e.unsigned_abs() as u64), [])?;
                }
                let x = invert(&t, $symmetric || right, w, |x| {
                    self.tail(x, $symmetric || right, w)
                })?;
                Ok(if $symmetric && !right { -x } else { x }.round(p, Nearest))
            }
        }
    };
}
distribution!(StudentT, true);
distribution!(ChiSquared, false);
distribution!(FisherF, false);

mod checked;
pub use checked::{Beta, Cauchy, Gamma, LogNormal, Logistic, Pareto, Weibull};
