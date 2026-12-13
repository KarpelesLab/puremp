//! Laws on nonnegative integers. Tail inversions compare the exact
//! target with a directed CDF or SF, so a jump is never interpolated.
use super::{half, num, probability, working};
use crate::{
    Error, Float, Int, Result, RoundingMode as Mode,
    special::bounds::{Bounds as B, certify},
};
use Mode::{Nearest, TowardNegative as Down, TowardPositive as Up};

/// Number of successes in n independent Bernoulli trials with probability p.
#[derive(Clone, Debug, PartialEq)]
pub struct Binomial(u64, Float);

/// Count of events in an interval with nonnegative expected count λ.
#[derive(Clone, Debug, PartialEq)]
pub struct Poisson(Float);

/// Negative binomial on counts of failures before r successes, generalized
/// to a positive real r. The success probability must satisfy 0 < p ≤ 1.
/// The mean is r (1−p)/p.
#[derive(Clone, Debug, PartialEq)]
pub struct NegativeBinomial(Float, Float);

fn ln(x: &Float, w: u64) -> Result<B> {
    B::at(|m| x.checked_ln(w, m))
}
fn lgamma(x: &Float, w: u64) -> Result<B> {
    B::at(|m| x.checked_ln_gamma(w, m))
}

fn count(n: u64, w: u64) -> Float {
    Float::from_int(&Int::from(n), w, Nearest)
}
fn successor(n: u64, w: u64) -> Float {
    count(n, w).add(&num(1, w), w, Nearest)
}

fn atom(b: bool, p: u64, log: bool) -> Float {
    if log && !b {
        Float::neg_infinity(p)
    } else {
        num(usize::from(b && !log), p)
    }
}

// A directed enclosure at w with strict probability below one may
// legitimately round to 1. Use the complementary probability for logs.
pub(super) fn log_tail(upper: bool, w: u64, tail: impl Fn(bool) -> Result<B>) -> Result<B> {
    let value = tail(upper)?;
    if value.hi > half(w) {
        let other = tail(!upper)?;
        if other.hi.is_zero() {
            return Ok(B::integer(0, w));
        }
        return Ok(B {
            lo: other.hi.neg().checked_log1p(w, Down)?,
            hi: other.lo.neg().checked_log1p(w, Up)?,
        });
    }
    if value.hi.is_zero() {
        return Ok(B::point(&Float::neg_infinity(w)));
    }
    Ok(B {
        lo: value.lo.checked_ln(w, Down)?,
        hi: value.hi.checked_ln(w, Up)?,
    })
}

fn bernoulli_terms(p: &Float, successes: &Float, failures: &Float, w: u64) -> Result<B> {
    Ok(ln(p, w)?
        .mul(&B::point(successes))?
        .add(&B::at(|m| p.neg().checked_log1p(w, m))?.mul(&B::point(failures))?))
}

// Compute small integral PMFs as products of powers. This preserves exact
// dyadic answers in directed modes, even at a rounding boundary.
fn mass(n: u64, k: u64, p: &Float, s: &Float, f: &Float, w: u64) -> Result<B> {
    let c = Int::binomial(n, k);
    let choose = B::at(|m| Ok(Float::from_int(&c, w, m)))?;
    weighted_mass(&choose, p, s, f, w)
}
fn weighted_mass(choose: &B, p: &Float, s: &Float, f: &Float, w: u64) -> Result<B> {
    let a = B::at(|m| p.checked_pow(s, w, m))?;
    let q = B::integer(1, w).sub(&B::point(p));
    choose.mul(&a)?.mul(&B {
        lo: q.lo.checked_pow(f, w, Down)?,
        hi: q.hi.checked_pow(f, w, Up)?,
    })
}

impl Binomial {
    /// Creates the distribution. Zero trials and probabilities 0 and 1 are allowed.
    pub fn new(n: u64, p: Float) -> Result<Self> {
        probability(&p, working(1, [&p])?)?;
        Ok(Self(n, p))
    }
    /// Number of trials.
    pub fn trials(&self) -> u64 {
        self.0
    }
    /// Probability of success per trial.
    pub fn probability(&self) -> &Float {
        &self.1
    }
    fn support(&self) -> (u64, u64) {
        (
            if self.1 == num(1, 1) { self.0 } else { 0 },
            if self.1.is_zero() { 0 } else { self.0 },
        )
    }
    fn mass(&self, k: u64, w: u64, log: bool) -> Result<B> {
        let s = count(k, w);
        let f = count(self.0 - k, w);
        let p = self.1.round(w, Nearest);
        if !log && k.min(self.0 - k) <= 4096 {
            return mass(self.0, k, &p, &s, &f, w);
        }
        let l = lgamma(&successor(self.0, w), w)?
            .sub(&lgamma(&successor(k, w), w)?)
            .sub(&lgamma(&successor(self.0 - k, w), w)?)
            .add(&bernoulli_terms(&p, &s, &f, w)?);
        if log { Ok(l) } else { l.exp() }
    }
    fn log_tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        log_tail(upper, w, |side| self.tail(k, w, side))
    }
    fn tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        let a = successor(k, w);
        let b = count(self.0 - k, w);
        B::at(|m| {
            if upper {
                a.checked_regularized_beta(&b, &self.1, w, m)
            } else {
                a.checked_regularized_beta_complement(&b, &self.1, w, m)
            }
        })
    }
}

impl Poisson {
    /// Constructs a distribution with the specified nonnegative rate.
    pub fn new(rate: Float) -> Result<Self> {
        working(1, [&rate])?;
        if rate.is_sign_negative() && !rate.is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self(rate))
    }
    /// Expected count.
    pub fn rate(&self) -> &Float {
        &self.0
    }
    fn support(&self) -> (u64, u64) {
        (0, if self.0.is_zero() { 0 } else { u64::MAX })
    }
    fn mass(&self, k: u64, w: u64, log: bool) -> Result<B> {
        let l = ln(&self.0, w)?
            .mul(&B::integer(k, w))?
            .sub(&B::point(&self.0.round(w, Nearest)))
            .sub(&lgamma(&successor(k, w), w)?);
        if log { Ok(l) } else { l.exp() }
    }
    fn log_tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        // P(X≤k) = Q(k+1, λ). Reuse the log-domain large argument
        // expansion when Q itself would underflow.
        if !upper && self.0 >= count(4 * w + 16, w) {
            let gamma = super::Gamma::new(successor(k, w), num(1, w))?;
            return B::at(|m| gamma.checked_logsf(&self.0, w, m));
        }
        log_tail(upper, w, |side| self.tail(k, w, side))
    }
    fn tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        let a = successor(k, w);
        B::at(|m| {
            if upper {
                a.checked_gamma_p(&self.0, w, m)
            } else {
                a.checked_gamma_q(&self.0, w, m)
            }
        })
    }
}

impl NegativeBinomial {
    /// Constructs a law with positive shape r and success probability p in (0,1].
    pub fn new(r: Float, p: Float) -> Result<Self> {
        probability(&p, working(1, [&r, &p])?)?;
        if p.is_zero() || r.is_zero() || r.is_sign_negative() {
            return Err(Error::Domain);
        }
        Ok(Self(r, p))
    }
    /// Number of successes, which can be a positive real.
    pub fn shape(&self) -> &Float {
        &self.0
    }
    /// Probability of success per trial.
    pub fn probability(&self) -> &Float {
        &self.1
    }
    fn support(&self) -> (u64, u64) {
        (0, if self.1 == num(1, 1) { 0 } else { u64::MAX })
    }
    fn mass(&self, k: u64, w: u64, log: bool) -> Result<B> {
        let p = self.1.round(w, Nearest);
        let r = self.0.round(w, Nearest);
        let f = count(k, w);
        if !log
            && r <= count(4096, w)
            && let Some(n) = r.trunc().and_then(|v| v.to_u64())
            && r == count(n, w)
            && let Some(top) = k.checked_add(n - 1)
        {
            return mass(top, k, &p, &r, &f, w);
        }
        if !log && k <= 256 {
            // Generalized binomial coefficient (r)_k / k!.
            let mut choose = B::integer(1, w);
            for j in 0..k {
                choose = choose
                    .mul(&B::point(&r).add(&B::integer(j, w)))?
                    .div(&B::integer(j + 1, w))?;
            }
            return weighted_mass(&choose, &p, &r, &f, w);
        }
        let (sum, order) = r.add_ternary(&f, w, Nearest);
        if !order.is_eq() {
            return Err(Error::ResourceLimit);
        }
        let l = lgamma(&sum, w)?
            .sub(&lgamma(&r, w)?)
            .sub(&lgamma(&successor(k, w), w)?)
            .add(&bernoulli_terms(&p, &r, &f, w)?);
        if log { Ok(l) } else { l.exp() }
    }
    fn log_tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        log_tail(upper, w, |side| self.tail(k, w, side))
    }
    fn tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        let b = successor(k, w);
        B::at(|m| {
            if upper {
                self.0
                    .checked_regularized_beta_complement(&b, &self.1, w, m)
            } else {
                self.0.checked_regularized_beta(&b, &self.1, w, m)
            }
        })
    }
}

macro_rules! discrete {
    ($name:ident, $finite:literal, $($field:tt),+) => {
        impl $name {
            fn eval(&self, k: u64, p: u64, mode: Mode, upper: Option<bool>, log: bool) -> Result<Float> {
                let w = working(p, [$(&self.$field),+])?.max(65);
                let (lo, hi) = self.support();
                if lo == hi || ($finite && k >= hi && (upper.is_some() || k > hi)) {
                    return Ok(atom(
                        match upper {
                            None => k == lo && lo == hi,
                            Some(true) => k < hi,
                            Some(false) => k >= hi,
                        },
                        p,
                        log,
                    ));
                }
                certify(w, p, mode, |w| {
                    let range = match upper {
                        None => self.mass(k, w, log)?,
                        Some(false) if log && k == 0 => self.mass(0, w, true)?,
                        Some(u) if log => self.log_tail(k,w,u)?,
                        Some(u) => self.tail(k, w, u)?,
                    };
                    Ok(Some(range))
                })
            }

            /// Correctly rounded point probability P(X = k).
            pub fn checked_pmf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, None, false)
            }
            /// Correctly rounded log point probability. Zero mass gives −∞.
            pub fn checked_logpmf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, None, true)
            }
            /// Correctly rounded cumulative probability P(X ≤ k).
            pub fn checked_cdf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, Some(false), false)
            }
            /// Correctly rounded strict upper tail P(X > k).
            pub fn checked_sf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, Some(true), false)
            }
            /// Correctly rounded log cumulative probability.
            pub fn checked_logcdf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, Some(false), true)
            }
            /// Correctly rounded log survival probability.
            pub fn checked_logsf(&self, k: u64, p: u64, mode: Mode) -> Result<Float> {
                self.eval(k, p, mode, Some(true), true)
            }

            /// Point probability P(X = k) rounded to nearest.
            pub fn pmf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_pmf(k, p, Nearest)
            }
            /// Log point probability rounded to nearest.
            pub fn logpmf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_logpmf(k, p, Nearest)
            }
            /// Cumulative probability P(X ≤ k) rounded to nearest.
            pub fn cdf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_cdf(k, p, Nearest)
            }
            /// Strict upper tail P(X > k) rounded to nearest.
            pub fn sf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_sf(k, p, Nearest)
            }
            /// Log cumulative probability rounded to nearest.
            pub fn logcdf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_logcdf(k, p, Nearest)
            }
            /// Log survival probability rounded to nearest.
            pub fn logsf(&self, k: u64, p: u64) -> Result<Float> {
                self.checked_logsf(k, p, Nearest)
            }

            /// Least support point k with P(X ≤ k) ≥ q. An unbounded endpoint
            /// or a quantile beyond u64 returns [`Error::Overflow`].
            pub fn quantile(&self, q: &Float) -> Result<u64> {
                self.invert(q, false)
            }
            /// Least support point k with P(X > k) ≤ q. Uses q directly.
            pub fn isf(&self, q: &Float) -> Result<u64> {
                self.invert(q, true)
            }
            fn invert(&self, q: &Float, upper: bool) -> Result<u64> {
                probability(q, working(1, [q])?)?;
                let (lo, hi) = self.support();
                if lo == hi || q.is_zero() || q == &num(1, 1) {
                    if lo == hi || upper != q.is_zero() {
                        return Ok(lo);
                    }
                    return if $finite { Ok(hi) } else { Err(Error::Overflow) };
                }
                // Because q is exactly representable at its stored precision,
                // rounding the CDF down or SF up preserves the comparison.
                let meets = |k| -> Result<bool> {
                    Ok(if upper {
                        self.checked_sf(k, q.precision(), Up)? <= *q
                    } else {
                        self.checked_cdf(k, q.precision(), Down)? >= *q
                    })
                };
                if meets(lo)? {
                    return Ok(lo);
                }
                let (mut a, mut b) = (lo, 1u64);
                while !meets(b)? {
                    if b == hi {
                        return Err(Error::Overflow);
                    }
                    a = b;
                    b = b.saturating_mul(2).min(hi);
                }
                while b - a > 1 {
                    let mid = a + (b - a) / 2;
                    if meets(mid)? {
                        b = mid;
                    } else {
                        a = mid;
                    }
                }
                Ok(b)
            }
        }
    }
}
discrete!(Binomial, true, 1);
discrete!(Poisson, false, 0);
discrete!(NegativeBinomial, false, 0, 1);
