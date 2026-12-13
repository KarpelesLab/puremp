//! Laws on nonnegative integers. Tail inversions compare the exact
//! target with a directed CDF or SF, so a jump is never interpolated.
use super::{half, num, probability, working};
use crate::{
    Error, Float, Int, Result, RoundingMode as Mode,
    special::bounds::{Bounds as B, certify},
};
use Mode::{Nearest, TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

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

        }
        discrete_methods!($name,$finite);
    };
}

macro_rules! discrete_methods {
    ($name:ident,$finite:literal) => {
        impl $name {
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
                    return if $finite {
                        Ok(hi)
                    } else {
                        Err(Error::Overflow)
                    };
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
                let (mut a, mut b) = (lo, lo + 1);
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
    };
}
discrete!(Binomial, true, 1);
discrete!(Poisson, false, 0);
discrete!(NegativeBinomial, false, 0, 1);

/// Number of failures before the first success in independent trials
/// with success probability 0 < p ≤ 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometric(Float);

impl Geometric {
    /// Constructs a geometric law on counts starting at zero.
    pub fn new(p: Float) -> Result<Self> {
        probability(&p, working(1, [&p])?)?;
        if p.is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self(p))
    }
    /// Success probability.
    pub fn probability(&self) -> &Float {
        &self.0
    }
    fn support(&self) -> (u64, u64) {
        (0, if self.0 == num(1, 1) { 0 } else { u64::MAX })
    }

    fn mass(&self, k: u64, w: u64, log: bool) -> Result<B> {
        if k == 0 {
            return if log {
                ln(&self.0, w)
            } else {
                Ok(B::point(&self.0.round(w, Nearest)))
            };
        }
        if log {
            return Ok(ln(&self.0, w)?.add(&self.log_tail(k - 1, w, true)?));
        }
        self.tail(k - 1, w, true)?
            .mul(&B::point(&self.0.round(w, Nearest)))
    }

    fn log_tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        let log = B::at(|m| self.0.neg().checked_log1p(w, m))?.mul(&B::point(&successor(k, w)))?;
        if upper {
            Ok(log)
        } else {
            Ok(B {
                lo: log.hi.checked_log1mexp(w, Down)?,
                hi: log.lo.checked_log1mexp(w, Up)?,
            })
        }
    }

    fn tail(&self, k: u64, w: u64, upper: bool) -> Result<B> {
        let one = B::integer(1, w);
        let failure = one.sub(&B::point(&self.0.round(w, Nearest)));
        let n = successor(k, w);
        let sf = B {
            lo: failure.lo.checked_pow(&n, w, Down)?,
            hi: failure.hi.checked_pow(&n, w, Up)?,
        };
        if upper {
            Ok(sf)
        } else if sf.hi == one.hi {
            // Subtraction would lose a very small cumulative probability.
            let log = self.log_tail(k, w, true)?;
            Ok(B {
                lo: log.lo.checked_expm1(w, Down)?,
                hi: log.hi.checked_expm1(w, Up)?,
            }
            .neg())
        } else {
            Ok(one.sub(&sf))
        }
    }

    /// Samples by discrete inversion at a random interior probability.
    pub fn sample(&self, precision: u64, rng: &mut impl crate::RandomSource) -> Result<u64> {
        let w = working(precision, [&self.0])?;
        self.quantile(&super::sample::open_unit(w, rng))
    }
}
discrete!(Geometric, false, 0);

/// Number of marked items in a simple random sample without replacement.
/// Exact sums and sampling permit a support of at most 4097 points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hypergeometric {
    population: u64,
    successes: u64,
    draws: u64,
}

fn exact_probability(a: &Int, b: &Int, log: bool, p: u64, mode: Mode) -> Result<Float> {
    let w = working(p, [])?;
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    if a.is_zero() || a == b {
        return Ok(atom(a == b, p, log));
    }
    let ratio =
        |x: &Int, p, m| Float::from_rational(&crate::Rational::new(x.clone(), b.clone()), p, m);
    if !log {
        return Ok(ratio(a, p, mode));
    }
    let flip = a.mul_u64(2) > *b;
    let delta = if flip { b - a } else { a.clone() };
    let r = crate::Rational::new(delta, b.clone());
    certify(w, p, mode, |w| {
        Ok(Some(B::at(|m| {
            if flip {
                let opposite = if m == Down { Up } else { Down };
                Float::from_rational(&r, w, opposite)
                    .neg()
                    .checked_log1p(w, m)
            } else {
                Float::from_rational(&r, w, m).checked_ln(w, m)
            }
        })?))
    })
}

impl Hypergeometric {
    /// Creates a distribution with successes and draws each at most the population.
    pub fn new(population: u64, successes: u64, draws: u64) -> Result<Self> {
        if successes > population || draws > population {
            return Err(Error::Domain);
        }
        Ok(Self {
            population,
            successes,
            draws,
        })
    }
    /// Population size.
    pub fn population(&self) -> u64 {
        self.population
    }
    /// Number of marked items.
    pub fn successes(&self) -> u64 {
        self.successes
    }
    /// Sample size.
    pub fn draws(&self) -> u64 {
        self.draws
    }
    fn support(&self) -> (u64, u64) {
        (
            self.draws.saturating_sub(self.population - self.successes),
            self.draws.min(self.successes),
        )
    }
    // Exchange draws and marked items, then if needed count marked
    // items in the complement. The reduced support starts at zero.
    fn reduce(&self) -> Result<(u64, u64, bool)> {
        let small = self.draws.min(self.successes);
        let large = self.draws.max(self.successes);
        let result = if small <= self.population - large {
            (small, large, false)
        } else {
            (self.population - large, small, true)
        };
        if result.0 > 4096 {
            return Err(Error::ResourceLimit);
        }
        Ok(result)
    }
    fn eval(&self, k: u64, p: u64, mode: Mode, upper: Option<bool>, log: bool) -> Result<Float> {
        working(p, [])?;
        let (lo, hi) = self.support();
        if k < lo || k > hi || lo == hi || (k == hi && upper.is_some()) {
            return Ok(atom(
                match upper {
                    None => k == lo && lo == hi,
                    Some(u) => u == (k < lo),
                },
                p,
                log,
            ));
        }
        let (n, s, reverse) = self.reduce()?;
        let f = self.population - s;
        let k = if reverse { s - k } else { k };
        let denominator = Int::binomial(self.population, n);
        let numerator = if let Some(upper) = upper {
            // Sum directly up to k (up to k-1 on the reflected support).
            let stop = if reverse { k - 1 } else { k };
            let mut term = Int::binomial(f, n);
            let mut total = term.clone();
            for i in 0..stop {
                term = term
                    .mul_u64(s - i)
                    .mul_u64(n - i)
                    .div_exact(&Int::from(i + 1).mul_u64(f - n + i + 1));
                total += &term;
            }
            if upper ^ reverse {
                &denominator - total
            } else {
                total
            }
        } else {
            Int::binomial(s, k).mul(&Int::binomial(f, n - k))
        };
        exact_probability(&numerator, &denominator, log, p, mode)
    }
    /// Samples without replacement using bounded integer draws. The
    /// resolution is exact for uniform random bytes. Precision must be positive.
    pub fn sample(&self, precision: u64, rng: &mut impl crate::RandomSource) -> Result<u64> {
        working(precision, [])?;
        let (n, s, reverse) = self.reduce()?;
        let mut k = 0;
        for i in 0..n {
            k += u64::from(super::inference::below(self.population - i, rng)? < s - k);
        }
        Ok(if reverse { s - k } else { k })
    }
}
discrete_methods!(Hypergeometric, true);

/// Counts in mutually exclusive categories over independent trials.
/// Probabilities are kept as integer weights with a common denominator.
/// Use [`Self::from_weights`] for ratios such as one third.
#[derive(Clone, Debug)]
pub struct Multinomial {
    trials: u64,
    weights: Vec<Int>,
    total: Int,
}

impl Multinomial {
    /// Constructs from nonnegative probabilities whose binary values
    /// sum to exactly one. At least one category is required.
    pub fn new(trials: u64, probabilities: Vec<Float>) -> Result<Self> {
        let law = Self::from_weights(trials, &probabilities)?;
        let hi = Float::checked_sum(&probabilities, 1, Up)?;
        let lo = Float::checked_sum(&probabilities, 1, Down)?;
        if hi != num(1, 1) || lo != hi {
            return Err(Error::Domain);
        }
        Ok(law)
    }

    /// Normalizes finite nonnegative weights exactly. The span from the
    /// smallest stored exponent to the highest leading bit must fit in
    /// 65,536 bits. At least one weight must be positive.
    pub fn from_weights(trials: u64, weights: &[Float]) -> Result<Self> {
        working(1, weights)?;
        if weights.iter().any(|x| x.is_sign_negative() && !x.is_zero()) {
            return Err(Error::Domain);
        }
        let low = weights
            .iter()
            .filter_map(Float::exponent)
            .min()
            .ok_or(Error::Domain)?;
        let mut total = Int::ZERO;
        let mut values = Vec::with_capacity(weights.len());
        for x in weights {
            let Some(exp) = x.exponent() else {
                values.push(Int::ZERO);
                continue;
            };
            let shift = (exp - low) as u64;
            if shift + x.precision() > 65536 {
                return Err(Error::ResourceLimit);
            }
            let k = Int::from(x.significand().unwrap().clone()).mul_2k(shift);
            total += &k;
            values.push(k);
        }
        let mut law = Self {
            trials,
            weights: values,
            total,
        };
        law.simplify();
        Ok(law)
    }

    fn simplify(&mut self) {
        let common = self
            .weights
            .iter()
            .fold(self.total.clone(), |g, k| g.gcd(k));
        if common != Int::ONE {
            self.total = self.total.div_exact(&common);
            for v in &mut self.weights {
                *v = v.div_exact(&common);
            }
        }
    }

    /// Number of draws from the categorical law.
    pub fn trials(&self) -> u64 {
        self.trials
    }

    /// Number of categories including any with zero probability.
    pub fn categories(&self) -> usize {
        self.weights.len()
    }

    /// Probability of the zero-based category, rounded to nearest.
    pub fn probability(&self, index: usize, p: u64) -> Result<Float> {
        let weight = self.weights.get(index).ok_or(Error::Domain)?;
        exact_probability(weight, &self.total, false, p, Nearest)
    }

    /// Category probabilities individually rounded to nearest. Their
    /// rounded values can have a sum slightly different from one.
    pub fn probabilities(&self, p: u64) -> Result<Vec<Float>> {
        self.weights
            .iter()
            .map(|k| exact_probability(k, &self.total, false, p, Nearest))
            .collect()
    }

    fn eval(&self, counts: &[u64], p: u64, mode: Mode, log: bool) -> Result<Float> {
        working(p, [])?;
        if counts.len() != self.weights.len() {
            return Err(Error::Domain);
        }
        if counts.iter().try_fold(0u64, |s, &n| s.checked_add(n)) != Some(self.trials)
            || counts
                .iter()
                .zip(&self.weights)
                .any(|(&n, w)| n > 0 && w.is_zero())
        {
            return Ok(atom(false, p, log));
        }
        if self.total == Int::ONE {
            return Ok(atom(true, p, log));
        }
        if self.trials > 65536 || self.trials * u64::from(self.total.bit_len()) > 1 << 22 {
            return Err(Error::ResourceLimit);
        }
        let mut left = self.trials;
        let mut numerator = Int::ONE;
        for (&n, k) in counts.iter().zip(&self.weights) {
            if n > 0 {
                numerator = numerator.mul(&Int::binomial(left, n)).mul(&k.pow(n));
                left -= n;
            }
        }
        exact_probability(&numerator, &self.total.pow(self.trials), log, p, mode)
    }
    /// Correctly rounded joint probability of a count vector. An incorrect
    /// total has zero mass. Exact evaluation permits up to 65,536 trials
    /// with at most 2²² bits in the estimated powered denominator.
    pub fn checked_pmf(&self, counts: &[u64], p: u64, mode: Mode) -> Result<Float> {
        self.eval(counts, p, mode, false)
    }
    /// Correctly rounded log probability. Zero mass yields −∞.
    pub fn checked_logpmf(&self, counts: &[u64], p: u64, mode: Mode) -> Result<Float> {
        self.eval(counts, p, mode, true)
    }
    /// Joint mass rounded to nearest.
    pub fn pmf(&self, counts: &[u64], p: u64) -> Result<Float> {
        self.checked_pmf(counts, p, Nearest)
    }
    /// Joint log mass rounded to nearest.
    pub fn logpmf(&self, counts: &[u64], p: u64) -> Result<Float> {
        self.checked_logpmf(counts, p, Nearest)
    }
    /// Draws the category counts using exact integer weights. At most
    /// 2²⁰ trials and 128 attempts per uniform integer are allowed.
    pub fn sample(&self, precision: u64, rng: &mut impl crate::RandomSource) -> Result<Vec<u64>> {
        working(precision, [])?;
        if self.trials > 1 << 20 {
            return Err(Error::ResourceLimit);
        }
        let sampler = Categorical::from_counts(self);
        let mut counts = alloc::vec![0;self.weights.len()];
        for _ in 0..self.trials {
            counts[sampler.draw(rng)?] += 1;
        }
        Ok(counts)
    }

    /// Fits the category weights to a single nonempty count vector with
    /// positive total. The resulting proportions retain exact count ratios.
    pub fn fit_mle(counts: &[u64]) -> Result<Self> {
        let n = counts
            .iter()
            .try_fold(0u64, |s, &n| s.checked_add(n))
            .ok_or(Error::Overflow)?;
        if n == 0 {
            return Err(Error::Domain);
        }
        let mut law = Self {
            trials: n,
            weights: counts.iter().map(|&v| Int::from(v)).collect(),
            total: Int::from(n),
        };
        law.simplify();
        Ok(law)
    }
}

/// A distribution over zero-based category indices. Cumulative integer
/// weights are cached so draws use binary search and no rounded probabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Categorical {
    boundaries: Vec<Int>,
    draw_bits: u64,
}

impl Categorical {
    fn from_counts(counts: &Multinomial) -> Self {
        let mut accum = Int::ZERO;
        let boundaries = counts
            .weights
            .iter()
            .map(|x| {
                accum += x;
                accum.clone()
            })
            .collect();
        Self {
            boundaries,
            draw_bits: u64::from(counts.total.sub_u64(1).bit_len()),
        }
    }
    /// Requires nonnegative probabilities with exact binary sum one.
    pub fn new(probabilities: Vec<Float>) -> Result<Self> {
        Ok(Self::from_counts(&Multinomial::new(1, probabilities)?))
    }
    /// Normalizes nonnegative weights as in [`Multinomial::from_weights`].
    pub fn from_weights(weights: &[Float]) -> Result<Self> {
        Ok(Self::from_counts(&Multinomial::from_weights(1, weights)?))
    }
    /// Fits a categorical law to aggregate counts in category order.
    pub fn fit_mle(counts: &[u64]) -> Result<Self> {
        Ok(Self::from_counts(&Multinomial::fit_mle(counts)?))
    }
    /// Number of categories, including any with zero probability.
    pub fn categories(&self) -> usize {
        self.boundaries.len()
    }
    fn total(&self) -> &Int {
        self.boundaries.last().expect("positive total")
    }
    fn mass(&self, k: usize, log: bool, p: u64, mode: Mode) -> Result<Float> {
        let right = self.boundaries.get(k).ok_or(Error::Domain)?;
        let left = if k == 0 {
            &Int::ZERO
        } else {
            &self.boundaries[k - 1]
        };
        exact_probability(&(right - left), self.total(), log, p, mode)
    }
    /// Correctly rounded mass for a valid index.
    pub fn checked_pmf(&self, k: usize, p: u64, mode: Mode) -> Result<Float> {
        self.mass(k, false, p, mode)
    }
    /// Correctly rounded log mass for a valid index. Zero mass gives −∞.
    pub fn checked_logpmf(&self, k: usize, p: u64, mode: Mode) -> Result<Float> {
        self.mass(k, true, p, mode)
    }
    /// Mass rounded to nearest.
    pub fn pmf(&self, k: usize, p: u64) -> Result<Float> {
        self.checked_pmf(k, p, Nearest)
    }
    /// Log mass rounded to nearest.
    pub fn logpmf(&self, k: usize, p: u64) -> Result<Float> {
        self.checked_logpmf(k, p, Nearest)
    }
    /// Individual probabilities rounded to nearest.
    pub fn probabilities(&self, p: u64) -> Result<Vec<Float>> {
        (0..self.categories()).map(|k| self.pmf(k, p)).collect()
    }
    fn draw(&self, rng: &mut impl crate::RandomSource) -> Result<usize> {
        let total = self.total();
        let r = (0..128)
            .map(|_| Int::random_bits(self.draw_bits, rng))
            .find(|x| x < total)
            .ok_or(Error::NoConvergence)?;
        Ok(self.boundaries.partition_point(|k| k <= &r))
    }
    /// Samples the exact integer ratios with at most 128 rejection attempts.
    /// The precision argument is validated for consistency with count samplers.
    pub fn sample(&self, precision: u64, rng: &mut impl crate::RandomSource) -> Result<usize> {
        working(precision, [])?;
        self.draw(rng)
    }
}
