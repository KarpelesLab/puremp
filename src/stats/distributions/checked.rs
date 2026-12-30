//! Outward bounds for densities, tails and inverse probabilities. Parameters
//! are dyadics, so widening them to the common working precision is exact.
use crate::stats::{
    ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform, half, num, working,
};
use crate::{
    Error, Float, Int, Result, RoundingMode as Mode,
    special::bounds::{Bounds as B, certify},
};
use Mode::{Nearest, TowardNegative as Down, TowardPositive as Up};

#[derive(Clone, Copy)]
enum Query {
    Density,
    Tail(bool),    // true for survival
    Inverse(bool), // true for inverse survival
}

fn point(x: &Float, w: u64) -> B {
    B::point(&x.round(w, Nearest))
}

fn sqrt(x: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: x.lo.checked_sqrt(w, Down)?,
        hi: x.hi.checked_sqrt(w, Up)?,
    })
}

fn pow(x: &B, exponent: &Float, w: u64) -> Result<B> {
    let (lo, hi) = if exponent.is_sign_negative() {
        (&x.hi, &x.lo)
    } else {
        (&x.lo, &x.hi)
    };
    Ok(B {
        lo: lo.checked_pow(exponent, w, Down)?,
        hi: hi.checked_pow(exponent, w, Up)?,
    })
}

fn shape_sum(a: &Float, b: &Float, w: u64) -> Result<Float> {
    let (sum, cmp) = a.add_ternary(b, w, Nearest);
    if !cmp.is_eq() {
        return Err(Error::ResourceLimit);
    }
    Ok(sum)
}

fn reciprocal_beta(a: &Float, b: &Float, sum: &Float, w: u64) -> Result<B> {
    // For a small positive integer n, 1/B(n,1/2) = n·(2n choose n)/4^n.
    // This avoids cancellation of Γ(1/2) in exactly representable Student
    // densities, for example f(0) = 3/8 with four degrees of freedom.
    if b == &half(w)
        && a <= &num(4096, w)
        && let Some(n) = a.trunc().and_then(|v| v.to_u64())
        && a == &num(n as usize, w)
    {
        let k = Int::binomial(2 * n, n).mul_u64(n);
        return B::at(|m| Ok(Float::from_int_exp(&k, -2 * (n as i64), w, m)));
    }
    // A positive integer shape turns the gamma ratio into a rising
    // factorial. This preserves dyadic densities for mixed shapes.
    for (z, n) in [(a, b), (b, a)] {
        if n <= &num(128, w)
            && let Some(k) = n.trunc().and_then(|v| v.to_u64())
            && n == &num(k as usize, w)
        {
            let mut r = B::point(z);
            for j in 1..k {
                let j = B::integer(j, w);
                r = r.mul(&B::point(z).add(&j))?.div(&j)?;
            }
            return Ok(r);
        }
    }
    // Direct gamma ratios preserve exact answers for small integer shapes.
    let gamma = |x: &Float| B::at(|m| x.checked_gamma(w, m));
    gamma(sum)?.div(&gamma(a)?)?.div(&gamma(b)?)
}

fn validate<'a>(
    query: Query,
    x: &'a Float,
    p: u64,
    parameters: impl IntoIterator<Item = &'a Float>,
) -> Result<u64> {
    let w = working(p, parameters.into_iter().chain([x]))?;
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    if matches!(query, Query::Inverse(_))
        && ((x.is_sign_negative() && !x.is_zero()) || x > &num(1, 1))
    {
        return Err(Error::Domain);
    }
    Ok(w)
}

// At an interior point of the support the exact probability is strictly
// less than one. If necessary replace the open endpoint by its working-
// precision predecessor, which rounds identically to every point between
// it and one at the coarser target precision.
fn interior(mut range: B, w: u64) -> B {
    let one = num(1, w);
    if range.hi >= one {
        range.hi = one.next_down();
        if range.lo > range.hi {
            range.lo = range.hi.clone();
        }
    }
    range
}

mod logs;
use logs::DirectLog;

macro_rules! checked {
    ($name:ident, $($field:tt),+ $(; $inverse:ident)?) => {
        impl $name {
            fn checked(&self, x: &Float, p: u64, mode: Mode, query: Query) -> Result<Float> {
                let w = validate(query, x, p, [$(&self.$field),+])?;
                $(if let Query::Inverse(upper) = query {
                    return self.$inverse(x, upper, p, mode);
                })?
                certify(w, p, mode, |w| {
                    let r = self.enclose(x, query, w)?;
                    // Opposite zero signs can arise from exact cancellation.
                    if r.lo.is_zero() && r.hi.is_zero() {
                        return Ok(Some(B::integer(0, w)));
                    }
                    Ok(Some(r))
                })
            }

            fn log_value(&self, x:&Float, p:u64, mode:Mode, query:Query)->Result<Float>{
                let w = validate(query, x, p, [$(&self.$field),+])?;
                certify(w,p,mode,|w| {
                    let r = match self.direct_log(x,query,w)? {
                        Some(r) => r,
                        None => match query {
                            Query::Density => logs::density(self.enclose(x,query,w)?,w)?,
                            Query::Tail(u) => crate::stats::discrete::log_tail(u,w,|side| self.enclose(x,Query::Tail(side),w))?,
                            _ => unreachable!(),
                        }
                    };
                    if r.lo.is_zero() && r.hi.is_zero() {
                        return Ok(Some(B::integer(0,w)));
                    }
                    Ok(Some(r))
                })
            }

            /// Correctly rounded natural log density. Zero density gives −∞.
            pub fn checked_logpdf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.log_value(x, p, mode, Query::Density)
            }
            /// Correctly rounded natural log cumulative probability.
            pub fn checked_logcdf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.log_value(x, p, mode, Query::Tail(false))
            }
            /// Correctly rounded natural log survival probability.
            pub fn checked_logsf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.log_value(x, p, mode, Query::Tail(true))
            }
            /// Natural log density rounded to nearest.
            pub fn logpdf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_logpdf(x, p, Nearest)
            }
            /// Natural log cumulative probability rounded to nearest.
            pub fn logcdf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_logcdf(x, p, Nearest)
            }
            /// Natural log survival probability rounded to nearest.
            pub fn logsf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_logsf(x, p, Nearest)
            }

            /// Correctly rounded density at a finite point. Uses the right
            /// limit at zero on positive support. See [`crate::stats`] for limits.
            pub fn checked_pdf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.checked(x, p, mode, Query::Density)
            }
            /// Correctly rounded cumulative probability P(X ≤ x).
            /// See [`crate::stats`] for input and precision limits.
            pub fn checked_cdf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.checked(x, p, mode, Query::Tail(false))
            }
            /// Correctly rounded survival probability P(X > x).
            /// See [`crate::stats`] for input and precision limits.
            pub fn checked_sf(&self, x: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.checked(x, p, mode, Query::Tail(true))
            }
            /// Correctly rounded quantile for q in `[0,1]`, including support
            /// limits at both endpoints. See [`crate::stats`] for limits.
            pub fn checked_quantile(&self, q: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.checked(q, p, mode, Query::Inverse(false))
            }
            /// Correctly rounded inverse survival probability for q in
            /// `[0,1]`. See [`crate::stats`] for input and precision limits.
            pub fn checked_isf(&self, q: &Float, p: u64, mode: Mode) -> Result<Float> {
                self.checked(q, p, mode, Query::Inverse(true))
            }
        }
    };
}
checked!(Normal, mean, std_dev);
checked!(Exponential, rate);
checked!(Uniform, lower, upper; interpolate);
checked!(ChiSquared, 0);
checked!(StudentT, 0);
checked!(FisherF, 0, 1);

// Unbounded above, with either full real or nonnegative support.
fn boundary(x: &Float, query: Query, real: bool, w: u64) -> Option<B> {
    match query {
        Query::Inverse(upper) if x.is_zero() || x == &num(1, 1) => Some(if upper == x.is_zero() {
            B::point(&Float::infinity(w))
        } else if real {
            B::point(&Float::neg_infinity(w))
        } else {
            B::integer(0, w)
        }),
        Query::Tail(upper) if !real && (x.is_sign_negative() || x.is_zero()) => {
            Some(B::integer(u64::from(upper), w))
        }
        Query::Density if !real && x.is_sign_negative() && !x.is_zero() => Some(B::integer(0, w)),
        _ => None,
    }
}

impl Uniform {
    /// Inverse survival function evaluated from the upper endpoint.
    pub fn isf(&self, q: &Float, p: u64) -> Result<Float> {
        self.checked_isf(q, p, Nearest)
    }

    fn interpolate(&self, q: &Float, upper: bool, p: u64, mode: Mode) -> Result<Float> {
        let (a, b) = if upper {
            (&self.upper, &self.lower)
        } else {
            (&self.lower, &self.upper)
        };
        a.checked_lerp(b, q, p, mode)
    }

    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        let (a, b) = (point(&self.lower, w), point(&self.upper, w));
        let width = b.sub(&a);
        match query {
            Query::Density if x < &self.lower || x > &self.upper => Ok(B::integer(0, w)),
            Query::Density => B::integer(1, w).div(&width),
            Query::Tail(upper) => {
                if x <= &self.lower {
                    return Ok(B::integer(u64::from(upper), w));
                }
                if x >= &self.upper {
                    return Ok(B::integer(u64::from(!upper), w));
                }
                let z = point(x, w);
                let d = if upper { b.sub(&z) } else { z.sub(&a) };
                Ok(interior(d.div(&width)?, w))
            }
            Query::Inverse(_) => unreachable!("uniform inverses use exact interpolation"),
        }
    }
}

impl Exponential {
    /// Inverse survival function using −ln(q)/λ directly.
    pub fn isf(&self, q: &Float, p: u64) -> Result<Float> {
        self.checked_isf(q, p, Nearest)
    }

    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let rate = point(&self.rate, w);
        if let Query::Inverse(upper) = query {
            let log = B::at(|m| {
                if upper {
                    x.checked_ln(w, m)
                } else {
                    x.neg().checked_log1p(w, m)
                }
            })?;
            return log.neg().div(&rate);
        }
        let t = rate.mul(&point(x, w))?.neg();
        match query {
            Query::Density => t.exp()?.mul(&rate),
            Query::Tail(true) => Ok(interior(t.exp()?, w)),
            Query::Tail(false) => Ok(interior(
                B {
                    lo: t.lo.checked_expm1(w, Down)?,
                    hi: t.hi.checked_expm1(w, Up)?,
                }
                .neg(),
                w,
            )),
            _ => unreachable!(),
        }
    }
}

impl Normal {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, true, w) {
            return Ok(r);
        }
        let (mu, sd) = (point(&self.mean, w), point(&self.std_dev, w));
        let two = B::integer(2, w);
        if let Query::Inverse(upper) = query {
            if x == &half(w) {
                return Ok(mu);
            }
            let t = x.add(x, w, Nearest);
            let r = B::at(|m| t.checked_erfc_inv(w, m))?
                .mul(&sqrt(&two, w)?)?
                .mul(&sd)?;
            return Ok(if upper { mu.add(&r) } else { mu.sub(&r) });
        }
        let z = point(x, w).sub(&mu).div(&sd)?;
        match query {
            Query::Density => {
                let denom = sqrt(&two.mul(&B::at(|m| Float::checked_pi(w, m))?)?, w)?.mul(&sd)?;
                z.mul(&z)?.neg().div(&two)?.exp()?.div(&denom)
            }
            Query::Tail(upper) => {
                if x == &self.mean {
                    return Ok(B::point(&half(w)));
                }
                let a = if upper { z } else { z.neg() }.div(&sqrt(&two, w)?)?;
                let erfc = B {
                    lo: a.hi.checked_erfc(w, Down)?,
                    hi: a.lo.checked_erfc(w, Up)?,
                };
                Ok(interior(erfc.div(&two)?, w))
            }
            _ => unreachable!(),
        }
    }
}

impl ChiSquared {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let h = half(w);
        let a = &self.0 * &h;
        let z = x * &h;
        match query {
            Query::Density if x.is_zero() => Ok(B::point(&super::origin(&a, h, w))),
            Query::Density => {
                let log = B::at(|m| z.checked_ln(w, m))?
                    .mul(&B::point(&a).sub(&B::integer(1, w)))?
                    .sub(&B::point(&z))
                    .sub(&B::at(|m| a.checked_ln_gamma(w, m))?);
                log.exp()?.mul(&B::point(&h))
            }
            Query::Tail(upper) => Ok(interior(
                B::at(|m| {
                    if upper {
                        a.checked_gamma_q(&z, w, m)
                    } else {
                        a.checked_gamma_p(&z, w, m)
                    }
                })?,
                w,
            )),
            Query::Inverse(upper) => B::at(|m| {
                if upper {
                    a.checked_gamma_q_inv(x, w, m)
                } else {
                    a.checked_gamma_p_inv(x, w, m)
                }
            })?
            .mul(&B::integer(2, w)),
        }
    }
}

// I_{x/(x+y)}(a,b), or the complementary tail. Swapping the two arguments
// keeps the smaller ratio accurate. Bound z by monotonicity in x and y.
fn beta(a: &Float, b: &Float, x: &B, y: &B, upper: bool, w: u64) -> Result<B> {
    if x.lo > y.hi {
        return beta(b, a, y, x, !upper, w);
    }
    let lo = x.lo.checked_div(&x.lo.add(&y.hi, w, Up), w, Down)?;
    let hi = x.hi.checked_div(&x.hi.add(&y.lo, w, Down), w, Up)?;
    Ok(if upper {
        B {
            lo: a.checked_regularized_beta_complement(b, &hi, w, Down)?,
            hi: a.checked_regularized_beta_complement(b, &lo, w, Up)?,
        }
    } else {
        B {
            lo: a.checked_regularized_beta(b, &lo, w, Down)?,
            hi: a.checked_regularized_beta(b, &hi, w, Up)?,
        }
    })
}

// t/(1−t), where I_t(a,b) equals q (or 1−q). If t is near one, invert
// the reflected problem to avoid cancellation in 1−t.
fn odds(a: &Float, b: &Float, q: &Float, upper: bool, w: u64) -> Result<B> {
    let inv = |a: &Float, b: &Float, upper| {
        B::at(|m| {
            if upper {
                a.checked_regularized_beta_complement_inv(b, q, w, m)
            } else {
                a.checked_regularized_beta_inv(b, q, w, m)
            }
        })
    };
    let t = inv(a, b, upper)?;
    let one = B::integer(1, w);
    if t.hi >= one.lo {
        let s = inv(b, a, !upper)?;
        one.sub(&s).div(&s)
    } else {
        t.div(&one.sub(&t))
    }
}

impl StudentT {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, true, w) {
            return Ok(r);
        }
        let h = half(w);
        let a = &self.0 * &h;
        let v = point(&self.0, w);
        let one = B::integer(1, w);
        let z = point(x, w);
        match query {
            Query::Density => {
                let sum = shape_sum(&a, &h, w)?;
                let factor = reciprocal_beta(&a, &h, &sum, w)?.div(&sqrt(&v, w)?)?;
                factor.div(&pow(&one.add(&z.mul(&z)?.div(&v)?), &sum, w)?)
            }
            Query::Tail(upper) => {
                if x.is_zero() {
                    return Ok(B::point(&h));
                }
                let small = beta(&a, &h, &v, &z.mul(&z)?, false, w)?.mul(&B::point(&h))?;
                Ok(interior(
                    if x.is_sign_negative() == upper {
                        one.sub(&small)
                    } else {
                        small
                    },
                    w,
                ))
            }
            Query::Inverse(upper) => {
                if x == &h {
                    return Ok(B::integer(0, w));
                }
                let flip = x > &h;
                let tail = if flip { &one.lo - x } else { x.clone() };
                let t = &tail + &tail;
                // x² / v = (1−z)/z with I_z(v/2, 1/2) = t.
                let magnitude = sqrt(&v.mul(&odds(&h, &a, &t, true, w)?)?, w)?;
                Ok(if upper ^ flip {
                    magnitude
                } else {
                    magnitude.neg()
                })
            }
        }
    }
}

impl FisherF {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let h = half(w);
        let (a, b) = (&self.0 * &h, &self.1 * &h);
        let (av, bv) = (B::point(&a), B::point(&b));
        let z = point(x, w);
        match query {
            Query::Density if x.is_zero() => Ok(B::point(&super::origin(&a, num(1, w), w))),
            Query::Density => {
                let sum = shape_sum(&a, &b, w)?;
                let r = av.mul(&z)?.div(&bv)?;
                reciprocal_beta(&a, &b, &sum, w)?
                    .mul(&pow(&r, &a, w)?)?
                    .div(&pow(&B::integer(1, w).add(&r), &sum, w)?)?
                    .div(&z)
            }
            Query::Tail(upper) => Ok(interior(beta(&a, &b, &av.mul(&z)?, &bv, upper, w)?, w)),
            Query::Inverse(upper) => odds(&a, &b, x, upper, w)?.mul(&bv)?.div(&av),
        }
    }
}

mod continuous;
pub use continuous::{Beta, Cauchy, Gamma, LogNormal, Logistic, Pareto, Weibull};
