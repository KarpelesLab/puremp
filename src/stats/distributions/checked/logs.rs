//! Natural logs of densities and tails. Exponential families and normal
//! tails admit log-domain formulas even when the unscaled value overflows.
use super::continuous::ln;
use super::*;

pub(super) trait DirectLog {
    fn direct_log(&self, _x: &Float, _query: Query, _w: u64) -> Result<Option<B>> {
        Ok(None)
    }
}

impl DirectLog for Uniform {}
impl DirectLog for Beta {}
impl DirectLog for Cauchy {}
impl DirectLog for StudentT {}
impl DirectLog for FisherF {}

pub(super) fn density(value: B, w: u64) -> Result<B> {
    if value.hi.is_zero() {
        return Ok(B::point(&Float::neg_infinity(w)));
    }
    if value.lo.is_infinite() {
        return Ok(value);
    }
    ln(&value, w)
}

fn complement(t: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: t.hi.checked_log1mexp(w, Down)?,
        hi: t.lo.checked_log1mexp(w, Up)?,
    })
}

fn exponential(z: &B, upper: bool, w: u64) -> Result<B> {
    if upper {
        Ok(z.neg())
    } else {
        complement(&z.neg(), w)
    }
}

impl DirectLog for Exponential {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        if x.is_zero() || x.is_sign_negative() {
            return Ok(None);
        }
        let rate = point(&self.rate, w);
        let z = rate.mul(&point(x, w))?;
        Ok(Some(match query {
            Query::Density => ln(&rate, w)?.sub(&z),
            Query::Tail(upper) => exponential(&z, upper, w)?,
            _ => unreachable!(),
        }))
    }
}

fn normal(x: &B, mu: &Float, sd: &Float, query: Query, w: u64) -> Result<B> {
    let scale = point(sd, w);
    let z = x.sub(&point(mu, w)).div(&scale)?;
    let two = B::integer(2, w);
    let e = z.mul(&z)?.div(&two)?;
    if let Query::Tail(upper) = query {
        // erfcx(t) = exp(t²) erfc(t) is decreasing for real t.
        let a = if upper { z } else { z.neg() }.div(&sqrt(&two, w)?)?;
        let opposite = a.hi.is_sign_negative();
        let a = if opposite { a.neg() } else { a };
        let scaled = B {
            lo: a.hi.checked_erfcx(w, Down)?,
            hi: a.lo.checked_erfcx(w, Up)?,
        };
        let small = ln(&scaled, w)?.sub(&e).sub(&ln(&two, w)?);
        return if opposite {
            complement(&small, w)
        } else {
            Ok(small)
        };
    }
    let log_norm = ln(&two.mul(&B::at(|m| Float::checked_pi(w, m))?)?, w)?.div(&two)?;
    Ok(e.neg().sub(&log_norm).sub(&ln(&scale, w)?))
}

impl DirectLog for Normal {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        Ok(Some(normal(
            &point(x, w),
            &self.mean,
            &self.std_dev,
            query,
            w,
        )?))
    }
}
impl DirectLog for LogNormal {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        if x.is_zero() || x.is_sign_negative() {
            return Ok(None);
        }
        let z = B::at(|m| x.checked_ln(w, m))?;
        let v = normal(&z, self.mu(), self.sigma(), query, w)?;
        Ok(Some(if matches!(query, Query::Density) {
            v.sub(&z)
        } else {
            v
        }))
    }
}
impl DirectLog for Logistic {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        let scale = point(self.scale(), w);
        let z = point(x, w).sub(&point(self.location(), w)).div(&scale)?;
        if matches!(query, Query::Density) && x == self.location() {
            return Ok(Some(ln(&scale.mul(&B::integer(4, w))?, w)?.neg()));
        }
        let positive = x >= self.location();
        let u = if positive { z.clone() } else { z.neg() };
        if u.lo >= num((w + 8) as usize, w)
            && !matches!(query, Query::Tail(upper) if upper!=positive)
        {
            // Both logs are v−δ, with δ equal to one or two times
            // ln(1+exp(−u)). The correction is strictly positive and
            // smaller than 2^(-w-6), even when exp(−u) cannot be stored.
            let v = if matches!(query, Query::Density) {
                u.neg().sub(&ln(&scale, w)?)
            } else {
                u.neg()
            };
            let eps = Float::from_int_exp(&Int::ONE, -(w as i64) - 6, w, Nearest);
            // v.hi is a strict upper bound. Its (w+1)-bit predecessor
            // and every point strictly between them round the same at p.
            let hi = if v.hi.is_zero() {
                v.hi
            } else {
                v.hi.round(w + 1, Nearest).next_down()
            };
            return Ok(Some(B {
                lo: v.lo.checked_sub(&eps, w, Down)?,
                hi,
            }));
        }
        let softplus = |t: &B| -> Result<B> {
            let zero = Float::zero(w);
            Ok(B {
                lo: t.lo.checked_logaddexp(&zero, w, Down)?,
                hi: t.hi.checked_logaddexp(&zero, w, Up)?,
            })
        };
        Ok(Some(match query {
            Query::Density => softplus(&z)?
                .neg()
                .sub(&softplus(&z.neg())?)
                .sub(&ln(&scale, w)?),
            Query::Tail(true) => softplus(&z)?.neg(),
            Query::Tail(false) => softplus(&z.neg())?.neg(),
            _ => unreachable!(),
        }))
    }
}
impl DirectLog for Weibull {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        if x.is_zero() || x.is_sign_negative() {
            return Ok(None);
        }
        let scale = point(self.scale(), w);
        let k = point(self.shape(), w);
        let z = point(x, w).div(&scale)?;
        let t = pow(&z, self.shape(), w)?;
        Ok(Some(match query {
            Query::Density => ln(&k.div(&scale)?, w)?
                .add(&k.sub(&B::integer(1, w)).mul(&ln(&z, w)?)?)
                .sub(&t),
            Query::Tail(upper) => exponential(&t, upper, w)?,
            _ => unreachable!(),
        }))
    }
}
fn gamma(x: &Float, shape: &Float, scale: &Float, query: Query, w: u64) -> Result<Option<B>> {
    if x.is_zero() || x.is_sign_negative() {
        return Ok(None);
    }
    let scale = point(scale, w);
    let z = point(x, w).div(&scale)?;
    let a = point(shape, w);
    let one = B::integer(1, w);
    if let Query::Tail(upper) = query {
        if a.lo == one.lo {
            return Ok(Some(exponential(&z, upper, w)?));
        }
        if z.lo < num((4 * w + 16) as usize, w) || z.lo < a.add(&a).hi {
            return Ok(None);
        }
    }
    let factor = a
        .sub(&one)
        .mul(&ln(&z, w)?)?
        .sub(&z)
        .sub(&B::at(|m| shape.checked_ln_gamma(w, m))?);
    if let Query::Tail(upper) = query {
        let correction = crate::special::upper_series(&a, &z)?;
        let log_q = factor.add(&ln(&correction, w)?);
        return Ok(Some(if upper { log_q } else { complement(&log_q, w)? }));
    }
    Ok(Some(factor.sub(&ln(&scale, w)?)))
}
impl DirectLog for Gamma {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        gamma(x, self.shape(), self.scale(), query, w)
    }
}
impl DirectLog for ChiSquared {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        gamma(x, &(&self.0 * half(w)), &num(2, w), query, w)
    }
}

impl DirectLog for Pareto {
    fn direct_log(&self, x: &Float, query: Query, w: u64) -> Result<Option<B>> {
        if x <= self.minimum() {
            return Ok(None);
        }
        let z = point(x, w);
        let shape = point(self.shape(), w);
        let survival = ln(&point(self.minimum(), w).div(&z)?, w)?.mul(&shape)?;
        Ok(Some(match query {
            Query::Density => survival.add(&ln(&shape.div(&z)?, w)?),
            Query::Tail(true) => survival,
            Query::Tail(false) => complement(&survival, w)?,
            _ => unreachable!(),
        }))
    }
}
