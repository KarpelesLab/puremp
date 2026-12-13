//! Additional continuous laws. Both tails and their inverses take the
//! desired probability directly, including when subtraction from one
//! would lose the entire tail.
use super::*;

macro_rules! law {
    ($(#[$attr:meta])* $name:ident, $first:ident, $second:ident, $positive:literal) => {
        $(#[$attr])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name(Float, Float);

        impl $name {
            #[doc = concat!("Constructs the distribution from finite parameters `", stringify!($first), "` and `", stringify!($second), "`. See the type for positivity constraints.")]
            pub fn new($first: Float, $second: Float) -> Result<Self> {
                working(1, [&$first, &$second])?;
                if ($positive && ($first.is_sign_negative() || $first.is_zero()))
                    || $second.is_sign_negative() || $second.is_zero() {
                    return Err(Error::Domain);
                }
                Ok(Self($first, $second))
            }

            #[doc = concat!("Returns the `", stringify!($first), "` parameter.")]
            pub fn $first(&self) -> &Float { &self.0 }

            #[doc = concat!("Returns the `", stringify!($second), "` parameter.")]
            pub fn $second(&self) -> &Float { &self.1 }

            /// Density rounded to nearest. Finite support endpoints use the interior limit.
            pub fn pdf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_pdf(x, p, Nearest)
            }
            /// Cumulative probability P(X ≤ x) rounded to nearest.
            pub fn cdf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_cdf(x, p, Nearest)
            }
            /// Survival probability P(X > x) rounded to nearest.
            pub fn sf(&self, x: &Float, p: u64) -> Result<Float> {
                self.checked_sf(x, p, Nearest)
            }
            /// Inverse CDF rounded to nearest, including support limits at 0 and 1.
            pub fn quantile(&self, q: &Float, p: u64) -> Result<Float> {
                self.checked_quantile(q, p, Nearest)
            }
            /// Inverse survival function rounded to nearest.
            pub fn isf(&self, q: &Float, p: u64) -> Result<Float> {
                self.checked_isf(q, p, Nearest)
            }
        }
        checked!($name, 0, 1);
    };
}

law!(
    /// Gamma distribution with positive shape k and scale θ. Its mean is kθ.
    Gamma,
    shape,
    scale,
    true
);
law!(
    /// Beta distribution on `[0,1]` with two positive shape parameters.
    Beta,
    alpha,
    beta,
    true
);
law!(
    /// Weibull distribution with positive shape k, positive scale λ
    /// and survival function exp(−(x/λ)ᵏ) on x ≥ 0.
    Weibull,
    shape,
    scale,
    true
);
law!(
    /// Lognormal distribution. The natural logarithm of the variate is
    /// normal with mean μ and positive standard deviation σ.
    LogNormal,
    mu,
    sigma,
    false
);
law!(
    /// Cauchy distribution with median location and positive scale.
    Cauchy,
    location,
    scale,
    false
);
law!(
    /// Logistic distribution with mean location and positive scale.
    Logistic,
    location,
    scale,
    false
);

pub(super) fn ln(z: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: z.lo.checked_ln(w, Down)?,
        hi: z.hi.checked_ln(w, Up)?,
    })
}

fn origin(x: &Float, k: &Float, scale: &B, w: u64) -> Result<Option<B>> {
    if !x.is_zero() {
        return Ok(None);
    }
    let one = B::integer(1, w);
    Ok(Some(if k == &one.lo {
        one.div(scale)?
    } else {
        B::point(&super::super::origin(k, one.lo, w))
    }))
}

impl Gamma {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let k = self.0.round(w, Nearest);
        let scale = point(&self.1, w);
        if let Query::Inverse(upper) = query {
            return B::at(|m| {
                if upper {
                    k.checked_gamma_q_inv(x, w, m)
                } else {
                    k.checked_gamma_p_inv(x, w, m)
                }
            })?
            .mul(&scale);
        }
        let z = point(x, w).div(&scale)?;
        if let Query::Tail(upper) = query {
            return Ok(interior(
                if upper {
                    B {
                        lo: k.checked_gamma_q(&z.hi, w, Down)?,
                        hi: k.checked_gamma_q(&z.lo, w, Up)?,
                    }
                } else {
                    B {
                        lo: k.checked_gamma_p(&z.lo, w, Down)?,
                        hi: k.checked_gamma_p(&z.hi, w, Up)?,
                    }
                },
                w,
            ));
        }
        if let Some(r) = origin(x, &k, &scale, w)? {
            return Ok(r);
        }
        let log = B::point(&k)
            .sub(&B::integer(1, w))
            .mul(&ln(&z, w)?)?
            .sub(&z)
            .sub(&B::at(|m| k.checked_ln_gamma(w, m))?);
        log.exp()?.div(&scale)
    }
}

impl Beta {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        let (a, b) = (self.0.round(w, Nearest), self.1.round(w, Nearest));
        let one = B::integer(1, w);
        match query {
            Query::Inverse(upper) => B::at(|m| {
                if upper {
                    a.checked_regularized_beta_complement_inv(&b, x, w, m)
                } else {
                    a.checked_regularized_beta_inv(&b, x, w, m)
                }
            }),
            Query::Tail(upper) => {
                if x.is_zero() || x.is_sign_negative() {
                    return Ok(B::integer(u64::from(upper), w));
                }
                if x >= &one.lo {
                    return Ok(B::integer(u64::from(!upper), w));
                }
                Ok(interior(
                    B::at(|m| {
                        if upper {
                            a.checked_regularized_beta_complement(&b, x, w, m)
                        } else {
                            a.checked_regularized_beta(&b, x, w, m)
                        }
                    })?,
                    w,
                ))
            }
            Query::Density => {
                if (x.is_sign_negative() && !x.is_zero()) || x > &one.lo {
                    return Ok(B::integer(0, w));
                }
                if x.is_zero() {
                    return Ok(B::point(&super::super::origin(&a, b, w)));
                }
                if x == &one.lo {
                    return Ok(B::point(&super::super::origin(&b, a, w)));
                }
                let z = point(x, w);
                let sum = shape_sum(&a, &b, w)?;
                // Divide by x and 1−x after exponentiation. This keeps
                // a and b exact even when a−1 or b−1 would lose bits.
                let y = one.sub(&z);
                reciprocal_beta(&a, &b, &sum, w)?
                    .mul(&pow(&z, &a, w)?)?
                    .mul(&pow(&y, &b, w)?)?
                    .div(&z)?
                    .div(&y)
            }
        }
    }
}

impl Weibull {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let shape = point(&self.0, w);
        let scale = point(&self.1, w);
        if let Query::Inverse(upper) = query {
            let t = B::at(|m| {
                if upper {
                    x.checked_ln(w, m)
                } else {
                    x.neg().checked_log1p(w, m)
                }
            })?
            .neg();
            return ln(&t, w)?.div(&shape)?.exp()?.mul(&scale);
        }
        if let Some(r) = origin(x, &self.0, &scale, w)? {
            return Ok(r);
        }
        let z = point(x, w);
        let t = pow(&z.div(&scale)?, &self.0, w)?;
        match query {
            Query::Density => shape.mul(&t)?.mul(&t.neg().exp()?)?.div(&z),
            Query::Tail(true) => Ok(interior(t.neg().exp()?, w)),
            Query::Tail(false) => Ok(interior(
                B {
                    lo: t.hi.neg().checked_expm1(w, Down)?,
                    hi: t.lo.neg().checked_expm1(w, Up)?,
                }
                .neg(),
                w,
            )),
            _ => unreachable!(),
        }
    }
}

impl LogNormal {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, false, w) {
            return Ok(r);
        }
        let normal = Normal::new(self.0.clone(), self.1.clone())?;
        if matches!(query, Query::Inverse(_)) {
            return normal.enclose(x, query, w)?.exp();
        }
        if x.is_zero() {
            return Ok(B::integer(0, w));
        }
        let z = B::at(|m| x.checked_ln(w, m))?
            .sub(&point(&self.0, w))
            .div(&point(&self.1, w))?;
        let two = B::integer(2, w);
        if let Query::Tail(upper) = query {
            let a = if upper { z } else { z.neg() }.div(&sqrt(&two, w)?)?;
            return Ok(interior(
                B {
                    lo: a.hi.checked_erfc(w, Down)?,
                    hi: a.lo.checked_erfc(w, Up)?,
                }
                .div(&two)?,
                w,
            ));
        }
        let denom = sqrt(&two.mul(&B::at(|m| Float::checked_pi(w, m))?)?, w)?
            .mul(&point(&self.1, w))?
            .mul(&point(x, w))?;
        z.mul(&z)?.neg().div(&two)?.exp()?.div(&denom)
    }
}

impl Cauchy {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, true, w) {
            return Ok(r);
        }
        let mu = point(&self.0, w);
        let scale = point(&self.1, w);
        let one = B::integer(1, w);
        let quarter = B::point(&half(w)).div(&B::integer(2, w))?;
        if let Query::Inverse(upper) = query {
            if x == &half(w) {
                return Ok(mu);
            }
            let flip = x > &half(w);
            let q = if flip { &one.lo - x } else { x.clone() };
            let distance = if q == quarter.lo {
                scale
            } else {
                B::at(|m| q.checked_cospi(w, m))?
                    .div(&B::at(|m| q.checked_sinpi(w, m))?)?
                    .mul(&scale)?
            };
            return Ok(if upper ^ flip {
                mu.add(&distance)
            } else {
                mu.sub(&distance)
            });
        }
        let pi = B::at(|m| Float::checked_pi(w, m))?;
        let dx = point(x, w).sub(&mu);
        if let Query::Tail(upper) = query {
            if x == &self.0 {
                return Ok(B::point(&half(w)));
            }
            let positive = x > &self.0;
            let d = if positive { dx } else { dx.neg() };
            let small = if d.lo == scale.lo && d.hi == scale.hi {
                quarter
            } else {
                let z = scale.div(&d)?;
                B {
                    lo: z.lo.checked_atan(w, Down)?,
                    hi: z.hi.checked_atan(w, Up)?,
                }
                .div(&pi)?
            };
            return Ok(interior(
                if positive == upper {
                    small
                } else {
                    one.sub(&small)
                },
                w,
            ));
        }
        scale.div(&pi.mul(&scale.mul(&scale)?.add(&dx.mul(&dx)?))?)
    }
}

impl Logistic {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        if let Some(r) = boundary(x, query, true, w) {
            return Ok(r);
        }
        let mu = point(&self.0, w);
        let scale = point(&self.1, w);
        let one = B::integer(1, w);
        if let Query::Inverse(upper) = query {
            if x == &half(w) {
                return Ok(mu);
            }
            let logit = B::at(|m| x.checked_ln(w, m))?
                .sub(&B::at(|m| x.neg().checked_log1p(w, m))?)
                .mul(&scale)?;
            return Ok(if upper {
                mu.sub(&logit)
            } else {
                mu.add(&logit)
            });
        }
        let positive = x >= &self.0;
        let dx = point(x, w).sub(&mu);
        let e = if positive { dx.neg() } else { dx }.div(&scale)?.exp()?;
        let den = one.add(&e);
        if let Query::Tail(upper) = query {
            return Ok(interior(
                if positive == upper { e } else { one }.div(&den)?,
                w,
            ));
        }
        e.div(&scale.mul(&den.mul(&den)?)?)
    }
}

law!(
    /// Type I Pareto distribution with a positive minimum and shape.
    /// The survival probability is (minimum/x)^shape on x ≥ minimum.
    Pareto,
    minimum,
    shape,
    true
);

impl Pareto {
    fn enclose(&self, x: &Float, query: Query, w: u64) -> Result<B> {
        let minimum = point(&self.0, w);
        let shape = point(&self.1, w);
        let one = B::integer(1, w);
        let z = point(x, w);
        if let Query::Inverse(upper) = query {
            if x.is_zero() || x == &one.lo {
                return Ok(if upper == x.is_zero() {
                    B::point(&Float::infinity(w))
                } else {
                    minimum
                });
            }
            let q = if upper { z } else { one.sub(&z) };
            // An exact integer root preserves dyadic answers at rounding
            // boundaries even when the reciprocal shape repeats in binary.
            if self.1 <= num(4096, w)
                && let Some(n) = self.1.trunc().and_then(|k| k.to_u64())
                && self.1 == num(n as usize, w)
            {
                return minimum.div(&B {
                    lo: q.lo.checked_rootn(n as u32, w, Down)?,
                    hi: q.hi.checked_rootn(n as u32, w, Up)?,
                });
            }
            return minimum.mul(&ln(&q, w)?.neg().div(&shape)?.exp()?);
        }
        if x < &self.0 || (x == &self.0 && matches!(query, Query::Tail(_))) {
            return Ok(B::integer(u64::from(matches!(query, Query::Tail(true))), w));
        }
        let sf = pow(&minimum.div(&z)?, &self.1, w)?;
        match query {
            Query::Density => shape.mul(&sf)?.div(&z),
            Query::Tail(true) => Ok(interior(sf, w)),
            Query::Tail(false) => Ok(interior(one.sub(&sf), w)),
            _ => unreachable!(),
        }
    }

    /// Inverse-transform sampling with uniformly spaced interior probabilities.
    pub fn sample(&self, precision: u64, rng: &mut impl crate::RandomSource) -> Result<Float> {
        let w = working(precision, [&self.0, &self.1])?;
        self.isf(&crate::stats::sample::open_unit(w, rng), precision)
    }
}
