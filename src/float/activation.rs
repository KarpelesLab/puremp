//! Smooth activation functions and their first derivatives.
use super::{
    Float, RoundingMode,
    stable::{refine_batch, round_interval as finish},
};
use crate::{Error, Result, special::bounds::Bounds as B};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

#[derive(Clone, Copy)]
enum Kind {
    Silu,
    Gelu,
}

// Return T(a) = P(X > a), where a ≥ 0 and X is logistic or
// standard normal. Evaluate the density only for a derivative.
fn tail(a: &Float, w: u64, kind: Kind, slope: bool) -> Result<(B, Option<B>)> {
    let one = B::integer(1, w);
    match kind {
        Kind::Silu => {
            let t = B::at(|r| a.neg().checked_sigmoid(w, r))?;
            let density = slope.then(|| t.mul(&one.sub(&t))).transpose()?;
            Ok((t, density))
        }
        Kind::Gelu => {
            let two = B::integer(2, w);
            let root = B::at(|r| two.lo.checked_sqrt(w, r))?;
            let z = B {
                lo: a.checked_div(&root.hi, w, Down)?,
                hi: a.checked_div(&root.lo, w, Up)?,
            };
            let t = B {
                lo: z.hi.checked_erfc(w, Down)?.checked_ldexp(-1)?,
                hi: z.lo.checked_erfc(w, Up)?.checked_ldexp(-1)?,
            };
            let density = if slope {
                let divisor = B::at(|r| {
                    Float::checked_pi(w, r)?
                        .checked_ldexp(1)?
                        .checked_sqrt(w, r)
                })?;
                let half_square = B::at(|r| a.checked_mul(a, w, r)?.checked_ldexp(-1))?;
                Some(half_square.neg().exp()?.div(&divisor)?)
            } else {
                None
            };
            Ok((t, density))
        }
    }
}

fn activation<const VALUE: bool, const SLOPE: bool>(
    x: &Float,
    kind: Kind,
    p: u64,
    m: RoundingMode,
) -> Result<(Float, Float)> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if p > (1 << 24) - 48 {
        return Err(Error::ResourceLimit);
    }
    let p = p.max(1);
    let half = Float::from_f64(0.5, 1, Nearest);
    if x.is_zero() {
        return Ok((x.round(p, m), half.round(p, m)));
    }
    let a = x.abs();
    let neg = x.is_sign_negative();
    // At the origin |f(x)−x/2| ≤ x²/2, strictly positive for x≠0,
    // and |f′(x)−1/2| ≤ |x|. In the other tail, for x≥2 we have
    // T(x) ≤ exp(−x), and 0 < f′(x)−1 < x exp(−x) by the normal
    // Mills bound or the logistic derivative formula. Use the input
    // and output grid sizes so only exact breakpoints can change.
    let guard = i128::from(x.precision().max(p)) + 8;
    let top = i128::from(x.exponent().unwrap()) + i128::from(x.precision());
    if top < -guard {
        let y = if VALUE {
            x.round_perturbed(false, p, m)?.0.checked_ldexp(-1)?
        } else {
            Float::zero(p)
        };
        return Ok((y, half.round_perturbed(neg, p, m)?.0));
    }
    if !neg && x >= &Float::from_int(&(2 * guard).into(), 128, Up) {
        let one = Float::from_f64(1., 1, Nearest);
        return Ok((
            x.round_perturbed(true, p, m)?.0,
            one.round_perturbed(false, p, m)?.0,
        ));
    }
    refine_batch(p, |w| {
        let (t, density) = tail(&a, w, kind, SLOPE)?;
        let one = B::integer(1, w);
        let y = if VALUE {
            let f = if neg { t.clone() } else { one.sub(&t) };
            let b = B {
                lo: x.checked_mul(if neg { &f.hi } else { &f.lo }, w, Down)?,
                hi: x.checked_mul(if neg { &f.lo } else { &f.hi }, w, Up)?,
            };
            // For x≠0, f(x)>x/2, and for positive x, f(x)<x.
            let strict = x.checked_ldexp(-1).is_ok_and(|h| b.lo == h);
            let Some(y) = finish(&b, p, m, strict, !neg && b.hi == *x)? else {
                return Ok(None);
            };
            y
        } else {
            Float::zero(p)
        };
        let dy = if let Some(d) = density {
            // f′(−a) = T(a)−a density(a), f′(a)=1−f′(−a).
            let product = B::at(|r| a.checked_mul(if r == Down { &d.lo } else { &d.hi }, w, r))?;
            let negative = t.sub(&product);
            let b = if neg { negative } else { one.sub(&negative) };
            let strict_low =
                !neg && (b.lo == half || (b.lo == one.lo && a >= Float::from_f64(2., 1, Nearest)));
            let Some(dy) = finish(&b, p, m, strict_low, neg && b.hi == half)? else {
                return Ok(None);
            };
            dy
        } else {
            Float::zero(p)
        };
        Ok(Some((y, dy)))
    })
}

impl Float {
    /// Correctly rounded sigmoid linear unit (SiLU or Swish), x σ(x).
    /// Finite inputs only. Both signs of zero are preserved.
    pub fn checked_silu(&self, p: u64, m: RoundingMode) -> Result<Self> {
        Ok(activation::<true, false>(self, Kind::Silu, p, m)?.0)
    }

    /// Correctly rounded SiLU derivative σ(x) + x σ(x) (1−σ(x)).
    pub fn checked_silu_derivative(&self, p: u64, m: RoundingMode) -> Result<Self> {
        Ok(activation::<false, true>(self, Kind::Silu, p, m)?.1)
    }

    /// Evaluate SiLU and its derivative with a shared logistic tail.
    pub fn checked_silu_and_derivative(&self, p: u64, m: RoundingMode) -> Result<(Self, Self)> {
        activation::<true, true>(self, Kind::Silu, p, m)
    }

    /// Correctly rounded Gaussian error linear unit (GELU), x Φ(x),
    /// using the standard normal distribution function. Finite inputs
    /// only. Both signs of zero are preserved.
    pub fn checked_gelu(&self, p: u64, m: RoundingMode) -> Result<Self> {
        Ok(activation::<true, false>(self, Kind::Gelu, p, m)?.0)
    }

    /// Correctly rounded GELU derivative Φ(x) + x exp(−x²/2)/√(2π).
    pub fn checked_gelu_derivative(&self, p: u64, m: RoundingMode) -> Result<Self> {
        Ok(activation::<false, true>(self, Kind::Gelu, p, m)?.1)
    }

    /// Evaluate GELU and its derivative with a shared Gaussian tail.
    pub fn checked_gelu_and_derivative(&self, p: u64, m: RoundingMode) -> Result<(Self, Self)> {
        activation::<true, true>(self, Kind::Gelu, p, m)
    }
}

// For a=|x| use c=y on the negative side and c=1−y on the
// positive side. Loss = ac + log1p(exp(−a)). The derivative is
// ±(c−σ(−a)). Neither formula subtracts two nearly equal large
// losses or depends on a previously rounded probability.
fn binary<const GRADIENT: bool>(
    x: &Float,
    y: &Float,
    p: u64,
    m: RoundingMode,
) -> Result<(Float, Float)> {
    let one = Float::from_f64(1., 1, Nearest);
    let zero = Float::zero(1);
    if !x.is_finite() || !y.is_finite() || y < &zero || y > &one {
        return Err(Error::Domain);
    }
    let p = p.max(1);
    if p > (1 << 24) - 48 {
        return Err(Error::ResourceLimit);
    }
    if y.is_zero() || y == &one {
        let z = if y.is_zero() { x.clone() } else { x.neg() };
        let loss = z.checked_softplus(p, m)?;
        let gradient = if !GRADIENT {
            Float::zero(p)
        } else if y.is_zero() {
            z.checked_sigmoid(p, m)?
        } else {
            let reverse = match m {
                Down => Up,
                Up => Down,
                _ => m,
            };
            z.checked_sigmoid(p, reverse)?.neg()
        };
        return Ok((loss, gradient));
    }
    let neg = x.is_sign_negative();
    let a = x.abs();
    let half = one.checked_ldexp(-1)?;
    refine_batch(p, |w| {
        let c = B::at(|r| {
            if neg {
                y.checked_round(w, r)
            } else {
                one.checked_sub(y, w, r)
            }
        })?;
        let linear = B {
            lo: a.checked_mul(&c.lo, w, Down)?,
            hi: a.checked_mul(&c.hi, w, Up)?,
        };
        // Both softplus(−a) and sigmoid(−a) are strictly between
        // zero and exp(−a), so huge logits need no extreme exponent.
        let distant = a > Float::from_int(&w.into(), 64, Up);
        let small = || -> Result<B> {
            Ok(B {
                lo: Float::zero(w),
                hi: one.checked_ldexp(-i128::from(w))?.round(w, Up),
            })
        };
        let log = if distant {
            small()?
        } else {
            B::at(|r| a.neg().checked_softplus(w, r))?
        };
        let range = B {
            lo: linear.lo.checked_add(&log.lo, w, Down)?,
            hi: linear.hi.checked_add(&log.hi, w, Up)?,
        };
        let Some(loss) = finish(&range, p, m, range.lo == linear.lo, false)? else {
            return Ok(None);
        };
        if !GRADIENT {
            return Ok(Some((loss, Float::zero(p))));
        }
        if x.is_zero() {
            let d = half.checked_sub(y, p, m)?;
            return Ok(Some((loss, if d.is_zero() { Float::zero(p) } else { d })));
        }
        // The derivative can be arbitrarily close to zero for a soft
        // target of 1/2. Center it at zero before evaluating tanh.
        if y == &half && a < one {
            return Ok(Some((
                loss,
                x.checked_ldexp(-1)?.checked_tanh(p, m)?.checked_ldexp(-1)?,
            )));
        }
        let t = if distant {
            small()?
        } else {
            B::at(|r| a.neg().checked_sigmoid(w, r))?
        };
        let d = c.sub(&t);
        let strict = d.hi == c.hi;
        let gradient = if neg {
            finish(&d.neg(), p, m, strict, t.hi == half)?
        } else {
            finish(&d, p, m, t.hi == half, strict)?
        };
        Ok(gradient.map(|g| (loss, g)))
    })
}

impl Float {
    /// Correctly rounded σ(x)(1−σ(x)), including the small derivative
    /// when the sigmoid itself would round to one.
    pub fn checked_sigmoid_derivative(&self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        let quarter = Float::from_f64(0.25, 1, Nearest);
        refine_batch(p, |w| {
            if self.is_zero() {
                return Ok(Some(quarter.round(p, m)));
            }
            let t = B::at(|r| self.abs().neg().checked_sigmoid(w, r))?;
            // u(1−u) increases on [0,1/2]. Evaluate the endpoints
            // separately to keep the strict upper bound at 1/4.
            let one = B::integer(1, w);
            let mut b = B {
                lo: t
                    .lo
                    .checked_mul(&one.lo.checked_sub(&t.lo, w, Down)?, w, Down)?,
                hi: t
                    .hi
                    .checked_mul(&one.hi.checked_sub(&t.hi, w, Up)?, w, Up)?,
            };
            if b.hi > quarter {
                b.hi = quarter.round(w, Up);
            }
            finish(&b, p, m, false, b.hi == quarter)
        })
    }

    /// Correctly rounded binary cross-entropy in nats, given this logit
    /// and a target probability in `[0, 1]`. Both inputs must be finite.
    pub fn checked_binary_cross_entropy_with_logits(
        &self,
        target: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(binary::<false>(self, target, p, m)?.0)
    }

    /// Binary cross-entropy and logit gradient σ(x)−target. Supports
    /// both hard labels and fractional targets such as label smoothing.
    pub fn checked_binary_cross_entropy_with_logits_and_gradient(
        &self,
        target: &Self,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Self)> {
        binary::<true>(self, target, p, m)
    }
}
