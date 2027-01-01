//! Relative entropy when the teacher and student almost agree.
use super::{backward::centered_gradient, *};
use crate::float::stable::round_interval;

type LossGradients = (Float, Vec<Float>, Vec<Float>);

// Both f(d) = exp(−d) − 1 + d and h(d) = d − ln(1+d) attain
// their minimum at zero and increase away from it on either side.
pub(super) fn remainder<const EXP: bool>(d: &B, w: u64) -> Result<B> {
    let eval = |x: &Float, m| {
        if EXP {
            x.neg().checked_expm1mx(w, m)
        } else {
            Ok(x.checked_log1pmx(w, if m == Down { Up } else { Down })?
                .neg())
        }
    };
    let zero = Float::zero(w);
    let (a, b) = if d.hi <= zero {
        (&d.hi, &d.lo)
    } else if d.lo >= zero {
        (&d.lo, &d.hi)
    } else {
        let (u, v) = (eval(&d.lo, Up)?, eval(&d.hi, Up)?);
        return Ok(B {
            lo: zero,
            hi: if u > v { u } else { v },
        });
    };
    Ok(B {
        lo: eval(a, Down)?,
        hi: eval(b, Up)?,
    })
}

// For a uniform teacher on two classes, D = ln cosh(d/2) is
// strictly below d²/8 by integrating tanh(t) < t for t > 0.
// This decides directed rounding even when d²/8 is a breakpoint.
fn binary<const GRAD: bool>(d: &B, p: u64, m: RoundingMode) -> Result<Option<LossGradients>> {
    let w = d.lo.precision();
    let t = d.lo.checked_ldexp(-1)?;
    let a = t.abs();
    let mut loss = log_tail(&B::at(|r| a.checked_coshm1(w, r))?, w)?;
    let cap = a.checked_mul(&a, w, Up)?.checked_ldexp(-1)?;
    let open = loss.hi >= cap;
    if open {
        loss.hi = cap;
    }
    let Some(value) = round_interval(&loss, p, m, false, open)? else {
        return Ok(None);
    };
    let mut dx = Vec::new();
    let mut dy = Vec::new();
    if GRAD {
        for z in [t.clone(), t.neg()] {
            dx.push(z.neg().checked_round(p, m)?.checked_ldexp(-1)?);
            dy.push(z.checked_tanh(p, m)?.checked_ldexp(-1)?);
        }
    }
    Ok(Some((value, dx, dy)))
}

pub(super) fn kl<const GRAD: bool>(
    mass: &Mass,
    gaps: &[B],
    mean: &B,
    p: u64,
    m: RoundingMode,
) -> Result<Option<LossGradients>> {
    if mass.ties == 2 && gaps.len() == 2 && gaps[1].lo == gaps[1].hi {
        return binary::<GRAD>(&gaps[1], p, m);
    }
    // For centered logit changes d, let R = E_p f(d), z = R − E_p d.
    // Then 1+z = E_p exp(−d), and D = R − h(z). Both terms are
    // quadratic, so the evaluation need not resolve a linear change
    // in a number close to one. The caller ensures |d| ≤ 1/4.
    let w = mass.total.lo.precision();
    let rs = gaps
        .iter()
        .map(|d| remainder::<true>(d, w))
        .collect::<Result<Vec<_>>>()?;
    let r = mass.mean(&rs, w)?;
    let z = r.sub(mean);
    let Some(loss) = round(&r.sub(&remainder::<false>(&z, w)?), p, m)? else {
        return Ok(None);
    };
    if !GRAD {
        return Ok(Some((loss, Vec::new(), Vec::new())));
    }
    let Some(dx) = centered_gradient(mass, gaps, mean, p, m)? else {
        return Ok(None);
    };
    let denom = mass.total.mul(&B::integer(1, w).add(&z))?;
    let mut dy = Vec::with_capacity(gaps.len());
    for ((d, rem), weight) in gaps.iter().zip(rs).zip(&mass.weights) {
        // qᵢ − pᵢ = pᵢ ((f(dᵢ) − R) − (dᵢ − E_p d)) / (1+z).
        let delta = rem.sub(&r).sub(&d.sub(mean));
        let Some(value) = round(&delta.mul(weight)?.div(&denom)?, p, m)? else {
            return Ok(None);
        };
        dy.push(value);
    }
    Ok(Some((loss, dx, dy)))
}
