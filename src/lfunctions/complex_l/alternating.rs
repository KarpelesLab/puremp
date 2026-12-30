//! Derivatives of Dirichlet eta and beta. Stride 1 gives eta, 2 gives beta.
use super::{B, C, Error, Float, Nearest, Progressions, Result, RoundingMode, refine, start, work};
use crate::special::bounds::certify;

// On the positive real axis the first term is ln(2) 2^−s or ln(3) 3^−s.
// For s ≥ 2 the moments (ln n) n^−s decrease from n=2 on, so the next
// omitted moment bounds the error. Use this path for rapidly converging
// sums, including when the result lies far below the working precision
// of a difference of two L-values.
fn large(s: &Float, step: u64, w: u64) -> Result<B> {
    // The last base is at least 256 times the first, while the
    // ratio of logarithms is below 10. Reserve 16 bits for that ratio.
    if w > 8192 || s < &B::integer((w + 16).div_ceil(8), 14).lo {
        return Err(Error::ResourceLimit);
    }
    let exponent = s.neg();
    let mut sum = B::integer(0, w);
    for j in 1..=512 {
        let x = B::integer(1 + step * j, w);
        let log = B::at(|r| x.lo.checked_ln(w, r))?;
        let power = B::at(|r| x.lo.checked_pow(&exponent, w, r))?;
        let term = log.mul(&power)?;
        if j > 1 && term.hi < sum.lo.checked_ldexp(-(w as i64))? {
            return Ok(sum.widen(&term.hi));
        }
        sum = if j % 2 == 1 {
            sum.add(&term)
        } else {
            sum.sub(&term)
        };
    }
    Err(Error::ResourceLimit)
}

fn slope(s: &C, step: u64, p: u64, mode: RoundingMode) -> Result<C> {
    if s.im.is_zero() && s.re >= Float::from_f64(32., 1, Nearest) {
        let base = start(s, p)?.max(48);
        if base > 8192 {
            return Err(Error::ResourceLimit);
        }
        let cutoff = (base + 16).div_ceil(6);
        if s.re > Float::from_f64(256., 1, Nearest) || s.re >= B::integer(cutoff, 14).lo {
            if s.re > Float::from_f64((1u64 << 48) as f64, 1, Nearest) {
                return Err(Error::ResourceLimit);
            }
            let v = certify(base, p, mode, |w| large(&s.re, step, w).map(Some))?;
            return Ok(C::new(v, s.im.round(p, mode)));
        }
    }
    let base = work(s, p)?;
    refine(base, p, mode, |w| {
        // Two classes with opposite signs share an Euler–Maclaurin
        // plan. Near one their equal poles cancel before summation.
        let mut plan = Progressions::derivative(s, 2 * step, w)?;
        let (x, y) = plan.sum(1)?;
        let (a, b) = plan.sum(step + 1)?;
        let im = if s.im.is_zero() {
            B::point(&s.im.round(w, Nearest))
        } else {
            y.sub(&b)
        };
        Ok((x.sub(&a), im))
    })
}

fn real(s: &Float, step: u64, p: u64, mode: RoundingMode) -> Result<Float> {
    if s.is_infinite() && !s.is_sign_negative() && p > 0 {
        if p > 8160 || s.precision() > 8192 {
            return Err(Error::ResourceLimit);
        }
        return Ok(Float::zero(p));
    }
    Ok(slope(&C::new(s.clone(), Float::zero(1)), step, p, mode)?.re)
}

impl Float {
    /// Correctly rounded derivative η′(s) of Dirichlet eta with respect
    /// to s. At 1 this equals ln(2) (γ − ln(2)/2). At positive infinity
    /// the derivative is zero. See [`crate::lfunctions::DirichletCharacter`] for limits.
    pub fn checked_dirichlet_eta_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        real(self, 1, p, mode)
    }

    /// Correctly rounded derivative β′(s) of Dirichlet beta, equal to
    /// L′(s,χ₋₄). The limits of [`Self::checked_dirichlet_eta_derivative`] apply.
    pub fn checked_dirichlet_beta_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        real(self, 2, p, mode)
    }
}

impl C {
    /// Componentwise correctly rounded derivative of Dirichlet eta.
    /// Requires finite components. The derivative at 1 uses cancellation
    /// of the poles in the odd and even residue classes.
    pub fn checked_dirichlet_eta_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        slope(self, 1, p, mode)
    }

    /// Componentwise correctly rounded derivative of Dirichlet beta.
    /// Requires finite components. See [`crate::lfunctions::DirichletCharacter`] for limits.
    pub fn checked_dirichlet_beta_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        slope(self, 2, p, mode)
    }
}
