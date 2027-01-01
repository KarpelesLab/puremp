//! Dirichlet eta and beta, including removable singularities and limits.
use super::DirichletCharacter;
use crate::{
    Complex, Error, Float, Int, Rational, Result, RoundingMode,
    complex::certified::{Progressions, mul, refine, start},
    special::bounds::{Bounds as B, certify},
};
use RoundingMode::{
    AwayFromZero, Nearest, TowardNegative as Down, TowardPositive as Up, TowardZero,
};

type C = Complex<Float>;

// The exact value is positive and strictly within half a spacing
// either above or below a representable endpoint.
fn nearby(endpoint: Float, above: bool, mode: RoundingMode) -> Float {
    match (above, mode) {
        (true, Up | AwayFromZero) => endpoint.next_up(),
        (false, Down | TowardZero) => endpoint.next_down(),
        _ => endpoint,
    }
}

// For real s>0, β(s) = E[1/(1+t)] where t = exp(−2x) and x has
// gamma density x^(s−1)exp(−x)/Γ(s). The kth moment is (2k+1)^−s.
// With D=T_n(3), P(t)=(D−T_n(1−2t))/(1+t) is a polynomial with
// |P(t)−D/(1+t)|≤1 on [0,1]. Use the exact Cohen–Rodriguez Villegas–
// Zagier coefficient recurrence, enclosing the one-unit error before
// division by D. No Bernoulli table or cancellation of poles is needed.
fn beta_positive(s: &Float, w: u64) -> Result<B> {
    let n = (2 * w + 2).div_ceil(5);
    let (mut prev, mut d) = (Int::ONE, Int::from(3));
    for _ in 2..=n {
        let next = d.mul_u64(6).sub(&prev);
        (prev, d) = (d, next);
    }
    let bound = |x: &Int| B::at(|m| Ok(Float::from_int(x, w, m)));
    let mut total = B::integer(0, w);
    let (mut b, mut c) = (Int::MINUS_ONE, d.neg());
    let minus_s = s.neg();
    for k in 0..n {
        c = b.sub(&c);
        let x = B::integer(2 * k + 1, w);
        let moment = B::at(|r| x.lo.checked_pow(&minus_s, w, r))?;
        total = total.add(&bound(&c)?.mul(&moment)?);
        b = b
            .mul_u64(2 * (n - k) * (n + k))
            .neg()
            .div_exact(&Int::from_u64((2 * k + 1) * (k + 1)));
    }
    total.widen(&B::integer(1, w).lo).div(&bound(&d)?)
}

fn eta_real(s: &Float, w: u64) -> Result<B> {
    let u = B::integer(1, w).sub(&B::point(s));
    // The correction retains relative accuracy even when s is very
    // close to one and the two factors have very different scales.
    let correction = B {
        lo: u.lo.checked_exp2m1(w, Down)?,
        hi: u.hi.checked_exp2m1(w, Up)?,
    };
    B::at(|m| s.checked_riemann_zeta(w, m))?.mul(&correction.neg())
}

fn real(s: &Float, p: u64, mode: RoundingMode, beta: bool) -> Result<Float> {
    if p == 0 || s.is_nan() || (s.is_infinite() && s.is_sign_negative()) {
        return Err(Error::Domain);
    }
    if p > 8160 || s.precision() > 8192 {
        return Err(Error::ResourceLimit);
    }
    let one = Float::from_f64(1., p, Nearest);
    if s.is_infinite() {
        return Ok(one);
    }
    // The alternating remainder is strictly between 0 and 2^−s
    // (η), or between 0 and 3^−s < 2^(−3s/2) (β).
    let cutoff = if beta {
        (2 * (p + 2)).div_ceil(3)
    } else {
        p + 2
    };
    if s >= &Float::from_int(&Int::from_u64(cutoff), 16, Nearest) {
        return Ok(nearby(one, false, mode));
    }
    if s == &one {
        return if beta {
            Float::checked_pi(p, mode)?.checked_ldexp(-2)
        } else {
            Float::checked_ln2(p, mode)
        };
    }
    let half = one.checked_ldexp(-1)?;
    if s.is_zero() {
        return Ok(half);
    }
    if s.abs() <= Float::from_int_exp(&Int::ONE, -(p as i64) - 3, 1, Nearest) {
        // For d=1 (η) or d=2 (β), subtract 1/2 in the Mellin integral.
        // The difference is s times the mean of tanh(d x/2)/(2x)
        // under Gamma(s+1,1). This continues to s>−1 and the mean is
        // strictly between 0 and d/4. The sign fixes directed rounding.
        return Ok(nearby(half, !s.is_sign_negative(), mode));
    }
    if beta && s == &Float::from_f64(2., 1, Nearest) {
        return Float::checked_catalan(p, mode);
    }
    if s.is_sign_negative() {
        if s.abs() > Float::from_f64(512., 1, Nearest) {
            return Err(Error::ResourceLimit);
        }
        if beta {
            return DirichletCharacter::quadratic(-4)?.checked_l(s, p, mode);
        }
        let n = s.abs().trunc().unwrap().to_u64().unwrap();
        if s == &Float::from_int(&Int::from_i64(-(n as i64)), 16, Nearest) {
            let zeta = DirichletCharacter::principal(1)?.l_at_nonpositive(n)?;
            let factor = Rational::from(Int::ONE.sub(&Int::ONE.mul_2k(n + 1)));
            return Ok(Float::from_rational(&zeta.mul(&factor), p, mode));
        }
        if s.abs() > Float::from_f64(256., 1, Nearest) {
            return Err(Error::ResourceLimit);
        }
    }
    let base = (p.max(s.precision()) + 32).max(48);
    certify(base, p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        if beta {
            beta_positive(s, w).map(Some)
        } else {
            eta_real(s, w).map(Some)
        }
    })
}

fn sin_bound(y: &B, w: u64) -> Result<B> {
    let radius = y.hi.sub(&y.lo, w, Up);
    Ok(B::at(|r| y.lo.checked_sin(w, r))?.widen(&radius))
}

// 1−2^(1−s), with the differences exp(x)−1 and cos(y)−1 computed
// separately. At s=1+it even the O(t²) real part must survive because
// it is multiplied by the pole of zeta before rounding.
fn eta_factor(s: &C, w: u64) -> Result<(B, B)> {
    let ln2 = B::at(|r| Float::checked_ln2(w, r))?;
    let x = B::integer(1, w).sub(&B::point(&s.re)).mul(&ln2)?;
    let y = ln2.mul(&B::point(&s.im))?.neg();
    let em1 = B {
        lo: x.lo.checked_expm1(w, Down)?,
        hi: x.hi.checked_expm1(w, Up)?,
    };
    let amplitude = x.exp()?;
    let half = sin_bound(&y.div(&B::integer(2, w))?, w)?;
    let t = amplitude.mul(&half.mul(&half)?)?;
    let real = t.add(&t).sub(&em1);
    Ok((real, amplitude.mul(&sin_bound(&y, w)?)?.neg()))
}

impl Float {
    /// Correctly rounded Dirichlet eta, the analytic continuation of
    /// ∑ (−1)ᵏ/(k+1)ˢ starting at k=0. At 1 returns ln 2. At positive
    /// infinity returns 1. The [Dirichlet character guide](DirichletCharacter)
    /// gives the argument, precision and work limits.
    pub fn checked_dirichlet_eta(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        real(self, p, mode, false)
    }
    /// Correctly rounded Dirichlet beta, the analytic continuation of
    /// ∑ (−1)ᵏ/(2k+1)ˢ starting at k=0. At 1 returns π/4 and at 2
    /// returns Catalan's constant. At positive infinity returns 1.
    /// See [`Self::checked_dirichlet_eta`] for limits.
    pub fn checked_dirichlet_beta(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        real(self, p, mode, true)
    }
}

impl C {
    /// Componentwise correctly rounded Dirichlet eta. On the real axis
    /// uses [`Float::checked_dirichlet_eta`] and preserves signed imaginary
    /// zero. See [`DirichletCharacter`] for limits.
    pub fn checked_dirichlet_eta(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let base = start(self, p)?.max(48);
        if self.im.is_zero() {
            return Ok(Self::new(
                self.re.checked_dirichlet_eta(p, mode)?,
                self.im.round(p, mode),
            ));
        }
        if self.re.abs() > Float::from_f64(256., 1, Nearest)
            || self.im.abs() > crate::complex::certified::zeta_height_limit()
            || [&self.re, &self.im]
                .iter()
                .any(|x| x.exponent().is_some_and(|e| e < -65536))
        {
            return Err(Error::ResourceLimit);
        }
        refine(base, p, mode, |w| {
            let zeta = Progressions::new(self, 1, w)?.sum(1)?;
            mul(&zeta, &eta_factor(self, w)?)
        })
    }
    /// Componentwise correctly rounded Dirichlet beta. Off the real axis
    /// evaluates L(s,χ₋₄) with [`DirichletCharacter::checked_complex_l`].
    /// Real arguments use [`Float::checked_dirichlet_beta`] and preserve
    /// signed imaginary zero.
    pub fn checked_dirichlet_beta(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        start(self, p)?;
        if self.im.is_zero() {
            return Ok(Self::new(
                self.re.checked_dirichlet_beta(p, mode)?,
                self.im.round(p, mode),
            ));
        }
        DirichletCharacter::quadratic(-4)?.checked_complex_l(self, p, mode)
    }
}
