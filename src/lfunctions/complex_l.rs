//! Enclose each residue class by Euler–Maclaurin, with a shared
//! Bernoulli table for all residues of a character.
use super::DirichletCharacter;
use crate::{
    Complex, Error, Float, Int, Rational, Result, RoundingMode,
    complex::certified::{Progressions, exp_bounds, log_gamma, mul, refine, start},
    special::bounds::Bounds as B,
};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

type C = Complex<Float>;
type Pair = (B, B);

mod derivative;

// Called by the real implementation after handling poles and exact values.
pub(super) fn l_real(chi: &DirichletCharacter, s: &Float, w: u64) -> Result<B> {
    let mut plan = Progressions::new(&C::new(s.clone(), Float::zero(1)), chi.modulus() as u64, w)?;
    let mut sum = B::integer(0, w);
    for a in 1..=chi.modulus() {
        sum = match chi.real_value(a)? {
            1 => sum.add(&plan.sum(a as u64)?.0),
            -1 => sum.sub(&plan.sum(a as u64)?.0),
            _ => sum,
        };
    }
    Ok(sum)
}

// Every residue, phase and shift index fits in 32 bits. Reserve enough
// precision for shifts by one, including the reflection 1−s.
fn work(s: &C, p: u64) -> Result<u64> {
    let w = start(s, p)?.max(48);
    if w > 8192
        || s.re.abs() > Float::from_f64(256., 1, Nearest)
        || s.im.abs() > Float::from_f64(1024., 1, Nearest)
        || [&s.re, &s.im]
            .iter()
            .any(|v| v.exponent().is_some_and(|e| e < -65536))
    {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

fn root(e: usize, order: usize, w: u64) -> Result<Pair> {
    root_of_unity(e as u64, order as u64, w)
}

// Products of additive and multiplicative characters can have order
// above 2³² even for a 16-bit modulus. Callers use 0 ≤ e < order ≤ 2³⁴
// and w ≥ 48, so the doubled exponents fit exactly.
pub(super) fn root_of_unity(e: u64, order: u64, w: u64) -> Result<Pair> {
    // Twelfth roots include every rational sine or cosine at a rational
    // turn. In particular, a shrinking interval around ±1/2 cannot
    // certify directed rounding if the angle itself is inexact.
    if (12 * e).is_multiple_of(order) {
        let j = (12 * e / order) as usize;
        let cos = |i: usize| -> Result<B> {
            let x = match i {
                0 | 6 => B::integer(1, w),
                3 | 9 => return Ok(B::integer(0, w)),
                2 | 4 | 8 | 10 => B::point(&Float::from_f64(0.5, w, Nearest)),
                _ => B::at(|r| Float::from_f64(0.75, w, r).checked_sqrt(w, r))?,
            };
            Ok(if (4..=8).contains(&i) { x.neg() } else { x })
        };
        return Ok((cos(j)?, cos((j + 9) % 12)?));
    }
    let turns = B::integer(2 * e, w).div(&B::integer(order, w))?;
    let (sl, cl) = turns.lo.checked_sin_cospi(w, Down)?;
    let (sh, ch) = turns.lo.checked_sin_cospi(w, Up)?;
    let (c, s) = (B { lo: cl, hi: ch }, B { lo: sl, hi: sh });
    if turns.lo == turns.hi {
        return Ok((c, s));
    }
    // Both derivatives have absolute value at most π, including at
    // extrema where evaluating just the two endpoints would be unsafe.
    let width = turns.hi.sub(&turns.lo, w, Up).checked_ldexp(2)?;
    Ok((c.widen(&width), s.widen(&width)))
}

fn zero(w: u64) -> Pair {
    (B::integer(0, w), B::integer(0, w))
}

fn add(x: &Pair, y: &Pair) -> Pair {
    (x.0.add(&y.0), x.1.add(&y.1))
}

fn phase(x: Pair, e: usize, order: usize, w: u64) -> Result<Pair> {
    if e == 0 {
        Ok(x)
    } else if e * 2 == order {
        Ok((x.0.neg(), x.1.neg()))
    } else {
        mul(&x, &root(e, order, w)?)
    }
}

fn l_sum(chi: &DirichletCharacter, s: &C, w: u64) -> Result<Pair> {
    if s.im.is_zero() && chi.is_real() {
        return Ok((l_real(chi, &s.re, w)?, B::integer(0, w)));
    }
    let mut plan = Progressions::new(s, chi.modulus() as u64, w)?;
    let mut total = zero(w);
    for a in 1..=chi.modulus() {
        if let Some(e) = chi.exponent(a) {
            let term = phase(plan.sum(a as u64)?, e, chi.order(), w)?;
            total = add(&total, &term);
        }
    }
    Ok(total)
}

// exp(z log b) for a positive integer b and an exactly supplied z.
fn real_power(b: usize, z: &C, w: u64) -> Result<Pair> {
    let base = B::integer(b as u64, w);
    if z.im.is_zero() {
        return Ok((
            B::at(|r| base.lo.checked_pow(&z.re, w, r))?,
            B::integer(0, w),
        ));
    }
    let t = B::at(|r| base.lo.checked_ln(w, r))?;
    exp_bounds(&t.mul(&B::point(&z.re))?, &t.mul(&B::point(&z.im))?)
}

// Euler factors at primes removed by induction to a larger modulus.
fn remove(
    mut value: Pair,
    primitive: &DirichletCharacter,
    modulus: usize,
    s: &C,
    w: u64,
) -> Result<Pair> {
    if primitive.modulus() != modulus {
        for prime in super::characters::primes(modulus) {
            if let Some(e) = primitive.exponent(prime) {
                let v = real_power(prime, &C::new(s.re.neg(), s.im.neg()), w)?;
                let t = phase(v, e, primitive.order(), w)?;
                value = mul(&value, &(B::integer(1, w).sub(&t.0), t.1.neg()))?;
            }
        }
    }
    Ok(value)
}

// At nonpositive integers the coefficients are rational. Combine roots
// for orders 1, 2, 3, 4 and 6 exactly first, including zero components
// and rational components on a directed-rounding boundary.
fn special(v: &[Rational], w: u64) -> Result<Pair> {
    let rational = |x: &Rational| B::at(|r| Ok(Float::from_rational(x, w, r)));
    match v.len() {
        1 => Ok((rational(&v[0])?, B::integer(0, w))),
        2 => Ok((rational(&v[0].sub(&v[1]))?, B::integer(0, w))),
        4 => Ok((rational(&v[0].sub(&v[2]))?, rational(&v[1].sub(&v[3]))?)),
        3 | 6 => {
            let (a, b, c) = if v.len() == 6 {
                // Convert sixth roots to 1, ζ₃ and ζ₃².
                (v[0].sub(&v[3]), v[2].sub(&v[5]), v[4].sub(&v[1]))
            } else {
                (v[0].clone(), v[1].clone(), v[2].clone())
            };
            let two = Rational::from(2);
            let x = a.sub(&b.add(&c).div(&two));
            let y = b.sub(&c).div(&two);
            let sqrt3 = B::at(|r| B::integer(3, w).lo.checked_sqrt(w, r))?;
            Ok((rational(&x)?, rational(&y)?.mul(&sqrt3)?))
        }
        _ => {
            let mut total = zero(w);
            for (e, x) in v.iter().enumerate() {
                if !x.is_zero() {
                    total = add(
                        &total,
                        &phase((rational(x)?, B::integer(0, w)), e, v.len(), w)?,
                    );
                }
            }
            Ok(total)
        }
    }
}

fn nonpositive(
    chi: &DirichletCharacter,
    n: u64,
    complete_at_zero: bool,
    p: u64,
    mode: RoundingMode,
    base: u64,
) -> Result<C> {
    if chi.parity() == (n % 2) as usize {
        return Ok(C::new(Float::zero(p), Float::zero(p)));
    }
    let v = chi.l_at_nonpositive_coefficients(n)?;
    refine(base, p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let (x, y) = special(&v, w)?;
        if complete_at_zero {
            // For odd χ the archimedean factor at 0 equals √q exactly.
            let scale = B::at(|r| B::integer(chi.modulus() as u64, w).lo.checked_sqrt(w, r))?;
            Ok((x.mul(&scale)?, y.mul(&scale)?))
        } else {
            Ok((x, y))
        }
    })
}

impl DirichletCharacter {
    /// Evaluates χ(n), with each component correctly rounded. Exact zeros
    /// are positive. A zero precision gives [`Error::Domain`]. The working
    /// precision, including guard bits, is limited to 8192 bits.
    pub fn checked_value(&self, n: usize, p: u64, mode: RoundingMode) -> Result<C> {
        if p == 0 {
            return Err(Error::Domain);
        }
        if p > 8192 - 32 {
            return Err(Error::ResourceLimit);
        }
        let Some(e) = self.exponent(n) else {
            return Ok(C::new(Float::zero(p), Float::zero(p)));
        };
        refine((p + 32).max(48), p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            root(e, self.order(), w)
        })
    }

    /// Componentwise correctly rounded L(s,χ). The only pole is at s=1
    /// for principal characters. At s=1 for other characters each
    /// residue class contributes its finite part. Nonpositive integer
    /// arguments use exact Bernoulli sums before evaluating the phases.
    ///
    /// Real characters at real s use [`Self::checked_l`]. For modulus
    /// one this is [`Complex::checked_riemann_zeta`]. See the
    /// [module documentation](crate::lfunctions) for work limits.
    pub fn checked_complex_l(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        start(s, p)?;
        if self.modulus() == 1 {
            return s.checked_riemann_zeta(p, mode);
        }
        if s.im.is_zero() && self.is_real() {
            return Ok(C::new(self.checked_l(&s.re, p, mode)?, s.im.round(p, mode)));
        }
        let base = work(s, p)?;
        if s.im.is_zero() && (s.re.is_zero() || s.re.is_sign_negative()) {
            let n = s.re.trunc().unwrap();
            if s.re == Float::from_int(&n, 16, Nearest) {
                return nonpositive(self, n.abs().to_u64().unwrap(), false, p, mode, base);
            }
        }
        let primitive = self.primitive();
        refine(base, p, mode, |w| {
            let value = l_sum(&primitive, s, w)?;
            remove(value, &primitive, self.modulus(), s, w)
        })
    }
}

// Return (s+a)/2 exactly, where a is the parity.
fn half_shift(s: &C, a: usize, w: u64) -> Result<C> {
    let (x, exact) = s.re.add_ternary(&B::integer(a as u64, w).lo, w, Nearest);
    if !exact.is_eq() {
        return Err(Error::ResourceLimit);
    }
    Ok(C::new(x.checked_ldexp(-1)?, s.im.checked_ldexp(-1)?))
}

// Γ(x) (q/π)^x for a real place, 2 Γ(x) (2π)^(-x) for a complex one.
fn arch(x: &C, q: usize, complex: bool, w: u64) -> Result<Pair> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let size = B::integer(q as u64, w);
    if !complex && x.im.is_zero() && x.re == Float::from_f64(0.5, 1, Nearest) {
        // Γ(1/2) cancels the square root of π exactly.
        return Ok((B::at(|r| size.lo.checked_sqrt(w, r))?, B::integer(0, w)));
    }
    let log_pi = B::at(|r| {
        Float::checked_pi(w, r)?
            .checked_ldexp(i64::from(complex))?
            .checked_ln(w, r)
    })?;
    let log_scale = B::at(|r| size.lo.checked_ln(w, r))?.sub(&log_pi);
    let real = log_scale.mul(&B::point(&x.re))?;
    let (re, im) = if x.im.is_zero() {
        let gamma = B::at(|r| x.re.checked_gamma(w, r))?;
        (gamma.mul(&real.exp()?)?, B::integer(0, w))
    } else {
        let imag = log_scale.mul(&B::point(&x.im))?;
        let gamma = log_gamma(x, w)?;
        exp_bounds(&gamma.0.add(&real), &gamma.1.add(&imag))?
    };
    if complex {
        Ok((re.add(&re), im.add(&im)))
    } else {
        Ok((re, im))
    }
}

fn shift_work(s: &C, base: u64) -> u64 {
    base.max(s.re.exponent().unwrap_or(0).min(0).unsigned_abs() + 16)
}

/// Componentwise correctly rounded Γℝ(s) = π^(−s/2) Γ(s/2).
/// Poles at zero and the negative even integers give [`Error::Domain`].
/// See the [module documentation](crate::lfunctions) for work limits.
pub fn checked_gamma_r(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    refine(shift_work(s, work(s, p)?), p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        arch(&half_shift(s, 0, w)?, 1, false, w)
    })
}

/// Componentwise correctly rounded Γℂ(s) = 2 (2π)^(−s) Γ(s).
/// Poles at nonpositive integers give [`Error::Domain`].
/// See the [module documentation](crate::lfunctions) for work limits.
pub fn checked_gamma_c(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    refine(shift_work(s, work(s, p)?), p, mode, |w| arch(s, 1, true, w))
}

// Functional equation multiplier τ(χ) / (i^a √q), for primitive χ.
// Primitive real characters have root number +1 by the quadratic
// Gauss sum evaluation, so no numerical sum is needed in that case.
fn reflect(chi: &DirichletCharacter, value: Pair, w: u64) -> Result<Pair> {
    if chi.is_real() {
        return Ok(value);
    }
    let q = chi.modulus();
    let mut tau = zero(w);
    for j in 1..q {
        if let Some(e) = chi.exponent(j) {
            tau = add(&tau, &phase(root(j, q, w)?, e, chi.order(), w)?);
        }
    }
    if chi.parity() == 1 {
        tau = (tau.1, tau.0.neg());
    }
    let scale = B::at(|r| B::integer(q as u64, w).lo.checked_sqrt(w, r))?;
    mul(&(tau.0.div(&scale)?, tau.1.div(&scale)?), &value)
}

// Λ(1,χ)=Λ(0,χ)=√f L(0,χ) for odd primitive real characters.
// Handle the induced factors exactly at 1, where (q/f) cancels their
// denominators. This includes the exact value Λ(1,χ_{−4})=1.
fn odd_one(primitive: &DirichletCharacter, q: usize, w: u64) -> Result<Pair> {
    let f = primitive.modulus();
    let mut value = primitive
        .l_at_nonpositive(0)?
        .mul(&Rational::from((q / f) as i64));
    for p in super::characters::primes(q) {
        let c = i64::from(primitive.real_value(p)?);
        value = value.mul(&Rational::new(Int::from(p as i64 - c), Int::from(p as i64)));
    }
    let v = B::at(|r| Ok(Float::from_rational(&value, w, r)))?;
    let scale = B::at(|r| B::integer(f as u64, w).lo.checked_sqrt(w, r))?;
    Ok((v.mul(&scale)?, B::integer(0, w)))
}

impl DirichletCharacter {
    /// Componentwise correctly rounded completed Dirichlet L-function
    /// (q/π)^((s+a)/2) Γ((s+a)/2) L(s,χ), using the modulus q and parity a.
    ///
    /// Uses the functional equation of the primitive character for
    /// Re(s) < 1/2, retaining the extra factors for induced characters.
    /// This also evaluates the removable singularities at trivial zeros.
    /// A pole gives [`Error::Domain`]. See the
    /// [module documentation](crate::lfunctions) for limits and conventions.
    pub fn checked_completed_l(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        let base = shift_work(s, work(s, p)?);
        let q = self.modulus();
        let primitive = self.primitive();
        let at_one = s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest);
        if at_one && self.is_principal() {
            return Err(Error::Domain);
        }
        if s.im.is_zero() && s.re.is_zero() {
            let primes = super::characters::primes(q);
            // Λ(s) of the Riemann zeta function has residue −1 at 0.
            // Each missing Euler factor (1−p^−s) has derivative ln p.
            if self.is_principal() {
                return match primes.as_slice() {
                    [] => Err(Error::Domain),
                    [prime] => refine(base, p, mode, |w| {
                        let x = B::at(|r| B::integer(*prime as u64, w).lo.checked_ln(w, r))?;
                        Ok((x.neg(), B::integer(0, w)))
                    }),
                    _ => Ok(C::new(Float::zero(p), Float::zero(p))),
                };
            }
            if primes.iter().any(|&r| primitive.exponent(r) == Some(0)) {
                return Ok(C::new(Float::zero(p), Float::zero(p)));
            }
            if self.parity() == 1 {
                return nonpositive(self, 0, true, p, mode, base);
            }
        }
        let half = Float::from_f64(0.5, 1, Nearest);
        let reflected = s.re < half;
        let dual = reflected.then(|| primitive.conjugate());
        refine(base, p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            if at_one && self.is_real() && self.parity() == 1 {
                return odd_one(&primitive, q, w);
            }
            let x = half_shift(s, self.parity(), w)?;
            let mut value = if let Some(dual) = &dual {
                let (re, exact) = B::integer(1, w).lo.sub_ternary(&s.re, w, Nearest);
                if !exact.is_eq() {
                    return Err(Error::ResourceLimit);
                }
                let t = C::new(re, s.im.neg());
                let l = l_sum(dual, &t, w)?;
                let factor = arch(
                    &half_shift(&t, self.parity(), w)?,
                    primitive.modulus(),
                    false,
                    w,
                )?;
                let mut v = reflect(&primitive, mul(&factor, &l)?, w)?;
                if q != primitive.modulus() {
                    v = mul(&v, &real_power(q / primitive.modulus(), &x, w)?)?;
                }
                v
            } else {
                let l = l_sum(&primitive, s, w)?;
                mul(&arch(&x, q, false, w)?, &l)?
            };
            value = remove(value, &primitive, q, s, w)?;
            // For a primitive real character the functional equation
            // identifies the two conjugate values on Re(s)=1/2.
            if self.is_real() && (s.im.is_zero() || (q == primitive.modulus() && s.re == half)) {
                value.1 = B::integer(0, w);
            }
            Ok(value)
        })
    }
}

/// Componentwise correctly rounded π^(−s/2) Γ(s/2) ζ(s).
/// This normalization has poles at 0 and 1 and is invariant under s ↦ 1−s.
/// See [`DirichletCharacter::checked_completed_l`] for details.
pub fn checked_completed_zeta(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    DirichletCharacter::principal(1)?.checked_completed_l(s, p, mode)
}
