//! First derivatives of completed Dirichlet L-functions.
use super::{
    B, C, DirichletCharacter, Error, Float, Nearest, Pair, Progressions, Rational, Result,
    RoundingMode, Up, add,
    arch_derivative::{arch_pair, pole_slope},
    derivative::{at_zero, log_integer, primitive_pair, product, remove_slope},
    half_shift, mul, real_power, refine, shift_work, work,
};
use crate::lfunctions::characters::primes;
use alloc::vec::Vec;

fn neg(x: Pair) -> Pair {
    (x.0.neg(), x.1.neg())
}

fn principal_zero(q: usize, primes: &[(usize, usize)], w: u64) -> Result<Pair> {
    // Λ(1−s) = −1/s + (γ−ln(4π))/2 + O(s).
    // Every prime contributes s ln p − (s ln p)²/2 + O(s³).
    let x = match primes {
        [] => return Err(Error::Domain),
        &[(p, _)] => {
            let log = B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(2)?.checked_ln(w, m))?;
            let gamma = B::at(|m| Float::checked_euler_gamma(w, m))?;
            let c = gamma.sub(&log).sub(&log_integer(q / p, w)?);
            c.mul(&log_integer(p, w)?)?.div(&B::integer(2, w))?
        }
        &[(p, _), (r, _)] => log_integer(p, w)?.mul(&log_integer(r, w)?)?.neg(),
        _ => B::integer(0, w),
    };
    Ok((x, B::integer(0, w)))
}

// For the principal character put V(z) = z Λ_q(1+z), and write
// V(z) = A(z) z ζ(1+z), with A containing the gamma and Euler
// factors. The first three log derivatives of A are a,b,c.
fn pole(q: usize, primes: &[(usize, usize)], z: &C, w: u64) -> Result<Pair> {
    let one = B::integer(1, w);
    let two = B::integer(2, w);
    let three = B::integer(3, w);
    let size = B::integer(q as u64, w);
    let coeff = Float::stieltjes_bounds(&Rational::ONE, 2, w)?;
    let gamma = &coeff[0];
    let log = B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(2)?.checked_ln(w, m))?;
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let zeta3 = B::at(|m| three.lo.checked_zeta(w, m))?;
    let mut a = log_integer(q, w)?.sub(&log).sub(gamma).div(&two)?;
    let mut b = pi.mul(&pi)?.div(&B::integer(8, w))?;
    let mut c = zeta3.mul(&B::integer(7, w))?.div(&B::integer(4, w))?.neg();
    let mut phi = q;
    for &(p, _) in primes {
        phi -= phi / p;
        let prime = B::integer(p as u64, w);
        let v = log_integer(p, w)?.div(&prime.sub(&one))?;
        let t = prime.mul(&v.mul(&v)?)?;
        a = a.add(&v);
        b = b.sub(&t);
        c = c.add(&t.mul(&prime.add(&one))?.mul(&v)?);
    }
    let root = B::at(|m| size.lo.checked_sqrt(w, m))?;
    let residue = B::integer(phi as u64, w).div(&root)?;
    let square = a.mul(&a)?;
    let second = square.add(&b);
    let third = a.mul(&square.add(&b.mul(&three)?))?.add(&c);
    // z ζ(1+z) = 1 + γ z − γ₁ z² + γ₂ z³/2 + O(z⁴).
    let quadratic = second.div(&two)?.add(&gamma.mul(&a)?).sub(&coeff[1]);
    let twice_cubic = third
        .div(&three)?
        .add(&gamma.mul(&second)?)
        .sub(&coeff[1].mul(&a)?.mul(&two)?)
        .add(&coeff[2]);
    // On |z|=1/2, partial summation gives |z ζ(1+z)| ≤ 3,
    // Euler's gamma integral gives |Γ((1+z)/2)| < 4 and
    // q^(3/4) ≤ 2^12. At most six primes contribute at most 2
    // each, hence |V| ≤ 2^22.
    pole_slope(
        z,
        &residue,
        &residue.mul(&quadratic)?,
        &residue.mul(&twice_cubic)?,
        &one.lo.checked_ldexp(33)?,
    )
}

// Near zero for q>1, absorb the pole of Λ(1−s) into the first
// missing factor, using the regular part Z(t) = ζ(t)−1/(t−1).
// s Λ(1−s) = −Γℝ(1−s) (1−s Z(1−s)).
fn cancel(s: &C, t: &C, prime: usize, w: u64) -> Result<(Pair, Pair)> {
    let (z, dz) = Progressions::regular_zeta_pair(t, w)?;
    let x = (
        B::point(&s.re.round(w, Nearest)),
        B::point(&s.im.round(w, Nearest)),
    );
    let mut v = neg(mul(&x, &z)?);
    v.0 = v.0.add(&B::integer(1, w));
    let d = add(&mul(&x, &dz)?, &neg(z));
    let (g, dg) = arch_pair(&half_shift(t, 0, w)?, 1, false, w)?;
    let regular = product((neg(g), dg), (v, d))?;
    product(regular, Progressions::divided_factor(s, prime, w)?)
}

// The reflected primitive factor carries the root number and one
// minus sign on differentiation. The induction factors stay at s.
fn primitive(
    chi: &DirichletCharacter,
    dual: Option<&DirichletCharacter>,
    t: &C,
    w: u64,
) -> Result<(Pair, Pair)> {
    let x = half_shift(t, chi.parity(), w)?;
    let l = primitive_pair(dual.unwrap_or(chi), t, w)?;
    let (value, slope) = product(arch_pair(&x, chi.modulus(), false, w)?, l)?;
    if dual.is_none() {
        Ok((value, slope))
    } else if chi.is_real() {
        Ok((value, neg(slope)))
    } else {
        let eps = chi.primitive_root_number_bounds(w)?;
        Ok((mul(&eps, &value)?, neg(mul(&eps, &slope)?)))
    }
}

impl DirichletCharacter {
    /// Componentwise correctly rounded derivative of the completion
    /// [`Self::checked_completed_l`] with respect to s. Includes the
    /// modulus, gamma and missing Euler factors. For primitive real
    /// characters the derivative is purely imaginary on Re(s) = 1/2.
    ///
    /// Trivial zeros are evaluated by reflection. Principal characters
    /// have a pole at 1, and modulus one also has a pole at 0. These
    /// give [`Error::Domain`]. The [module work limits](crate::lfunctions)
    /// apply.
    pub fn checked_completed_l_derivative(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(s, p)?;
        let one = Float::from_f64(1., 1, Nearest);
        let half = Float::from_f64(0.5, 1, Nearest);
        let q = self.modulus();
        let principal = self.is_principal();
        let origin = s.im.is_zero() && s.re.is_zero();
        if principal && ((s.im.is_zero() && s.re == one) || (origin && q == 1)) {
            return Err(Error::Domain);
        }
        let chi = self.primitive();
        let f = chi.modulus();
        let omitted: Vec<_> = primes(q)
            .into_iter()
            .filter_map(|r| chi.exponent(r).map(|e| (r, e)))
            .collect();
        if origin {
            if principal {
                return refine(base, p, mode, |w| {
                    if w > 8192 {
                        return Err(Error::ResourceLimit);
                    }
                    principal_zero(q, &omitted, w)
                });
            }
            let mut zeros = omitted.iter().filter(|(_, e)| *e == 0);
            if let Some(&(prime, _)) = zeros.next() {
                if zeros.next().is_some() {
                    return Ok(C::new(Float::zero(p), Float::zero(p)));
                }
                if self.parity() == 1 {
                    return at_zero(&chi, q, prime, true, base, p, mode);
                }
            }
        }
        let reflected = s.re < half;
        let dual = reflected.then(|| chi.conjugate());
        let on_line = self.is_real() && q == f && s.re == half;
        if on_line && s.im.is_zero() {
            return Ok(C::new(Float::zero(p), Float::zero(p)));
        }
        refine(base, p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            if principal && (!reflected || q == 1) {
                let (r, exact) = if reflected {
                    (s.re.neg(), core::cmp::Ordering::Equal)
                } else {
                    s.re.sub_ternary(&one, w, Nearest)
                };
                let radius = r.abs().add(&s.im.abs(), w, Up);
                if exact.is_eq() && radius <= one.checked_ldexp(-(w.div_ceil(2) as i64) - 24)? {
                    let z = C::new(r, if reflected { s.im.neg() } else { s.im.clone() });
                    let d = pole(q, &omitted, &z, w)?;
                    return Ok(if reflected { neg(d) } else { d });
                }
            }
            let w = shift_work(s, w);
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            let t = if reflected {
                let (r, exact) = one.sub_ternary(&s.re, w, Nearest);
                if !exact.is_eq() {
                    return Err(Error::ResourceLimit);
                }
                C::new(r, s.im.neg())
            } else {
                s.clone()
            };
            let near = Float::from_f64(1. / 64., 1, Nearest);
            let (mut pair, remaining) =
                if principal && q > 1 && s.re.abs() <= near && s.im.abs() <= near {
                    (cancel(s, &t, omitted[0].0, w)?, &omitted[1..])
                } else {
                    (primitive(&chi, dual.as_ref(), &t, w)?, &omitted[..])
                };
            if q != f {
                let factor = real_power(q / f, &half_shift(s, self.parity(), w)?, w)?;
                let log = log_integer(q / f, w)?.div(&B::integer(2, w))?;
                let d = (factor.0.mul(&log)?, factor.1.mul(&log)?);
                pair = product(pair, (factor, d))?;
            }
            let mut d = remove_slope(pair, remaining, chi.order(), s, w)?;
            if on_line {
                d.0 = B::integer(0, w);
            }
            if self.is_real() && s.im.is_zero() {
                d.1 = B::point(&s.im.round(w, Nearest));
            }
            Ok(d)
        })
    }
}

/// Componentwise correctly rounded derivative of Λ(s) = Γℝ(s) ζ(s).
/// The poles at 0 and 1 give [`Error::Domain`]. For the limits and
/// conventions see [`DirichletCharacter::checked_completed_l_derivative`].
pub fn checked_completed_zeta_derivative(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    DirichletCharacter::principal(1)?.checked_completed_l_derivative(s, p, mode)
}
