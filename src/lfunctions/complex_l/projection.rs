//! Exact rational coordinates of √q Σ vⱼ ζʲ, with rational vⱼ.
//!
//! Work modulo X^n−1 for n = lcm(4, order), so both the character
//! values and i are powers of ζ_n. Multiply a polynomial P by
//! D = ∏_{p|n} (1−X^(n/p)), with one factor for each distinct prime.
//! D vanishes on precisely the nonprimitive nth roots. Thus P(ζ_n)=0
//! iff DP vanishes modulo X^n−1, since a rational polynomial vanishing
//! at one primitive root vanishes at all its conjugates. Each factor
//! takes a single pass of cyclic differences, without constructing Φ_n.
use super::{B, Int, Pair, Rational, Result, add, phase, zero};
use crate::{Float, lfunctions::characters::primes};
use alloc::{vec, vec::Vec};
use core::ops::Sub;

// Form (1−X^step)P in place. Each cycle has length n/step.
fn difference<T: Clone>(v: &mut [T], step: usize)
where
    for<'a> &'a T: Sub<&'a T, Output = T>,
{
    for i in 0..step {
        let mut previous = v[v.len() - step + i].clone();
        for current in v[i..].iter_mut().step_by(step) {
            let next = &*current - &previous;
            previous = core::mem::replace(current, next);
        }
    }
}

// q = b² u or 2 b² u for odd squarefree u. The sum of ζ_u^(a²)
// over a modulo u is √u for u ≡ 1 mod 4 and i√u for u ≡ 3 mod 4.
// When needed, multiply by √2 = ζ₈ + ζ₈⁻¹. If the required roots
// aren't present in this field, still recognize exact zeros.
fn sqrt_basis(q: usize, n: usize) -> Option<Vec<i32>> {
    let mut b = 1;
    let mut u = q;
    for p in primes(q) {
        while u.is_multiple_of(p * p) {
            b *= p;
            u /= p * p;
        }
    }
    let even = u.is_multiple_of(2);
    if even {
        u /= 2;
    }
    if !n.is_multiple_of(u) || (even && !n.is_multiple_of(8)) {
        return None;
    }
    let offset = if u % 4 == 3 { 3 * n / 4 } else { 0 };
    // Before differencing the ℓ¹ norm is at most 2q ≤ 2^17.
    // n ≤ 2^18 has at most six distinct prime factors.
    let mut basis = vec![0i32; n];
    for a in 0..u {
        let e = (a * a % u) * (n / u) + offset;
        if even {
            basis[(e + n / 8) % n] += b as i32;
            basis[(e + 7 * n / 8) % n] += b as i32;
        } else {
            basis[e % n] += b as i32;
        }
    }
    Some(basis)
}

// A real coordinate is √q P(ζ_n)/(2d), with d a common denominator.
// If DP is proportional to D√q, the proportionality constant times
// q/(2d) gives that coordinate exactly.
fn rational(poly: &[Int], basis: Option<&[i32]>, q: usize, d: &Int) -> Option<Rational> {
    let Some(i) = poly.iter().position(|x| !x.is_zero()) else {
        return Some(Rational::ZERO);
    };
    let basis = basis?;
    if basis[i] == 0 {
        return None;
    }
    let a = &poly[i];
    let b = Int::from(basis[i]);
    for (x, &y) in poly.iter().zip(basis) {
        if x.is_zero() != (y == 0) || (y != 0 && x.mul(&b) != a.mul(&Int::from(y))) {
            return None;
        }
    }
    Some(Rational::new(a.mul_u64(q as u64), d.mul(&b).mul_u64(2)))
}

fn coordinates(v: &[Rational], q: usize) -> [Option<Rational>; 2] {
    let n = match v.len() % 4 {
        0 => v.len(),
        2 => v.len() * 2,
        _ => v.len() * 4,
    };
    let d = v.iter().fold(Int::ONE, |a, x| a.lcm(x.denominator()));
    let mut basis = sqrt_basis(q, n);
    let steps: Vec<_> = primes(n).into_iter().map(|p| n / p).collect();
    if let Some(g) = &mut basis {
        for &step in &steps {
            difference(g, step);
        }
    }
    // Twice the real and imaginary coordinates of the unscaled
    // sum are S+conj(S) and −i(S−conj(S)), respectively.
    [false, true].map(|imaginary| {
        let shift = if imaginary { 3 * n / 4 } else { 0 };
        let mut poly = vec![Int::ZERO; n];
        for (i, x) in v.iter().enumerate() {
            if x.is_zero() {
                continue;
            }
            let j = i * (n / v.len());
            let c = x.numerator().mul(&d.div_exact(x.denominator()));
            poly[(shift + j) % n] += &c;
            let other = &mut poly[(shift + n - j) % n];
            if imaginary {
                *other -= &c;
            } else {
                *other += &c;
            }
        }
        for &step in &steps {
            difference(&mut poly, step);
        }
        rational(&poly, basis.as_deref(), q, &d)
    })
}

pub(super) struct Special<'a> {
    coefficients: &'a [Rational],
    scale: usize,
    exact: [Option<Rational>; 2],
}

impl<'a> Special<'a> {
    pub(super) fn new(coefficients: &'a [Rational], scale: usize) -> Self {
        Self {
            coefficients,
            scale,
            exact: coordinates(coefficients, scale),
        }
    }

    pub(super) fn at(&self, w: u64) -> Result<Pair> {
        let rational = |x: &Rational| B::at(|r| Ok(Float::from_rational(x, w, r)));
        let mut total = zero(w);
        if self.exact.iter().any(Option::is_none) {
            for (e, x) in self.coefficients.iter().enumerate() {
                if !x.is_zero() {
                    total = add(
                        &total,
                        &phase(
                            (rational(x)?, B::integer(0, w)),
                            e,
                            self.coefficients.len(),
                            w,
                        )?,
                    );
                }
            }
            if self.scale != 1 {
                let scale = B::at(|r| B::integer(self.scale as u64, w).lo.checked_sqrt(w, r))?;
                total = (total.0.mul(&scale)?, total.1.mul(&scale)?);
            }
        }
        for (component, exact) in [&mut total.0, &mut total.1].into_iter().zip(&self.exact) {
            if let Some(x) = exact {
                *component = rational(x)?;
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_scales() {
        let mut a = vec![Rational::ZERO; 8];
        a[1] = "1/8".parse().unwrap();
        a[7] = a[1].clone();
        assert_eq!(
            coordinates(&a, 32),
            [Some(Rational::ONE), Some(Rational::ZERO)]
        );
        let b = [0, 1, 0].map(Rational::from);
        assert_eq!(coordinates(&b, 27), [None, Some("9/2".parse().unwrap())]);
        let c = [0, 1, -1, -1, 1].map(Rational::from);
        assert_eq!(
            coordinates(&c, 5),
            [Some(Rational::from(5)), Some(Rational::ZERO)]
        );
    }
}
