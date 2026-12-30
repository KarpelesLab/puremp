//! Finite character sums with exact checks for rational components.
use super::{DirichletCharacter, gcd, primes};
use crate::{
    Complex, Error, Float, Rational, Result, RoundingMode, complex::certified::refine,
    lfunctions::complex_l::root_of_unity, special::bounds::Bounds as B,
};
use alloc::{vec, vec::Vec};
use core::cell::OnceCell;

mod crt;
mod prefix;
mod trace;

type C = Complex<Float>;

fn work(p: u64) -> Result<u64> {
    match p {
        0 => Err(Error::Domain),
        1..=8160 => Ok((p + 32).max(48)),
        _ => Err(Error::ResourceLimit),
    }
}

fn zero(p: u64) -> C {
    C::new(Float::zero(p), Float::zero(p))
}

// lcm(q,r,4). Only the final multiplication by four may exceed usize
// on 32-bit targets.
fn common_order(q: usize, r: usize) -> u64 {
    let n = q / gcd(q, r) * r;
    (n / gcd(n, 4)) as u64 * 4
}

fn phi(q: usize) -> usize {
    primes(q).into_iter().fold(q, |n, p| n / p * (p - 1))
}

// ∑ c_j ζ_order^j / √scale. The common order includes i.
struct Sum {
    order: u64,
    terms: Vec<(u64, i64)>,
    scale: u64,
}

impl Sum {
    fn from_counts(counts: Vec<usize>, sign: i64) -> Self {
        let order = common_order(counts.len(), 1);
        let step = order / counts.len() as u64;
        let terms = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count != 0)
            .map(|(i, count)| (step * i as u64, sign * count as i64))
            .collect();
        Self {
            order,
            terms,
            scale: 1,
        }
    }

    fn approximation(&self, w: u64) -> Result<(B, B)> {
        let (mut x, mut y) = (B::integer(0, w), B::integer(0, w));
        for &(e, weight) in &self.terms {
            let (mut a, mut b) = root_of_unity(e, self.order, w)?;
            if weight.unsigned_abs() > 1 {
                let c = B::integer(weight.unsigned_abs(), w);
                a = a.mul(&c)?;
                b = b.mul(&c)?;
            }
            if weight < 0 {
                x = x.sub(&a);
                y = y.sub(&b);
            } else {
                x = x.add(&a);
                y = y.add(&b);
            }
        }
        if self.scale != 1 {
            let scale = B::at(|m| B::integer(self.scale, w).lo.checked_sqrt(w, m))?;
            x = x.div(&scale)?;
            y = y.div(&scale)?;
        }
        Ok((x, y))
    }

    fn rounded(&self, p: u64, mode: RoundingMode, base: u64) -> Result<C> {
        if self.terms.is_empty() {
            return Ok(zero(p));
        }
        round_sum(
            p,
            mode,
            base,
            self.terms.len() <= 128,
            |w| self.approximation(w),
            || self.rational_components(),
        )
    }
}

fn round_sum(
    p: u64,
    mode: RoundingMode,
    base: u64,
    eager: bool,
    approximate: impl Fn(u64) -> Result<(B, B)>,
    rational: impl Fn() -> [Option<Rational>; 2],
) -> Result<C> {
    let exact = OnceCell::new();
    let value = refine(base, p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        // For large sums first try inexpensive enclosure alone. If
        // rounding is ambiguous, a trace calculation detects exact
        // rational values including zero and every dyadic midpoint.
        if !eager && w == base && base + 64 <= 8192 {
            return approximate(w);
        }
        let components = exact.get_or_init(&rational);
        let (mut x, mut y) = if components.iter().all(Option::is_some) {
            (B::integer(0, w), B::integer(0, w))
        } else {
            approximate(w)?
        };
        for (v, c) in [&mut x, &mut y].into_iter().zip(components) {
            if let Some(r) = c {
                *v = B::at(|m| Ok(Float::from_rational(r, w, m)))?;
            }
        }
        Ok((x, y))
    })?;
    let positive_zero = |v: Float| if v.is_zero() { Float::zero(p) } else { v };
    Ok(C::new(positive_zero(value.re), positive_zero(value.im)))
}

impl DirichletCharacter {
    /// Gauss sum τ(χ) = ∑ χ(a) exp(2πi a/q) over residues modulo q.
    /// Each component is correctly rounded, including exact zeros.
    /// See [`Self::checked_gauss_sum_at`] for nonunit frequencies and limits.
    pub fn checked_gauss_sum(&self, p: u64, mode: RoundingMode) -> Result<C> {
        self.checked_gauss_sum_at(1, p, mode)
    }

    /// Gauss sum ∑ χ(a) exp(2πi a·frequency/q) over a full period.
    /// Handles imprimitive characters and arbitrary signed frequencies.
    /// Returns [`Error::Domain`] for zero precision and
    /// [`Error::ResourceLimit`] above 8192 working bits, including at
    /// least 32 guard bits, or if unable to certify the result.
    pub fn checked_gauss_sum_at(&self, frequency: i64, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(p)?;
        let q = self.modulus();
        let n = frequency.rem_euclid(q as i64) as usize;
        let g = gcd(q, n);
        let h = q / g;
        let f = self.conductor();
        // The additive character factors through h. Summing on each
        // fibre of the reduction on units gives zero unless f divides h.
        if !h.is_multiple_of(f) {
            return Ok(zero(p));
        }
        let primitive;
        let chi = if f == q {
            self
        } else {
            primitive = self.primitive();
            &primitive
        };
        // At h, change variables by the unit n/g. Inclusion-exclusion
        // at primes absent from f gives μ(h/f) χ*(h/f) τ(χ*).
        let d = h / f;
        let Some(a) = chi.exponent(d) else {
            return Ok(zero(p));
        };
        let factors = primes(d);
        if factors.iter().any(|&r| (d / r).is_multiple_of(r)) {
            return Ok(zero(p));
        }
        let b = chi
            .exponent(n / g)
            .expect("frequency divided by gcd is a unit");
        let phase = (a + chi.order() - b) % chi.order();
        let mut weight = if q == h { 1 } else { (phi(q) / phi(h)) as i64 };
        if factors.len() % 2 == 1 {
            weight = -weight;
        }

        if chi.is_real() {
            // τ(χ*) = i^parity √f for a primitive real character. Form
            // the entire squared magnitude exactly before rounding.
            let square = f as u64 * weight.unsigned_abs().pow(2);
            return refine(base, p, mode, |w| {
                if w > 8192 {
                    return Err(Error::ResourceLimit);
                }
                let mut radius = B::at(|m| B::integer(square, w).lo.checked_sqrt(w, m))?;
                if (weight < 0) != (phase != 0) {
                    radius = radius.neg();
                }
                let z = B::integer(0, w);
                Ok(if chi.parity() == 0 {
                    (radius, z)
                } else {
                    (z, radius)
                })
            });
        }
        chi.round_gauss(phase, weight, false, p, mode, base)
    }

    // For a primitive character, combine the two phases exactly before
    // evaluating the roots. The weight and rotation account for induction
    // and the frequency. Normalization divides by i^parity √q.
    fn gauss_terms(&self, phase: usize, weight: i64, normalize: bool) -> Sum {
        let q = self.modulus();
        let order = common_order(q, self.order());
        let additive = order / q as u64;
        let multiplicative = order / self.order() as u64;
        let offset = if normalize {
            self.parity() as u64 * (order / 4)
        } else {
            0
        };
        let terms = (0..q)
            .filter_map(|a| {
                let e = self.exponent(a)? + phase;
                let index =
                    (a as u64 * additive + e as u64 * multiplicative + order - offset) % order;
                Some((index, weight))
            })
            .collect();
        Sum {
            order,
            terms,
            scale: if normalize { q as u64 } else { 1 },
        }
    }

    /// Root number ε(χ) = τ(χ)/(iᵃ √q) for a primitive character of
    /// parity a. Every primitive real character gives exactly 1.
    /// Returns [`Error::Domain`] for an imprimitive character. To use its
    /// inducing character call [`Self::primitive`] first. The precision
    /// limits are the same as for [`Self::checked_gauss_sum_at`].
    pub fn checked_root_number(&self, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(p)?;
        if !self.is_primitive() {
            return Err(Error::Domain);
        }
        if self.is_real() {
            return Ok(C::new(Float::from_f64(1., p, mode), Float::zero(p)));
        }
        self.round_gauss(0, 1, true, p, mode, base)
    }

    /// Exact multiplicities in the Jacobi sum J(χ,ψ) = ∑ χ(a) ψ(1−a).
    /// For r the least common multiple of the character orders, returns
    /// a vector of length r. Entry j counts occurrences of exp(2πi j/r).
    /// Zero summands are omitted. The characters must have equal moduli.
    pub fn jacobi_sum_coefficients(&self, other: &Self) -> Result<Vec<usize>> {
        let q = self.modulus();
        if q != other.modulus() {
            return Err(Error::Domain);
        }
        let order = self.order() / gcd(self.order(), other.order()) * other.order();
        let (l, r) = (order / self.order(), order / other.order());
        let mut counts = vec![0; order];
        for a in 0..q {
            if let (Some(e), Some(f)) = (self.exponent(a), other.exponent(q + 1 - a)) {
                counts[(e * l + f * r) % order] += 1;
            }
        }
        Ok(counts)
    }

    /// Componentwise correctly rounded J(χ,ψ) = ∑ χ(a) ψ(1−a).
    /// Requires equal moduli. The precision limits are the same as
    /// for [`Self::checked_gauss_sum_at`].
    pub fn checked_jacobi_sum(&self, other: &Self, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(p)?;
        let c = self.jacobi_sum_coefficients(other)?;
        Sum::from_counts(c, 1).rounded(p, mode, base)
    }
}
