//! Multiplicativity of primitive Gauss sums at coprime moduli.

use super::super::Phase;
use super::{
    B, C, DirichletCharacter, Result, RoundingMode, Sum, common_order, gcd, primes, root_of_unity,
    round_sum,
};
use crate::complex::certified::mul;
use alloc::{vec, vec::Vec};

// A root of unity times the product of the nonreal local sums.
// The real factors contribute a single square root.
struct Product {
    order: u64,
    phase: u64,
    sums: Vec<Sum>,
    radicand: u64,
    normalize: bool,
    weight: i64,
}

impl Product {
    fn approximation(&self, w: u64) -> Result<(B, B)> {
        let mut z = root_of_unity(self.phase, self.order, w)?;
        for sum in &self.sums {
            z = mul(&z, &sum.approximation(w)?)?;
        }
        let mut factor = B::integer(self.weight.unsigned_abs(), w);
        if self.radicand != 1 {
            let root = B::at(|m| B::integer(self.radicand, w).lo.checked_sqrt(w, m))?;
            factor = if self.normalize {
                factor.div(&root)?
            } else {
                factor.mul(&root)?
            };
        }
        if self.weight < 0 {
            factor = factor.neg();
        }
        Ok((z.0.mul(&factor)?, z.1.mul(&factor)?))
    }
}

impl DirichletCharacter {
    // For q = h c with h and c coprime and c > 1, the residues
    // 1 + k c (0 ≤ k < h) lift Z/hZ with all other components 1.
    pub(in crate::lfunctions) fn local_character(&self, h: usize, c: usize) -> Self {
        let mut exponents = vec![Phase::ZERO; h];
        let mut common = self.order();
        for x in (1..self.modulus()).step_by(c) {
            let value = self.exponents[x];
            exponents[x % h] = value;
            if common != 1
                && let Some(e) = value.exponent()
            {
                common = gcd(common, e);
            }
        }
        Self::reduced(self.order(), exponents, common)
    }

    // By the Chinese remainder theorem, for h running over the exact
    // prime powers in q, τ(χ) = ∏ χ_h(q/h) τ(χ_h). Each χ_h is
    // primitive. Combine all rotations before numerical evaluation.
    fn gauss_product(&self, phase: usize, weight: i64, normalize: bool) -> Option<Product> {
        let q = self.modulus();
        let factors = primes(q);
        if factors.len() < 2 {
            return None;
        }
        let order = common_order(1, self.order());
        let mut rotation = phase as u64 * (order / self.order() as u64);
        let mut real_modulus = 1;
        let mut sums = Vec::new();
        for prime in factors {
            let mut c = q / prime;
            while c.is_multiple_of(prime) {
                c /= prime;
            }
            let h = q / c;
            let local = self.local_character(h, c);
            let e = local.exponent(c).expect("complementary modulus is a unit");
            rotation += e as u64 * (order / local.order() as u64);
            if local.is_real() {
                rotation += local.parity() as u64 * (order / 4);
                real_modulus *= h;
            } else {
                sums.push(local.gauss_terms(0, 1, false));
            }
        }
        if normalize && self.parity() == 1 {
            rotation += 3 * (order / 4);
        }
        // In the normalized case √real_modulus cancels from √q.
        let radicand = if normalize {
            q / real_modulus
        } else {
            real_modulus
        };
        Some(Product {
            order,
            phase: rotation % order,
            sums,
            radicand: radicand as u64,
            normalize,
            weight,
        })
    }

    pub(super) fn round_gauss(
        &self,
        phase: usize,
        weight: i64,
        normalize: bool,
        p: u64,
        mode: RoundingMode,
        base: u64,
    ) -> Result<C> {
        let direct = || self.gauss_terms(phase, weight, normalize);
        let Some(product) = self.gauss_product(phase, weight, normalize) else {
            return direct().rounded(p, mode, base);
        };
        // Expand the full period for the exact trace only if necessary.
        round_sum(
            p,
            mode,
            base,
            false,
            |w| product.approximation(w),
            || direct().rational_components(),
        )
    }

    // For reflection of a completed L-function, the caller needs an
    // enclosure of ε(χ) for a primitive nonreal χ, without rounding.
    pub(in crate::lfunctions) fn primitive_root_number_bounds(&self, w: u64) -> Result<(B, B)> {
        if let Some(product) = self.gauss_product(0, 1, true) {
            product.approximation(w)
        } else {
            self.gauss_terms(0, 1, true).approximation(w)
        }
    }
}
