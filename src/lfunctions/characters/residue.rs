//! Finite evaluations of L(1,χ) for primitive quadratic characters.
use super::{Bounds as B, DirichletCharacter, Float, Int, Phase, Result, RoundingMode};
use crate::{ArithmeticScratch, Nat};
use RoundingMode::{Nearest, TowardNegative as Down};
use core::mem::swap;

// Keep the leading w bits after each multiplication. Truncation
// decreases the product by a relative amount less than 2^(1−w).
struct Product {
    mantissa: Nat,
    exponent: i64,
}

impl Product {
    fn one() -> Self {
        Self {
            mantissa: Nat::one(),
            exponent: 0,
        }
    }

    fn multiply(&mut self, v: &Nat, w: u64, tmp: &mut Nat, scratch: &mut ArithmeticScratch) {
        scratch.mul_into(tmp, &self.mantissa, v);
        let shift = tmp.bit_len().saturating_sub(w);
        tmp.shr_assign_bits(shift);
        swap(&mut self.mantissa, tmp);
        self.exponent += shift as i64 - w as i64;
    }

    fn value(self, w: u64) -> Float {
        Float::from_int_exp(&Int::from(self.mantissa), self.exponent, w, Nearest)
    }
}

impl DirichletCharacter {
    // Odd χ: the functional equation gives L(1)=πL(0)/√q.
    // Even χ: the cosine series of −ln(2 sin(πx)) and τ(χ)=√q
    // give −2/√q ∑_{a≤q/2} χ(a) ln sin(πa/q).
    pub(in crate::lfunctions) fn primitive_real_at_one(&self, w: u64) -> Result<B> {
        debug_assert!(self.order() == 2);
        let q = B::integer(self.modulus() as u64, w);
        let sqrt = B::at(|r| q.lo.checked_sqrt(w, r))?;
        if self.parity() == 1 {
            let l0 = self.l_at_nonpositive(0)?;
            let value = B::at(|r| Ok(Float::from_rational(&l0, w, r)))?;
            return value.mul(&B::at(|r| Float::checked_pi(w, r))?)?.div(&sqrt);
        }
        let log = self.log_sine_ratio(w)?;
        log.add(&log).div(&sqrt)
    }

    // Write θ = π/q, m = floor(q/2). Since ∑_{a≤m} χ(a) = 0,
    // replace sin(aθ) by u_a = sin(aθ)/sin(θ) in both products.
    // Then u₀ = 0, u₁ = 1 and u_{a+1} = (2−t)u_a − u_{a−1}
    // with t = 4 sin²(θ/2). The first half is increasing and
    // a/2 ≤ u_a ≤ a, by concavity of sine.
    fn log_sine_ratio(&self, w: u64) -> Result<B> {
        let q = self.modulus();
        let m = q / 2;
        let unit = B::integer(1, w).lo;
        let angle = unit.checked_div(&B::integer(2 * q as u64, w).lo, w, Down)?;
        let sine = angle.checked_sinpi(w, Down)?;
        let t = sine.checked_mul(&sine, w, Down)?.checked_ldexp(2)?;
        // With T = 2^w each downward rounding loses at most 2/T
        // relatively. Concavity carries the angle error to sine.
        // Squaring doubles both errors, so 0 ≤ t−t̂ ≤ 10t/T.
        let shift = -t.exponent().unwrap() as u64;
        let coefficient = t.significand().unwrap();
        let mut numerator = Product::one();
        let mut denominator = Product::one();
        let mut scratch = ArithmeticScratch::new();
        let mut tmp = Nat::zero();
        let mut v = Nat::one().shl(w);
        let mut delta = v.clone();
        // u₁ = 1 contributes the identity to the product.
        for &phase in &self.exponents[2..=m] {
            // V₀=0, V₁=T. Subtract floor(t̂ V_j) at j=a−1.
            // This adds a local error 0 ≤ e_j ≤ 1 + 50/q since
            // V_j ≤ jT by concavity and t ≤ π²/q². The error
            // V_a − T u_a = ∑_{j<a} e_j u_{a−j} is nonnegative
            // and increasing, so delta also stays nonnegative.
            scratch.mul_shr_into(&mut tmp, coefficient, &v, shift);
            delta.sub_assign_limbs(tmp.as_limbs());
            v.add_assign_limbs(delta.as_limbs());
            let product = match phase {
                Phase::ZERO => continue,
                Phase::ONE => &mut denominator,
                _ => &mut numerator,
            };
            product.multiply(&v, w, &mut tmp, &mut scratch);
        }

        // ∑_{j<a} u_{a−j} ≤ a²/2, so the relative error of V_a/T
        // is ≤ (1+50/q) a/T ≤ (m+25)/T. On taking logarithms,
        // each upward error is bounded by the same amount and each
        // product truncation costs −ln(1−2/T) ≤ 3/T.
        let a = numerator.value(w);
        let b = denominator.value(w);
        let log = B::at(|r| a.checked_div(&b, w, r)?.checked_ln(w, r))?;
        let error = B::integer((m * (m + 28)) as u64, w)
            .lo
            .checked_ldexp(-(w as i64))?;
        Ok(log.widen(&error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lfunctions::QuadraticZeta, special::bounds::certify};
    use RoundingMode::TowardPositive as Up;

    // Independent enclosure using the original logarithmic sum,
    // evaluating each sine and logarithm from scratch.
    fn direct(chi: &DirichletCharacter, w: u64) -> Result<B> {
        let q = chi.modulus();
        let d = B::integer(q as u64, w);
        let sqrt = B::at(|r| d.lo.checked_sqrt(w, r))?;
        let mut sum = B::integer(0, w);
        for a in 1..=q / 2 {
            let c = chi.real_value(a)?;
            if c == 0 {
                continue;
            }
            let x = B::integer(a as u64, w).div(&d)?;
            let term = B {
                lo: x.lo.checked_sinpi(w, Down)?.checked_ln(w, Down)?,
                hi: x.hi.checked_sinpi(w, Up)?.checked_ln(w, Up)?,
            };
            sum = if c == 1 {
                sum.sub(&term)
            } else {
                sum.add(&term)
            };
        }
        sum.add(&sum).div(&sqrt)
    }

    #[test]
    fn enclosures_contain_the_higher_precision_direct_sum() {
        for d in [5, 8, 12, 13, 24, 40, 65, 401, 1021] {
            let k = QuadraticZeta::new(d).unwrap();
            let chi = k.character();
            for w in [48, 63, 64, 65, 129, 257] {
                let bound = chi.primitive_real_at_one(w).unwrap();
                let exact = direct(chi, w + 64).unwrap();
                assert!(bound.lo <= exact.lo && exact.hi <= bound.hi, "D={d}, w={w}");
            }
        }
    }

    #[test]
    #[ignore = "paired release timings of the finite residue formulas"]
    fn quadratic_residue_timings() {
        use std::{
            hint::black_box,
            time::{Duration, Instant},
        };
        fn measure(n: u32, f: &impl Fn() -> Float) -> Duration {
            let start = Instant::now();
            for _ in 0..n {
                black_box(f());
            }
            start.elapsed() / n
        }
        for (d, n) in [(5, 128), (401, 8), (4093, 1), (65521, 1)] {
            let k = QuadraticZeta::new(d).unwrap();
            for p in [80, 192] {
                let old =
                    || certify(p + 32, p, Nearest, |w| direct(k.character(), w).map(Some)).unwrap();
                let new = || k.checked_residue(p, Nearest).unwrap();
                assert_eq!(old(), new());
                let mut a = [Duration::ZERO; 7];
                let mut b = a;
                for i in 0..7 {
                    if i % 2 == 0 {
                        a[i] = measure(n, &old);
                        b[i] = measure(n, &new);
                    } else {
                        b[i] = measure(n, &new);
                        a[i] = measure(n, &old);
                    }
                }
                a.sort_unstable();
                b.sort_unstable();
                std::println!("D={d} p={p} direct {:?}, recurrence {:?}", a[3], b[3]);
            }
        }
    }
}
