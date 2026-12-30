//! Work only at prime powers when multiplicativity has been verified.

use super::{
    DirichletSeries, EulerProductPlan, Int, MAX_LIMBS, Result, accumulate, charge, divide_power,
};
use alloc::vec;

#[derive(Clone, Copy)]
pub(super) enum Operation<'a> {
    Product(&'a DirichletSeries),
    Inverse,
    Power(i64, u64),
}

impl DirichletSeries {
    // Compare lengths and low limbs of a few coprime pairs first. This
    // avoids multiplying large inputs merely to decide whether to build
    // a plan. Passing this filter never suffices to use local operations.
    fn candidate(&self) -> bool {
        let a = &self.coefficients;
        a.len() >= 30
            && a[0].is_one()
            && [(2, 3), (2, 5), (3, 4), (3, 5), (5, 6)]
                .into_iter()
                .all(|(i, j)| {
                    let (x, y, z) = (&a[i - 1], &a[j - 1], &a[i * j - 1]);
                    if x.is_zero() || y.is_zero() {
                        return z.is_zero();
                    }
                    let bits = x.bit_len() + y.bit_len();
                    (bits - 1..=bits).contains(&z.bit_len())
                        && z.least_significant_limb()
                            == x.least_significant_limb()
                                .wrapping_mul(y.least_significant_limb())
                })
    }

    pub(super) fn local(&self, op: Operation<'_>) -> Option<Result<Self>> {
        let other = match op {
            Operation::Product(b) if !core::ptr::eq(self, b) => Some(b),
            _ => None,
        };
        if !self.candidate() || other.is_some_and(|b| !b.candidate()) {
            return None;
        }
        let plan = EulerProductPlan::for_order(self.through());
        if !plan.matches(self) || other.is_some_and(|b| !plan.matches(b)) {
            return None;
        }
        Some(plan.combine(self, op))
    }
}

impl EulerProductPlan {
    fn combine(&self, a: &DirichletSeries, op: Operation<'_>) -> Result<DirichletSeries> {
        let n = self.through();
        let a = &a.coefficients;
        let mut c = vec![Int::ZERO; n];
        c[0] = Int::ONE;
        let mut remaining = MAX_LIMBS - 1;
        for &p in &self.primes {
            let p = p as usize;
            let mut q = p;
            let mut j = 1i128;
            loop {
                // q=p^j. The endpoint terms use a(1)=b(1)=1.
                let mut x = match op {
                    Operation::Product(b) => a[q - 1].add(&b.coefficients[q - 1]),
                    Operation::Inverse => -&a[q - 1],
                    Operation::Power(r, _) => a[q - 1].mul(&Int::from_i128(i128::from(r) * j)),
                };
                charge(&mut remaining, &x)?;
                let mut d = p;
                for i in 1..j {
                    let m = q / d;
                    let left = &a[d - 1];
                    match op {
                        Operation::Product(b) => {
                            accumulate(&mut remaining, &mut x, left, &b.coefficients[m - 1], false)?
                        }
                        Operation::Inverse => {
                            accumulate(&mut remaining, &mut x, left, &c[m - 1], true)?
                        }
                        Operation::Power(r, s) => {
                            // At the prime powers, s j c_j =
                            // ∑_{i=1}^j (r i−s (j−i)) a_i c_{j−i}.
                            let weight = i128::from(r) * i - i128::from(s) * (j - i);
                            let scaled = c[m - 1].mul(&Int::from_i128(weight));
                            accumulate(&mut remaining, &mut x, left, &scaled, false)?;
                        }
                    }
                    d *= p;
                }
                if let Operation::Power(_, s) = op
                    && (j > 1 || s > 1)
                {
                    remaining += x.limbs().len();
                    x = divide_power(&x, &Int::ONE, j as u8, s)?;
                    charge(&mut remaining, &x)?;
                }
                c[q - 1] = x;
                if q > n / p {
                    break;
                }
                q *= p;
                j += 1;
            }
        }
        self.fill_mixed(&mut c, &mut remaining)?;
        Ok(DirichletSeries { coefficients: c })
    }
}
