//! Formal logarithmic derivatives with the factor log p removed.
use super::{DirichletSeries, EulerProductPlan, MAX_LIMBS, accumulate, charge, check_order};
use crate::{Error, Int, Result};
use alloc::{vec, vec::Vec};

impl DirichletSeries {
    /// Integer coefficients of −F′/F with the factor log p omitted at pʲ.
    /// Returns b(1), …, b(N), vanishing away from positive prime powers.
    /// The prefix must be nonempty, normalized and multiplicative.
    #[doc = include_str!("../../../docs/log_derivative.md")]
    pub fn log_derivative_coefficients(&self) -> Result<Vec<Int>> {
        if self.coefficients.first() != Some(&Int::ONE) {
            return Err(Error::Domain);
        }
        let plan = EulerProductPlan::for_order(self.through());
        if !plan.matches(self) {
            return Err(Error::Domain);
        }
        plan.transform_powers(&self.coefficients, false)
    }

    /// Recover the unique multiplicative prefix with a(1) = 1 from the
    /// unweighted entries returned by [`Self::log_derivative_coefficients`].
    /// Empty input, nonzero terms outside positive prime powers and
    /// nonintegral solutions give [`Error::Domain`].
    pub fn from_log_derivative_coefficients(coefficients: &[Int]) -> Result<Self> {
        check_order(coefficients.len())?;
        if coefficients.first() != Some(&Int::ZERO) {
            return Err(Error::Domain);
        }
        let plan = EulerProductPlan::for_order(coefficients.len());
        let mut remaining = MAX_LIMBS;
        for (x, &[_, m]) in coefficients.iter().zip(&plan.splits) {
            if m > 1 && !x.is_zero() {
                return Err(Error::Domain);
            }
            charge(&mut remaining, x)?;
        }
        Ok(Self {
            coefficients: plan.transform_powers(coefficients, true)?,
        })
    }
}

impl EulerProductPlan {
    // X A' = A B, with A_j = a(p^j), B_j = b(p^j), A_0 = 1, B_0 = 0.
    // For j > 1 the middle sum over i = 1,…,j−1 is symmetric in A and B.
    // Thus the same traversal solves for B_j by subtraction or for A_j
    // by addition followed by exact division by j. At j = 1 simply copy.
    fn transform_powers(&self, input: &[Int], inverse: bool) -> Result<Vec<Int>> {
        let n = self.through();
        let mut out = vec![Int::ZERO; n];
        let mut remaining = MAX_LIMBS;
        if inverse {
            out[0] = Int::ONE;
            remaining -= 1;
        }
        for &prime in &self.primes {
            let p = prime as usize;
            charge(&mut remaining, &input[p - 1])?;
            out[p - 1] = input[p - 1].clone();
            let mut q = p;
            let mut j = 1u64;
            while q <= n / p {
                q *= p;
                j += 1;
                let mut x = if inverse {
                    input[q - 1].clone()
                } else {
                    input[q - 1].mul_u64(j)
                };
                charge(&mut remaining, &x)?;
                let mut r = p;
                while r < q {
                    let (a, b) = (&input[r - 1], &out[q / r - 1]);
                    if !a.is_zero() && !b.is_zero() {
                        accumulate(&mut remaining, &mut x, a, b, !inverse)?;
                    }
                    r *= p;
                }
                if inverse {
                    let (value, rem) = x.div_rem_trunc(&Int::from(j));
                    if !rem.is_zero() {
                        return Err(Error::Domain);
                    }
                    remaining += x.limbs().len() - value.limbs().len();
                    x = value;
                }
                out[q - 1] = x;
            }
        }
        if inverse {
            self.fill_mixed(&mut out, &mut remaining)?;
        }
        Ok(out)
    }
}
