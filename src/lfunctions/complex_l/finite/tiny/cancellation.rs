//! Prove cancellation of a logarithmic moment with integer arithmetic.
//! Regard ln p as an indeterminate X_p and write ln n = Σ e_p(n) X_p.
//! For a sorted list of k primes the corresponding coefficient of M_k
//! is a positive multinomial times Σ a(n) ∏ e_p(n). Combine weights
//! before rounding. This needs no independence assumption on logarithms.
use super::{B, Entry, Float, Int, Result};
use crate::int_roots::primes_up_to;
use alloc::{collections::BTreeMap, vec::Vec};

struct Terms<'a> {
    weights: BTreeMap<Vec<u32>, Int>,
    key: Vec<u32>,
    budget: &'a mut usize,
}

impl Terms<'_> {
    fn charge(&mut self, cost: usize) -> Option<()> {
        *self.budget = self.budget.checked_sub(cost)?;
        Some(())
    }

    fn add(&mut self, v: &Int, factors: &[(u32, u64)], k: usize) -> Option<()> {
        self.charge(1 + v.limbs().len())?;
        if k == 0 {
            self.charge(self.key.len())?;
            let sum = self.weights.entry(self.key.clone()).or_default();
            *self.budget = self.budget.checked_sub(sum.limbs().len())?;
            *sum += v;
            return Some(());
        }
        for (i, &(p, exponent)) in factors.iter().enumerate() {
            self.key.push(p);
            self.add(&v.mul_u64(exponent), &factors[i..], k - 1)?;
            self.key.pop();
        }
        Some(())
    }

    fn expand(&mut self, a: &[Entry<'_>], k: usize) -> Option<()> {
        let primes = primes_up_to(a.last()?.0.isqrt() as u64);
        let mut factors = Vec::new();
        for &(j, v) in a {
            factors.clear();
            let mut m = j as u64;
            for &p in &primes {
                if p * p > m {
                    break;
                }
                self.charge(1)?;
                let mut exponent = 0;
                while m.is_multiple_of(p) {
                    m /= p;
                    exponent += 1;
                }
                if exponent != 0 {
                    factors.push((p as u32, exponent));
                }
            }
            if m > 1 {
                factors.push((m as u32, 1));
            }
            self.add(v, &factors, k)?;
        }
        Some(())
    }
}

// A depleted budget leaves the original numerical enclosure intact.
pub(super) fn moment(a: &[Entry<'_>], k: usize, w: u64, budget: &mut usize) -> Result<Option<B>> {
    let mut terms = Terms {
        weights: BTreeMap::new(),
        key: Vec::with_capacity(k),
        budget,
    };
    if terms.expand(a, k).is_none() {
        *terms.budget = 0;
        return Ok(None);
    }
    let mut sum = B::integer(0, w);
    let factorial = Int::factorial(k as u64);
    for (key, weight) in terms.weights {
        if weight.is_zero() {
            continue;
        }
        let Some(left) = terms.budget.checked_sub(32 * k) else {
            *terms.budget = 0;
            return Ok(None);
        };
        *terms.budget = left;
        let mut denominator = Int::ONE;
        for run in key.chunk_by(|a, b| a == b) {
            denominator = denominator.mul(&Int::factorial(run.len() as u64));
        }
        let c = weight.mul(&factorial.div_exact(&denominator));
        let mut value = B::at(|m| Ok(Float::from_int(&c, w, m)))?;
        for p in key {
            let x = B::integer(u64::from(p), w).lo;
            value = value.mul(&B::at(|m| x.checked_ln(w, m))?)?;
        }
        sum = sum.add(&value);
    }
    Ok(Some(sum))
}
