//! Isolated coefficients by the first row of a factored Hecke operator.
use super::{
    LevelOneCuspForm, MAX_LIMBS, MAX_ORDER, ModularFormBasis, action, charge_rational,
    prime_powers, trace, trace_at,
};
use crate::{Int, Matrix, Rational, Result};
use alloc::{vec, vec::Vec};

impl LevelOneCuspForm {
    /// Fourier coefficient at qⁿ, including the zero constant term.
    /// Any machine-sized n whose prime divisors are at most 65,536 is
    /// supported. A larger prime divisor or a result exceeding 2²² limbs
    /// gives [`crate::Error::ResourceLimit`].
    pub fn coefficient(&self, n: usize) -> Result<Rational> {
        if n == 0 {
            return Ok(Rational::ZERO);
        }
        let d = self.coordinates.len().saturating_sub(1);
        let factors = prime_powers(n)?;
        // For n=mp with m ≤ d < p, a trace form needs just one
        // trace instead of the entire system of traces at p, …, dp.
        // Keep the factored method when n has only small prime factors.
        if n <= MAX_ORDER
            && let Some(&(p, _)) = factors.last()
            && p > d
            && n / p <= d
            && self.is_trace_form()?
        {
            return Ok(Rational::from(trace_at(self.weight, n)));
        }
        let row = coefficient_row(self.weight, d, factors)?;
        let mut x = Rational::ZERO;
        for (a, c) in row.into_iter().zip(self.coordinates.iter().skip(1)) {
            if !a.is_zero() && !c.is_zero() {
                x.addmul(&Rational::from(a), c);
            }
        }
        let mut remaining = MAX_LIMBS;
        charge_rational(&mut remaining, &x)?;
        Ok(x)
    }
}

// aₙ(f) = a₁(Tₙ f). Start with the first row for the largest prime
// appearing to exponent one, then apply the remaining prime powers on
// the right by matrix-vector products. No product of indices is needed.
pub(super) fn coefficient_row(
    weight: u32,
    d: usize,
    mut factors: Vec<(usize, usize)>,
) -> Result<Vec<Int>> {
    let mut row = vec![Int::ZERO; d];
    if d == 0 {
        return Ok(row);
    }
    row[0] = Int::ONE;
    if let Some(i) = factors.iter().rposition(|&(_, e)| e == 1) {
        let (p, _) = factors.remove(i);
        row = prime_row(weight, d, p)?;
    }
    for (p, e) in factors {
        let t = action(weight, d, p, None)?;
        let mut prev = row;
        row = apply(&prev, &t);
        if e > 1 {
            let scale = Int::from(p).pow(u64::from(weight - 1));
            for _ in 1..e {
                let mut next = apply(&row, &t);
                for (x, y) in next.iter_mut().zip(&prev) {
                    x.submul(&scale, y);
                }
                prev = row;
                row = next;
            }
        }
    }
    Ok(row)
}

fn apply(row: &[Int], t: &Matrix<Int>) -> Vec<Int> {
    let mut out = vec![Int::ZERO; row.len()];
    for (x, r) in row.iter().zip(t.as_slice().chunks_exact(row.len())) {
        if !x.is_zero() {
            for (y, a) in out.iter_mut().zip(r) {
                y.addmul(x, a);
            }
        }
    }
    out
}

fn prime_row(weight: u32, d: usize, p: usize) -> Result<Vec<Int>> {
    if d == 1 {
        return Ok(vec![trace_at(weight, p)]);
    }
    if p <= d.max(d * d / 4) {
        let b = ModularFormBasis::new(weight, p.max(d))?;
        return Ok((0..d).map(|i| b.cusp_entry(i, p).clone()).collect());
    }
    // Given Tₚ = ∑ cᵢ Tᵢ, only the first d coefficients of each
    // basis form are needed for the first row of Tₚ.
    let c = trace::prime_coordinates(weight, d, p)?;
    let b = ModularFormBasis::new(weight, d)?;
    let mut row = vec![Int::ZERO; d];
    for (i, x) in c.iter().enumerate() {
        for (j, y) in row[..=i].iter_mut().enumerate() {
            y.addmul(x, b.cusp_entry(j, i + 1));
        }
    }
    Ok(row)
}
