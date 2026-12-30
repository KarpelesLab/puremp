//! Products of dilated Euler functions and powers of the Jacobi theta series.

use super::{QExpansion, check_order, jacobi_power, product, sparse_power};
use crate::{Error, Int, Rational, Result};
use alloc::{vec, vec::Vec};

const MAX_FACTORS: usize = 64;
const MAX_EXPONENT: u32 = 512;
const MAX_DEGREE: usize = 8192;

impl QExpansion {
    /// Product of ∏_{m≥1}(1−q^{dm})ʳ over pairs (d, r). Negative powers
    /// expand reciprocals. The empty product is one. The degree limit is
    /// 8192. Use up to 64 pairs with 1 ≤ d ≤ 65,536 and ∑|r| ≤ 512.
    pub fn q_product(factors: &[(usize, i32)], through: usize) -> Result<Self> {
        expand(factors, through, false)
    }

    /// Product of η(dτ)ʳ over pairs (d, r), including the leading power
    /// q^{∑dr/24}. A fractional leading exponent gives [`Error::Domain`].
    /// The result starts at the smaller of zero and the leading exponent.
    /// The same limits apply as for [`Self::q_product`], with the degree
    /// counted from the first stored exponent. No modularity is assumed.
    pub fn eta_quotient(factors: &[(usize, i32)], through: usize) -> Result<Self> {
        expand(factors, through, true)
    }

    /// Generating function of unrestricted integer partitions, starting
    /// with p(0) = 1. The maximum degree is 8192.
    pub fn partitions(through: usize) -> Result<Self> {
        Self::q_product(&[(1, -1)], through)
    }

    /// Theta series (∑_{z∈ℤ} q^{z²})ᵈ of the standard integer lattice.
    /// The coefficient at n counts ordered signed representations of n
    /// as a sum of d squares. Requires d ≤ 512 and degree ≤ 8192.
    pub fn theta_series(dimension: u32, through: usize) -> Result<Self> {
        if dimension > MAX_EXPONENT || through > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        let terms: Vec<_> = (1..=through.isqrt()).map(|n| (n * n, 2)).collect();
        let values = sparse_power(&terms, i64::from(dimension), through)?;
        Self::new(0, values.into_iter().map(Rational::from).collect())
    }
}

fn expand(factors: &[(usize, i32)], through: usize, eta: bool) -> Result<QExpansion> {
    if factors.len() > MAX_FACTORS || through > MAX_DEGREE {
        return Err(Error::ResourceLimit);
    }
    let mut weight = MAX_EXPONENT;
    let mut total = 0i64;
    for &(d, r) in factors {
        if d == 0 {
            return Err(Error::Domain);
        }
        check_order(d)?;
        weight = weight
            .checked_sub(r.unsigned_abs())
            .ok_or(Error::ResourceLimit)?;
        total += d as i64 * i64::from(r);
    }
    if eta && total % 24 != 0 {
        return Err(Error::Domain);
    }
    let shift = if eta { total / 24 } else { 0 };
    let first = shift.min(0) as i32;
    if through + first.unsigned_abs() as usize > MAX_DEGREE {
        return Err(Error::ResourceLimit);
    }
    if shift > through as i64 {
        return QExpansion::new(0, vec![Rational::ZERO; through + 1]);
    }
    let order = (through as i64 - shift) as usize;
    let mut factors = factors.to_vec();
    factors.sort_unstable_by_key(|&(d, _)| d);
    let groups: Vec<_> = factors
        .chunk_by(|a, b| a.0 == b.0)
        .filter_map(|group| {
            let d = group[0].0;
            let r: i64 = group.iter().map(|&(_, r)| i64::from(r)).sum();
            (r != 0 && d <= order).then_some((d, r))
        })
        .collect();
    let result = if groups.len() >= 8 {
        Some(log_product(&groups, order)?)
    } else {
        simple_product(&groups, order)?
    };
    let mut c = vec![Rational::ZERO; (through as i32 - first + 1) as usize];
    let offset = shift.max(0) as usize;
    if let Some(values) = result {
        for (out, x) in c[offset..].iter_mut().zip(values) {
            *out = Rational::from(x);
        }
    } else {
        c[offset] = Rational::ONE;
    }
    QExpansion::new(first, c)
}

fn simple_product(groups: &[(usize, i64)], order: usize) -> Result<Option<Vec<Int>>> {
    let mut result: Option<Vec<Int>> = None;
    for &(d, r) in groups {
        if r.abs() == 1
            && let Some(prev) = &mut result
        {
            pentagonal_update(prev, d, r < 0);
            continue;
        }
        let mut values = euler_power(r, order / d)?;
        if d > 1 {
            // Dilate q to q^d in place, moving coefficients from high to low.
            let end = values.len();
            values.resize(order + 1, Int::ZERO);
            for n in (1..end).rev() {
                values.swap(n, n * d);
            }
        }
        result = Some(match result {
            None => values,
            Some(prev) => product(prev, values, order + 1)?,
        });
    }
    Ok(result)
}

// For H = ∏ F(qᵈ)^r, the logarithmic derivative qH′/H has
// coefficient b_n = −∑_{d|n} d r σ₁(n/d). With ∑|r| ≤ 512
// and n ≤ 8192, the absolute sum is ≤ 512 n² ≤ 2³⁵.
fn log_product(groups: &[(usize, i64)], order: usize) -> Result<Vec<Int>> {
    let mut sigma = vec![0i64; order + 1];
    for d in 1..=order {
        for x in sigma[d..].iter_mut().step_by(d) {
            *x += d as i64;
        }
    }
    let mut b = vec![0i64; order + 1];
    for &(d, r) in groups {
        for (v, s) in b[d..].iter_mut().step_by(d).zip(&sigma[1..]) {
            *v -= d as i64 * r * s;
        }
    }
    let b: Vec<_> = b.into_iter().map(Int::from).collect();
    let mut a = vec![Int::ZERO; order + 1];
    a[0] = Int::ONE;
    solve(&mut a, 0, &b)?;
    Ok(a)
}

// Solve n a_n = ∑_{i<n} a_i b_{n−i}. On entry a block holds
// all contributions from preceding blocks. Solve the left half,
// propagate its contribution by one convolution, then solve the right.
fn solve(a: &mut [Int], start: usize, b: &[Int]) -> Result<()> {
    let n = a.len();
    if n <= 64 {
        for i in 0..n {
            if start + i == 0 {
                continue;
            }
            let (left, right) = a.split_at_mut(i);
            for (x, y) in left.iter().rev().zip(&b[1..]) {
                right[0].addmul(x, y);
            }
            right[0] = right[0].div_exact(&Int::from(start + i));
        }
        return Ok(());
    }
    let half = n / 2;
    let (left, right) = a.split_at_mut(half);
    solve(left, start, b)?;
    let contribution = product(left.to_vec(), b[..n].to_vec(), n)?;
    for (x, y) in right.iter_mut().zip(&contribution[half..]) {
        *x += y;
    }
    solve(right, start + half, b)
}

// Euler's pentagonal number theorem gives the nonconstant terms of
// ∏(1−qᵐ). When r is a multiple of three, Jacobi's expansion is sparser.
fn euler_power(r: i64, through: usize) -> Result<Vec<Int>> {
    if r % 3 == 0 {
        return jacobi_power(r / 3, through);
    }
    if r == -1 {
        let mut values = vec![Int::ZERO; through + 1];
        values[0] = Int::ONE;
        pentagonal_update(&mut values, 1, true);
        return Ok(values);
    }
    sparse_power(&pentagonal_terms(through), r, through)
}

fn pentagonal_terms(through: usize) -> Vec<(usize, i64)> {
    let mut terms = Vec::new();
    for k in 1usize.. {
        let t = k * (3 * k - 1) / 2;
        if t > through {
            break;
        }
        let sign = if k.is_multiple_of(2) { 1 } else { -1 };
        terms.push((t, sign));
        if t + k <= through {
            terms.push((t + k, sign));
        }
    }
    terms
}

// Multiply by F(q^d) from high to low, or solve F(q^d) G = H from
// low to high. Each nonconstant pentagonal coefficient is ±1.
fn pentagonal_update(values: &mut [Int], d: usize, inverse: bool) {
    let mut terms = pentagonal_terms((values.len() - 1) / d);
    for (shift, sign) in &mut terms {
        *shift *= d;
        if inverse {
            *sign = -*sign;
        }
    }
    for i in 1..values.len() {
        let n = if inverse { i } else { values.len() - i };
        let (prefix, out) = values.split_at_mut(n);
        for &(shift, sign) in &terms {
            if shift > n {
                break;
            }
            let x = &prefix[n - shift];
            if sign > 0 {
                out[0] += x;
            } else {
                out[0] -= x;
            }
        }
    }
}
