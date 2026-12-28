//! Lower triangular recurrences for truncated quotients and linear ODEs.

use super::{composition::product, multiple};
use crate::{Error, Field, Result};
use alloc::vec::Vec;

pub(super) fn blocked<T: Field>(n: usize, tail: &[T]) -> bool {
    cfg!(feature = "poly")
        && T::EXACT
        && n >= 64
        && tail.len() >= n.div_ceil(2)
        && tail.iter().filter(|x| !x.is_zero()).count() >= tail.len().div_ceil(2)
}

// b₀ has already been inverted. The remaining diagonals are b₁,b₂,...
pub(super) fn quotient<T: Field>(a: &[T], tail: &[T], inv: &T) -> Result<Vec<T>> {
    let unit = T::EXACT && *inv == inv.one();
    if unit && tail.is_empty() {
        return Ok(a.to_vec());
    }
    solve(a, tail, 0, true, &|_, v| {
        Ok(if unit { v } else { v * inv.clone() })
    })
}

// y′ = a y + b has right side [y₀, b₀, b₁, ...] and main diagonal
// [1, 1, 2, 3, ...]. The first row sets the initial value.
pub(super) fn ode<T: Field>(rhs: &[T], a: &[T]) -> Result<Vec<T>> {
    let tail: Vec<_> = a.iter().cloned().map(|x| -x).collect();
    let one = rhs[0].one();
    solve(rhs, &tail, 0, false, &|i, v| {
        if i == 0 {
            Ok(v)
        } else {
            Ok(v * multiple(&one, i).inv().ok_or(Error::Domain)?)
        }
    })
}

// Solve d_i x_i + sum_{j<i} tail[i-j-1] x_j = rhs_i. The callback
// divides a residual by the main diagonal at the original row index.
fn solve<T: Field>(
    rhs: &[T],
    tail: &[T],
    offset: usize,
    constant_diagonal: bool,
    scale: &impl Fn(usize, T) -> Result<T>,
) -> Result<Vec<T>> {
    let n = rhs.len();
    let tail = &tail[..tail.len().min(n - 1)];
    if blocked(n, tail) {
        let m = n.div_ceil(2);
        let mut low = solve(&rhs[..m], tail, offset, constant_diagonal, scale)?;
        // The first m rows are satisfied. The contributions from low to
        // the remaining n-m rows form the high part of one product.
        let zero = rhs[0].zero();
        let prod = product(&low, tail, n - 1, &zero);
        let residual: Vec<_> = rhs[m..]
            .iter()
            .zip(&prod[m - 1..])
            .map(|(x, y)| x.clone() - y.clone())
            .collect();
        let high = if constant_diagonal
            && rhs[0] == rhs[0].one()
            && rhs[1..].iter().all(|x| x.is_zero())
        {
            // Newton step. The known low half already inverts b to
            // sufficient order, including in characteristic 2.
            product(&residual, &low, n - m, &zero)
        } else {
            solve(&residual, tail, offset + m, constant_diagonal, scale)?
        };
        low.extend(high);
        return Ok(low);
    }
    // A few widely separated diagonals otherwise cost a full scan of
    // every gap on every row. Retain all terms for rounded fields.
    let sparse = (T::EXACT
        && tail.len() >= 8
        && tail.iter().filter(|x| !x.is_zero()).count() <= tail.len() / 4)
        .then(|| {
            tail.iter()
                .enumerate()
                .filter(|(_, x)| !x.is_zero())
                .collect::<Vec<_>>()
        });
    let mut out: Vec<T> = Vec::with_capacity(n);
    for x in rhs {
        let mut v = x.clone();
        if let Some(active) = &sparse {
            for &(i, b) in active {
                if i >= out.len() {
                    break;
                }
                let q = &out[out.len() - 1 - i];
                if !q.is_zero() {
                    v = v - b.clone() * q.clone();
                }
            }
        } else {
            for (b, q) in tail.iter().zip(out.iter().rev()) {
                if !T::EXACT || (!q.is_zero() && !b.is_zero()) {
                    v = v - b.clone() * q.clone();
                }
            }
        }
        out.push(scale(offset + out.len(), v)?);
    }
    Ok(out)
}
