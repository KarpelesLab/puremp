//! Checked machine arithmetic for dense tables. An unrepresentable
//! input or intermediate retries the exact integer implementation.

use super::{DirichletSeries, Error, Int, Result};
use alloc::{vec, vec::Vec};

fn words(a: &DirichletSeries) -> Option<Vec<i64>> {
    a.coefficients.iter().map(Int::to_i64).collect()
}

fn series(c: Vec<i64>) -> DirichletSeries {
    // All entries are at most one limb, including intermediate sums.
    DirichletSeries {
        coefficients: c.into_iter().map(Int::from).collect(),
    }
}

// Sampling controls only the algorithm choice. Sparse tables already
// skip most work in the arbitrary-precision loops.
pub(super) fn dense(a: &DirichletSeries) -> bool {
    a.through() >= 32 && a.coefficients[..32].iter().filter(|x| !x.is_zero()).count() >= 4
}

pub(super) fn convolve(a: &DirichletSeries, b: &DirichletSeries) -> Option<DirichletSeries> {
    let n = a.through();
    let left = words(a)?;
    let mut c = vec![0i64; n];
    if core::ptr::eq(a, b) {
        for i in 1..=n.isqrt() {
            let x = left[i - 1];
            if x == 0 {
                continue;
            }
            c[i * i - 1] = c[i * i - 1].checked_add(x.checked_mul(x)?)?;
            let twice = x.checked_mul(2)?;
            for (z, &y) in c[i * i - 1..].iter_mut().step_by(i).skip(1).zip(&left[i..]) {
                *z = z.checked_add(twice.checked_mul(y)?)?;
            }
        }
    } else {
        let right = words(b)?;
        for (i, &x) in left.iter().enumerate() {
            if x == 0 {
                continue;
            }
            for (z, &y) in c[i..].iter_mut().step_by(i + 1).zip(&right) {
                *z = z.checked_add(x.checked_mul(y)?)?;
            }
        }
    }
    Some(series(c))
}

pub(super) fn inverse(a: &DirichletSeries) -> Option<DirichletSeries> {
    let n = a.through();
    let left = words(a)?;
    // b(1) = a(1) = ±1. The m=1 pass contributes −a(d)
    // regardless of the sign, so initialize the remaining entries once.
    let mut c = Vec::with_capacity(n);
    let first = left[0];
    c.push(first);
    for &x in &left[1..] {
        c.push(x.checked_neg()?);
    }
    for m in 2..=n / 2 {
        let b = c[m - 1];
        if b == 0 {
            continue;
        }
        let factor = b.checked_mul(-first)?;
        for (z, &x) in c[2 * m - 1..].iter_mut().step_by(m).zip(&left[1..]) {
            *z = z.checked_add(factor.checked_mul(x)?)?;
        }
    }
    Some(series(c))
}

pub(super) fn power(
    a: &DirichletSeries,
    exponent: i64,
    denominator: u64,
    omega: &[u8],
) -> Option<Result<DirichletSeries>> {
    let denominator = i64::try_from(denominator).ok()?;
    let n = a.through();
    let left = words(a)?;
    let mut c = vec![0i64; n];
    let first = left[0];
    c[0] = first.checked_pow(u32::try_from(exponent.unsigned_abs()).ok()?)?;
    let mut scaled = vec![0i64; 1 + n.ilog2() as usize];
    for m in 1..=n {
        if c[m - 1] == 0 {
            continue;
        }
        let count = i64::from(omega[m]).checked_mul(denominator)?;
        if m > 1 && !(count == 1 && first == 1) {
            let divisor = first.checked_mul(count)?;
            let quotient = c[m - 1].checked_div(divisor)?;
            // Truncated division guarantees that the product fits.
            if denominator > 1 && quotient * divisor != c[m - 1] {
                return Some(Err(Error::Domain));
            }
            c[m - 1] = quotient;
        }
        if m > n / 2 {
            continue;
        }
        for j in 1..=(n / m).ilog2() {
            let weight = exponent.checked_mul(i64::from(j))?.checked_sub(count)?;
            scaled[j as usize] = c[m - 1].checked_mul(weight)?;
        }
        for (d, z) in (2..).zip(c[2 * m - 1..].iter_mut().step_by(m)) {
            let factor = scaled[usize::from(omega[d])];
            *z = z.checked_add(factor.checked_mul(left[d - 1])?)?;
        }
    }
    Some(Ok(series(c)))
}
