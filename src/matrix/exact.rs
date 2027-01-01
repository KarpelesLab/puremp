//! Exact products for complete row blocks, shared by serial and parallel
//! multiplication and the leaves of Strassen–Winograd.
use crate::Int;
#[cfg(feature = "rational")]
use crate::Rational as Q;
use alloc::{vec, vec::Vec};

fn pack<'a>(xs: impl ExactSizeIterator<Item = &'a Int>) -> Option<(Vec<i64>, u32)> {
    let mut data = Vec::new();
    data.try_reserve_exact(xs.len()).ok()?;
    let mut occupied = 0;
    for x in xs {
        let y = x.to_i64()?;
        occupied |= y.unsigned_abs();
        data.push(y);
    }
    Some((data, u64::BITS - occupied.leading_zeros()))
}

// For k products of entries with magnitudes < 2^s and < 2^t,
// s+t+ceil(log2 k) bits bound every partial sum in absolute value.
// Thus the narrow loop needs no overflow test, even for cancellation.
fn compact<T, U>(
    a: &[T],
    b: &[T],
    inner: usize,
    cols: usize,
    out: &mut [U],
    integer: impl Fn(&T) -> &Int,
    mut finish: impl FnMut(usize, usize, Int) -> U,
) -> Option<()> {
    let (left, s) = pack(a.iter().map(&integer))?;
    let (right, t) = pack(b.iter().map(&integer))?;
    let bits = s + t + (usize::BITS - (inner - 1).leading_zeros());
    if bits > 127 {
        return None;
    }
    macro_rules! accumulate {
        ($word:ty) => {{
            let mut sums = vec![0 as $word; cols];
            for (i, (x, row)) in left
                .chunks_exact(inner)
                .zip(out.chunks_exact_mut(cols))
                .enumerate()
            {
                sums.fill(0);
                for (&v, y) in x.iter().zip(right.chunks_exact(cols)) {
                    if v != 0 {
                        for (sum, &w) in sums.iter_mut().zip(y) {
                            *sum += (v as $word) * (w as $word);
                        }
                    }
                }
                for (j, (z, &s)) in row.iter_mut().zip(&sums).enumerate() {
                    *z = finish(i, j, Int::from(s));
                }
            }
        }};
    }
    if bits <= 63 {
        accumulate!(i64);
    } else {
        accumulate!(i128);
    }
    Some(())
}

fn worth_packing(length: usize, inner: usize, cols: usize) -> bool {
    inner >= 4 && cols >= 4 && length / inner >= 4
}

pub(crate) fn integers(a: &[Int], b: &[Int], inner: usize, cols: usize, out: &mut [Int]) {
    if worth_packing(a.len(), inner, cols)
        && compact(a, b, inner, cols, out, |v| v, |_, _, x| x).is_some()
    {
        return;
    }
    for (left, row) in a.chunks_exact(inner).zip(out.chunks_exact_mut(cols)) {
        for (x, right) in left.iter().zip(b.chunks_exact(cols)) {
            if !x.is_zero() {
                for (z, y) in row.iter_mut().zip(right) {
                    z.addmul(x, y);
                }
            }
        }
    }
}

#[cfg(feature = "rational")]
pub(super) fn scale<'a>(xs: impl Iterator<Item = &'a Q>) -> Option<Int> {
    bounded_scale(xs, 512)
}

#[cfg(feature = "rational")]
fn bounded_scale<'a>(xs: impl Iterator<Item = &'a Q>, limit: u32) -> Option<Int> {
    let mut d = Int::ONE;
    for x in xs.filter(|x| !x.is_integer()) {
        let b = x.denominator();
        if b.bit_len() > limit {
            return None;
        }
        if d.is_one() {
            d = b.clone();
        } else if d != *b {
            d = d.lcm(b);
            if d.bit_len() > limit {
                return None;
            }
        }
    }
    Some(d)
}

// Solutions of linear systems often share a large determinant as a
// denominator. Permit a larger LCM only when the total bit cost of
// clearing nonzero entries stays close to the input denominator size.
// Zero entries need no scaling and do not contribute to the budget.
#[cfg(feature = "rational")]
fn product_scale<'a>(xs: impl Iterator<Item = &'a Q> + Clone) -> Option<Int> {
    if let Some(d) = scale(xs.clone()) {
        return Some(d);
    }
    let (mut bits, mut count) = (0u64, 0u64);
    for x in xs.clone().filter(|x| !x.is_zero()) {
        bits = bits.saturating_add(u64::from(x.denominator().bit_len()));
        count += 1;
    }
    let average = bits.checked_div(count)? as u32;
    let limit = average.saturating_add(average / 4);
    if limit <= 512 {
        return None;
    }
    bounded_scale(xs, limit)
}

#[cfg(feature = "rational")]
pub(super) fn cleared(x: &Q, d: &Int) -> Int {
    if x.is_zero() || x.denominator() == d {
        x.numerator().clone()
    } else {
        x.numerator().mul(&d.div_exact(x.denominator()))
    }
}

// D and E are diagonal. Form X = D A and Y = B E, and divide
// (X Y)[i,j] by D[i,i] E[j,j] once per output entry.
#[cfg(feature = "rational")]
fn scaled(a: &[Q], b: &[Q], inner: usize, cols: usize, out: &mut [Q]) -> Option<()> {
    let rows: Vec<_> = a
        .chunks_exact(inner)
        .map(|r| product_scale(r.iter()))
        .collect::<Option<_>>()?;
    let columns: Vec<_> = (0..cols)
        .map(|j| product_scale(b[j..].iter().step_by(cols)))
        .collect::<Option<_>>()?;
    let x: Vec<_> = a
        .chunks_exact(inner)
        .zip(&rows)
        .flat_map(|(row, d)| row.iter().map(move |v| cleared(v, d)))
        .collect();
    let y: Vec<_> = b
        .iter()
        .zip(columns.iter().cycle())
        .map(|(v, d)| cleared(v, d))
        .collect();
    let finish = |i: usize, j: usize, z: Int| Q::new(z, rows[i].mul(&columns[j]));
    if compact(&x, &y, inner, cols, out, |v| v, finish).is_some() {
        return Some(());
    }
    let mut sums = vec![Int::ZERO; cols];
    for (i, (left, row)) in x
        .chunks_exact(inner)
        .zip(out.chunks_exact_mut(cols))
        .enumerate()
    {
        for (v, right) in left.iter().zip(y.chunks_exact(cols)) {
            if !v.is_zero() {
                for (sum, w) in sums.iter_mut().zip(right) {
                    sum.addmul(v, w);
                }
            }
        }
        for (j, z) in row.iter_mut().enumerate() {
            *z = finish(i, j, core::mem::take(&mut sums[j]));
        }
    }
    Some(())
}

#[cfg(feature = "rational")]
pub(crate) fn rationals(a: &[Q], b: &[Q], inner: usize, cols: usize, out: &mut [Q]) {
    if worth_packing(a.len(), inner, cols) {
        if a.iter().chain(b).all(Q::is_integer) {
            if compact(a, b, inner, cols, out, Q::numerator, |_, _, x| {
                Q::from_integer(x)
            })
            .is_some()
            {
                return;
            }
        } else if inner >= 6 && scaled(a, b, inner, cols, out).is_some() {
            return;
        }
    }
    for (left, row) in a.chunks_exact(inner).zip(out.chunks_exact_mut(cols)) {
        for (x, right) in left.iter().zip(b.chunks_exact(cols)) {
            if !x.is_zero() {
                for (z, y) in row.iter_mut().zip(right) {
                    z.addmul(x, y);
                }
            }
        }
    }
}
