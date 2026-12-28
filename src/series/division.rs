//! Truncated division with an invertible constant coefficient.

use super::composition::product;
use crate::Field;
use alloc::vec::Vec;

// b₀ has already been inverted. The tail starts at b₁, so the needed
// coefficient at index k of b * q is at index k - 1 of tail * q.
pub(super) fn quotient<T: Field>(a: &[T], tail: &[T], inv: &T) -> Vec<T> {
    let n = a.len();
    let tail = &tail[..tail.len().min(n - 1)];
    if cfg!(feature = "poly")
        && T::EXACT
        && n >= 64
        && tail.len() >= n.div_ceil(2)
        && tail.iter().filter(|x| !x.is_zero()).count() >= tail.len().div_ceil(2)
    {
        let m = n.div_ceil(2);
        let mut low = quotient(&a[..m], tail, inv);
        // a - b * low vanishes modulo t^m, so solve for the remaining
        // n-m coefficients using only the high part of the residual.
        let zero = inv.zero();
        let prod = product(&low, tail, n - 1, &zero);
        let residual: Vec<_> = a[m..]
            .iter()
            .zip(&prod[m - 1..])
            .map(|(x, y)| x.clone() - y.clone())
            .collect();
        let high = if a[0] == a[0].one() && a[1..].iter().all(|x| x.is_zero()) {
            // Newton step for reciprocals. The known low half already
            // inverts b to sufficient order, including in characteristic 2.
            product(&residual, &low, n - m, &zero)
        } else {
            // Avoid computing a possibly dense inverse for a sparse answer.
            quotient(&residual, tail, inv)
        };
        low.extend(high);
        return low;
    }
    // Preserve the original evaluation order for rounded fields.
    let mut out: Vec<T> = Vec::with_capacity(n);
    for x in a {
        let mut v = x.clone();
        for (b, q) in tail.iter().zip(out.iter().rev()) {
            if !T::EXACT || (!q.is_zero() && !b.is_zero()) {
                v = v - b.clone() * q.clone();
            }
        }
        out.push(v * inv.clone());
    }
    out
}
