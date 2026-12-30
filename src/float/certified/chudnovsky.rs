//! Integer binary splitting for the Chudnovsky series.
//!
//! Write L(k) = A + Bk and C = 640320³ / 24. Then
//! π = 426880 √10005 / S, where
//! S = Σ (-1)^k L(k) ∏_{1≤j≤k} p(j)/q(j),
//! p(j) = (6j−5)(2j−1)(6j−1) and q(j) = C j³.

use crate::float::split_series;
use crate::{Int, Nat};

const A: u64 = 13_591_409;
const B: u64 = 545_140_134;
const C: u128 = 10_939_058_860_032_000;

// A node for [a,b) stores products P, Q and a signed numerator T
// with T/Q = Σ_{a≤k<b} (-1)^k L(k) ∏_{a≤j≤k} p(j)/q(j).
// Set p(0) = q(0) = 1. The sign uses the absolute term index so that
// every grouping, including parallel splits of odd lengths, is exact.
struct Node {
    p: Int,
    q: Int,
    t: Int,
}

fn split(a: u64, b: u64) -> Node {
    if b - a == 1 {
        if a == 0 {
            return Node {
                p: Int::ONE,
                q: Int::ONE,
                t: Int::from(A),
            };
        }
        // a < 23,000,000 throughout the working precision range.
        // Even C*a³ < 2^127. The product p*L can be wider.
        let k = u128::from(a);
        let p = Int::from_u128((6 * k - 5) * (2 * k - 1) * (6 * k - 1));
        let q = Int::from_u128(C * k * k * k);
        let t = p.mul_u64(A + B * a);
        return Node {
            p,
            q,
            t: if a & 1 == 0 { t } else { -t },
        };
    }
    let m = (a + b) / 2;
    merge(&split(a, m), &split(m, b))
}

fn merge(left: &Node, right: &Node) -> Node {
    Node {
        p: left.p.mul(&right.p),
        q: left.q.mul(&right.q),
        t: left.t.mul(&right.q).add(&left.p.mul(&right.t)),
    }
}

/// Error in units of 2^-w, including the final integer division.
pub(super) const RADIUS: u64 = 2;

/// Return a center for π in units of 2^-w.
pub(super) fn scaled<const PAR: bool>(w: u64) -> Int {
    // p(k)/q(k) < 72/C < 2^-47 and L(k+1)/L(k) < 42.
    // Alternation bounds the error after n terms by L(n)·2^(-47n)
    // < 2^-w since n < 23,000,000 implies L(n) < 2^54.
    let n = (w + 54).div_ceil(47);
    debug_assert!(n < 23_000_000);
    let Node { q, t, .. } = split_series::<PAR, _>(0, n, 512, split, merge);
    let q = q.into_magnitude();
    let t = t.into_magnitude();

    // For S and T/Q in [A-1,A], replacing S by T/Q costs
    // < 426880·101/(A-1)² scaled units. Replacing 2^w √10005 by
    // its floor costs < 426880/(A-1). Both are below 1/16.
    let root = Nat::from_u64(10_005).shl(2 * w).isqrt();

    // Keep the leading bits of Q and T before the last product.
    // Q/T = (q'+u)/(t'+v) for 0 ≤ u,v < 1, t' ≥ q'. Using q'/t'
    // introduces relative error ≤ 1/q'. When chopping, q' ≥ 2^(w+4),
    // so the absolute error is < 1/4 unit (scaled value < 4·2^w).
    // The last quotient truncates by < 1 unit, giving < 2 in total.
    let chop = q.bit_len().saturating_sub(w + 5);
    let q = q.shr(chop);
    let t = t.shr(chop);
    let a = root.mul_u64(426_880);
    #[cfg(feature = "parallel")]
    if PAR {
        return Int::from(a.mul_parallel(&q).div_rem(&t).unwrap().0);
    }
    Int::from(a.mul(&q).div_rem(&t).unwrap().0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_encloses_a_finer_independent_machin_interval() {
        // Cover term-count changes, word boundaries, and truncation of
        // the two large products in the last division.
        let reference = super::super::machin_half_pi::<false>(1040).mul_u64(2);
        for w in 0..=1024 {
            let shift = 1040 - w;
            let error = scaled::<false>(w).mul_2k(shift).sub(&reference).abs();
            assert!(error.add_u64(40) < Int::from(RADIUS).mul_2k(shift), "w={w}");
        }
    }
}
