//! Shared integer products and fraction-free Gram–Schmidt for LLL, BKZ
//! and exact certification.
use crate::int::Int;
use alloc::{vec, vec::Vec};

pub(super) fn dot(a: &[Int], b: &[Int]) -> Int {
    if a.len() >= 8
        && let Some(s) = dot_short(a, b)
    {
        return s;
    }
    let mut s = Int::ZERO;
    for (x, y) in a.iter().zip(b) {
        if !x.is_zero() && !y.is_zero() {
            s.addmul(x, y);
        }
    }
    s
}

// Accumulate short products directly into separate positive and negative
// sums. One extra limb covers the sum of any slice of terms (the length
// fits in a usize). Wider products use the ordinary adaptive multiplier.
fn dot_short(a: &[Int], b: &[Int]) -> Option<Int> {
    use crate::int::Sign;
    use crate::limb::{adc, mac, sbb};
    const WORDS: usize = 24;
    let mut pos = [0u64; WORDS + 1];
    let mut neg = [0u64; WORDS + 1];
    let mut len = 1;
    for (x, y) in a.iter().zip(b) {
        if x.is_zero() || y.is_zero() {
            continue;
        }
        let acc = if x.is_negative() == y.is_negative() {
            &mut pos
        } else {
            &mut neg
        };
        let (u, v) = (x.limbs(), y.limbs());
        let width = u.len() + v.len();
        if width > WORDS {
            return None;
        }
        len = len.max(width + 1);
        for (i, &digit) in u.iter().enumerate() {
            let (row, top) = acc[i..].split_at_mut(v.len());
            let mut carry = 0;
            for (dst, &factor) in row.iter_mut().zip(v) {
                (*dst, carry) = mac(*dst, digit, factor, carry);
            }
            for dst in top {
                (*dst, carry) = adc(*dst, carry, 0);
                if carry == 0 {
                    break;
                }
            }
            debug_assert_eq!(carry, 0);
        }
    }
    let (large, small, sign) = if crate::nat::cmp_limbs(&pos[..len], &neg[..len]).is_lt() {
        (&mut neg, &pos, Sign::Negative)
    } else {
        (&mut pos, &neg, Sign::Positive)
    };
    let mut borrow = 0;
    for (dst, &src) in large[..len].iter_mut().zip(small) {
        (*dst, borrow) = sbb(*dst, src, borrow);
    }
    debug_assert_eq!(borrow, 0);
    while len > 1 && large[len - 1] == 0 {
        len -= 1;
    }
    Some(if len == 1 {
        let v = i128::from(large[0]);
        Int::from_i128(if sign == Sign::Negative { -v } else { v })
    } else {
        Int::from_limbs(sign, &large[..len])
    })
}

/// Lower triangle of the exact Gram matrix of `b`.
pub(super) fn gram_lower(b: &[Vec<Int>], parallel: bool) -> Vec<Vec<Int>> {
    let mut g = vec![Vec::new(); b.len()];
    gram_refresh(&mut g, b, 0, b.len(), parallel);
    g
}

/// Recompute entries touching `[lo, hi)`. Later rows need only the
/// changed columns. Each worker writes disjoint rows of the lower triangle.
pub(super) fn gram_refresh(
    g: &mut [Vec<Int>],
    b: &[Vec<Int>],
    lo: usize,
    hi: usize,
    parallel: bool,
) {
    if lo == hi {
        return;
    }
    let update = |start: usize, rows: &mut [Vec<Int>]| {
        for (i, row) in (start..).zip(rows) {
            if i < hi {
                row.clear();
                row.extend(b[..=i].iter().map(|v| dot(&b[i], v)));
            } else {
                for (entry, v) in row[lo..hi].iter_mut().zip(&b[lo..hi]) {
                    *entry = dot(&b[i], v);
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if parallel {
        let grain: usize = if crate::parallel::pooled() {
            8192
        } else {
            65_536
        };
        let work = (hi - lo).saturating_mul(b[0].len()).max(1);
        let n = b.len() - lo;
        let count = crate::parallel::workers(n, grain.div_ceil(work));
        if count > 1 {
            let chunk = n.div_ceil(count);
            crate::parallel::for_each_chunk_mut(&mut g[lo..], chunk, |i, part| {
                update(lo + i * chunk, part)
            });
            return;
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    update(lo, &mut g[lo..]);
}

/// Apply the fraction-free Gram–Schmidt recurrence through the supplied
/// prefixes of two rows. For a diagonal entry both prefixes are the same.
pub(super) fn bareiss(mut u: Int, d: &[Int], x: &[Int], y: &[Int]) -> Int {
    for (i, (a, b)) in x.iter().zip(y).enumerate() {
        u = d[i + 1].mul(&u);
        u.submul(a, b);
        if !d[i].is_one() {
            u = u.div_exact(&d[i]);
        }
    }
    u
}

/// Recover the same exact determinants and λ as [`super::integral_gram_schmidt`]
/// from a cached lower Gram triangle. Once columns before j are complete,
/// every remaining entry in column j uses only those earlier columns.
pub(super) fn gram_schmidt_columns(
    gram: &[Vec<Int>],
    _parallel: bool,
) -> Option<(Vec<Int>, Vec<Vec<Int>>)> {
    let n = gram.len();
    let mut d = vec![Int::ONE; n + 1];
    let mut lam = vec![vec![Int::ZERO; n]; n];
    for j in 0..n {
        let (top, rows) = lam.split_at_mut(j + 1);
        let pivot = &top[j][..j];
        d[j + 1] = bareiss(gram[j][j].clone(), &d, pivot, pivot);
        if d[j + 1].is_zero() {
            return None;
        }
        let fill = |start: usize, rows: &mut [Vec<Int>]| {
            for (row, g) in rows.iter_mut().zip(&gram[start..]) {
                row[j] = bareiss(g[j].clone(), &d, &row[..j], pivot);
            }
        };
        #[cfg(feature = "parallel")]
        if _parallel && j > 0 {
            // Each row performs j exact divisions on a growing determinant.
            // Require more work per fresh scoped thread than per pooled job.
            let limbs = (d[j].bit_len() as usize).div_ceil(64);
            let grain: usize = if crate::parallel::pooled() {
                2048
            } else {
                8192
            };
            let min_rows = grain.div_ceil(j.saturating_mul(limbs));
            let count = crate::parallel::workers(rows.len(), min_rows);
            if count > 1 {
                let chunk = rows.len().div_ceil(count);
                crate::parallel::for_each_chunk_mut(rows, chunk, |i, part| {
                    fill(j + 1 + i * chunk, part)
                });
                continue;
            }
        }
        fill(j + 1, rows);
    }
    Some((d, lam))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Nat, SeedRng};

    #[test]
    fn partial_refresh_preserves_the_other_columns() {
        let mut rng = SeedRng::new(78311);
        let mut rows: Vec<Vec<_>> = (0..72)
            .map(|_| {
                (0..80)
                    .map(|_| Int::from(Nat::random_bits(68, &mut rng)))
                    .collect()
            })
            .collect();
        let mut g = gram_lower(&rows, false);
        let mut update = || {
            for (lo, hi) in [(17, 17), (4, 52), (60, 72), (0, 1)] {
                for row in &mut rows[lo..hi] {
                    row.rotate_left(1);
                }
                gram_refresh(&mut g, &rows, lo, hi, true);
                assert_eq!(g, gram_lower(&rows, false));
            }
        };
        #[cfg(feature = "parallel-pool")]
        crate::parallel::ThreadPool::new(4)
            .unwrap()
            .install(&mut update);
        #[cfg(not(feature = "parallel-pool"))]
        update();
    }
}
