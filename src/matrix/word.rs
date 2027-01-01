//! Word primes and modular arithmetic for exact matrix calculations.
use crate::{Int, Matrix};
use alloc::{vec, vec::Vec};

// Use distinct primes p = c·2³² + 1 < 2⁶¹. A witness with
// a^((p−1)/2) = −1 proves primality, since the order of a modulo
// every prime divisor is divisible by 2³², larger than √p.
pub(crate) fn primes() -> impl Iterator<Item = u64> {
    (1..1u32 << 29).step_by(3).rev().filter_map(|c| {
        let p = (u64::from(c) << 32) + 1;
        (power(3, (p - 1) / 2, p) == p - 1).then_some(p)
    })
}

pub(crate) fn residue(x: &Int, p: u64) -> u64 {
    let r = match x.limbs() {
        [] => return 0,
        [a] => a % p,
        _ => x.magnitude_ref().rem_small(p),
    };
    if x.is_negative() && r != 0 { p - r } else { r }
}

#[inline]
pub(crate) fn mul(x: u64, y: u64, p: u64) -> u64 {
    ((u128::from(x) * u128::from(y)) % u128::from(p)) as u64
}

pub(crate) fn power(mut x: u64, mut n: u64, p: u64) -> u64 {
    let mut y = 1;
    while n != 0 {
        if n & 1 != 0 {
            y = mul(y, x, p);
        }
        x = mul(x, x, p);
        n >>= 1;
    }
    y
}

// In det(X diag(s) − A), the sum of absolute values of the
// coefficients is bounded by ∏ᵢ(sᵢ + ∑ⱼ |Aᵢⱼ|). Expanding the
// product includes every term of the determinant. Empty scales mean
// sᵢ = 1. For extreme sizes leave the calculation to the ring method.
fn height(a: &[Int], n: usize, scales: &[Int]) -> Option<u32> {
    let mut bits = 0_u32;
    for (i, row) in a.chunks_exact(n).enumerate() {
        let mut sum = scales.get(i).cloned().unwrap_or(Int::ONE);
        for x in row {
            if x.is_negative() {
                sum -= x;
            } else {
                sum += x;
            }
        }
        bits = bits.checked_add(sum.bit_len())?;
        if bits > 1 << 20 {
            return None;
        }
    }
    Some(bits)
}

pub(crate) fn integers(a: &Matrix<Int>, parallel: bool) -> Option<Vec<Int>> {
    let n = a.rows();
    if n < 6 || !a.is_square() {
        return None;
    }
    let bits = height(a.as_slice(), n, &[])?;
    dense(a.as_slice(), n, &[], Int::ONE, bits, parallel)
}

#[cfg(feature = "rational")]
pub(crate) fn rationals(
    a: &Matrix<crate::Rational>,
    parallel: bool,
) -> Option<Vec<crate::Rational>> {
    use super::exact::{cleared, scale};
    use crate::Rational;
    let n = a.rows();
    if n < 7 || !a.is_square() {
        return None;
    }
    let scales: Vec<_> = a
        .as_slice()
        .chunks_exact(n)
        .map(|row| scale(row.iter()))
        .collect::<Option<_>>()?;
    let data: Vec<_> = a
        .as_slice()
        .chunks_exact(n)
        .zip(&scales)
        .flat_map(|(row, d)| row.iter().map(move |x| cleared(x, d)))
        .collect();
    let bits = height(&data, n, &scales)?;
    let leading = scales.iter().fold(Int::ONE, |d, x| d.mul(x));
    let poly = dense(&data, n, &scales, leading.clone(), bits, parallel)?;
    Some(
        poly.into_iter()
            .map(|x| Rational::new(x, leading.clone()))
            .collect(),
    )
}

#[cfg(feature = "parallel")]
macro_rules! parallel_characteristic {
    ($ty:ty, $dense:ident) => {
        impl Matrix<$ty> {
            /// Characteristic polynomial in ascending coefficient order.
            /// Evaluates independent prime images in parallel for large
            /// problems. Uses the same exact bounds and reconstruction as
            /// [`RingMatrix::charpoly`](crate::RingMatrix::charpoly).
            /// Requires a nonempty square matrix.
            pub fn charpoly_parallel(&self) -> Vec<$ty> {
                assert!(
                    self.is_square() && self.rows() > 0,
                    "expected a nonempty square matrix"
                );
                if self.rows() >= 4
                    && let Some(c) = super::characteristic::structured(self)
                {
                    return c;
                }
                $dense(self, true).unwrap_or_else(|| self.charpoly_berkowitz())
            }
        }
    };
}

#[cfg(feature = "parallel")]
parallel_characteristic!(Int, integers);
#[cfg(all(feature = "parallel", feature = "rational"))]
parallel_characteristic!(crate::Rational, rationals);

fn dense(
    a: &[Int],
    n: usize,
    scales: &[Int],
    leading: Int,
    bits: u32,
    _parallel: bool,
) -> Option<Vec<Int>> {
    #[cfg(feature = "parallel")]
    if _parallel && n >= 64 && crate::parallel::threads() > 1 {
        // Every selected prime supplies at least 60 bits of modulus.
        // Limit concurrent O(n²) workspaces and stored O(n) images.
        let count = (bits + 1).div_ceil(60) as usize;
        let max_workers = (1 << 22) / a.len();
        let min_per_worker = if n < 96 {
            4
        } else if n < 128 {
            2
        } else {
            1
        };
        if max_workers >= 2 && count >= 2 * min_per_worker && count <= (1 << 20) / n {
            let ps: Vec<_> = primes()
                .take_while(|&p| p > 1 << 60)
                .filter(|&p| residue(&leading, p) != 0)
                .take(count)
                .collect();
            if ps.len() == count {
                let images = crate::parallel::with_threads(max_workers, || {
                    crate::parallel::map_indices(ps.len(), min_per_worker, |i| {
                        let p = ps[i];
                        (
                            p,
                            hessenberg(a, n, scales, p).expect("row denominators are units"),
                        )
                    })
                });
                return reconstruct(n, leading, |_| bits, images);
            }
        }
    }
    characteristic(a, n, scales, leading, |_| bits)
}

// Reconstruct det(X diag(s) − A). The caller supplies ∏ sᵢ and
// bounds |[X^(d-k)] det| < 2^bits(k) for k = 1..=d. For Hecke
// operators the norm bound can be much smaller than the row bound.
pub(crate) fn characteristic(
    a: &[Int],
    d: usize,
    scales: &[Int],
    leading: Int,
    bits: impl Fn(usize) -> u32,
) -> Option<Vec<Int>> {
    let images = primes().filter_map(|p| Some((p, hessenberg(a, d, scales, p)?)));
    reconstruct(d, leading, bits, images)
}

fn reconstruct(
    d: usize,
    leading: Int,
    bits: impl Fn(usize) -> u32,
    images: impl IntoIterator<Item = (u64, Vec<u64>)>,
) -> Option<Vec<Int>> {
    let mut modulus = Int::ONE;
    let mut out = vec![Int::ZERO; d + 1];
    out[d] = leading;
    let mut active = d;
    for (p, residues) in images {
        let lead = residue(&out[d], p);
        let inverse = power(residue(&modulus, p), p - 2, p);
        for (x, &y) in out[..active].iter_mut().zip(&residues) {
            // x + M t ≡ det(diag(s)) y (mod p), with 0 ≤ x < Mp.
            let t = mul(mul(lead, y, p) + p - residue(x, p), inverse, p);
            x.addmul(&modulus, &Int::from(t));
        }
        modulus.mul_assign_u64(p);
        // Once M exceeds twice its bound, a coefficient has a
        // unique signed representative. Retire it immediately.
        while modulus.bit_len() > 1 + bits(d + 1 - active) {
            active -= 1;
            if out[active].mul_u64(2) > modulus {
                out[active] -= &modulus;
            }
            if active == 0 {
                return Some(out);
            }
        }
    }
    None
}

// Shoup's fixed-multiplier reduction. With b = floor(2^64 a/p)
// and 0 <= x < 2p, floor(b x / 2^64) underestimates floor(a x / p)
// by at most one. Thus the difference in the low word is in [0,2p)
// since 2p < 2^62. Keep this redundant range through the inner loops,
// adding and subtracting modulo 2p. Both 0 and p represent zero.
// Only the returned coefficients need canonical representatives.
fn multiplier(a: u64, p: u64) -> impl Fn(u64) -> u64 {
    // A scale produced by an earlier multiplication may be in
    // [p,2p). Reduce it once so the precomputed quotient fits in u64.
    let a = if a >= p { a - p } else { a };
    let b = ((u128::from(a) << 64) / u128::from(p)) as u64;
    move |x| {
        let q = ((u128::from(b) * u128::from(x)) >> 64) as u64;
        a.wrapping_mul(x).wrapping_sub(q.wrapping_mul(p))
    }
}

// Similarity transformations reduce to upper Hessenberg form in O(d³).
// Row operations on the left are paired with inverse column operations.
fn hessenberg(a: &[Int], d: usize, scales: &[Int], p: u64) -> Option<Vec<u64>> {
    let mut h: Vec<_> = a.iter().map(|x| residue(x, p)).collect();
    for (row, scale) in h.chunks_exact_mut(d).zip(scales) {
        let denominator = residue(scale, p);
        if denominator == 0 {
            return None;
        }
        if denominator != 1 {
            let scale = multiplier(power(denominator, p - 2, p), p);
            for x in row {
                *x = scale(*x);
            }
        }
    }
    let range = 2 * p;
    for j in 1..d {
        let Some(pivot) = (j..d).find(|&r| {
            let x = h[r * d + j - 1];
            x != 0 && x != p
        }) else {
            continue;
        };
        if pivot != j {
            for r in 0..d {
                h.swap(r * d + j, r * d + pivot);
            }
            for col in 0..d {
                h.swap(j * d + col, pivot * d + col);
            }
        }
        let inv = multiplier(power(h[j * d + j - 1], p - 2, p), p);
        for r in j + 1..d {
            let scale = inv(h[r * d + j - 1]);
            if scale == 0 || scale == p {
                continue;
            }
            let product = multiplier(scale, p);
            h[r * d + j - 1] = 0;
            for c in j..d {
                let x = h[r * d + c] + range - product(h[j * d + c]);
                h[r * d + c] = if x >= range { x - range } else { x };
            }
            for row in h.chunks_exact_mut(d) {
                let x = row[j] + product(row[r]);
                row[j] = if x >= range { x - range } else { x };
            }
        }
    }

    // Expand each leading principal determinant det(XI−H) along its
    // last column. A cofactor uses only a smaller leading determinant
    // and the intervening subdiagonal product.
    let mut polys = vec![vec![1u64]];
    for n in 1..=d {
        let mut next = vec![0u64; n + 1];
        next[1..].copy_from_slice(&polys[n - 1]);
        let mut sub = 1;
        for i in (0..n).rev() {
            let scale = mul(h[i * d + n - 1], sub, p);
            if scale != 0 {
                let product = multiplier(scale, p);
                for (x, &y) in next.iter_mut().zip(&polys[i]) {
                    let t = *x + range - product(y);
                    *x = if t >= range { t - range } else { t };
                }
            }
            if i > 0 {
                sub = mul(sub, h[i * d + i - 1], p);
                if sub == 0 {
                    break;
                }
            }
        }
        polys.push(next);
    }
    let mut out = polys.pop()?;
    for x in &mut out {
        if *x >= p {
            *x -= p
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_scaling_matches_wide_remainders() {
        for p in [2, 3, 97, 65537].into_iter().chain(primes().take(12)) {
            for a in [0, 1, p / 3, p / 2, p - 1, p, 2 * p - 1] {
                let scale = multiplier(a, p);
                for i in 0..257_u64 {
                    let x = i.wrapping_mul(0x9e3779b97f4a7c15) % (2 * p);
                    assert!(scale(x) < 2 * p);
                    assert_eq!(scale(x) % p, mul(a, x, p));
                }
                assert_eq!(scale(2 * p - 1) % p, mul(a, 2 * p - 1, p));
            }
        }
    }

    #[test]
    fn elimination_accepts_both_zero_representatives() {
        // In small characteristic the redundant representative p
        // occurs frequently after subtracting a multiple of a row.
        for d in 2..=9 {
            for seed in 0..9 {
                let a = Matrix::from_fn(d, d, |i, j| {
                    let v = ((seed + 3) * (i + 1) * (j + 2) + i * i + j + 17) % 29;
                    Int::from(v as i64 - 13)
                });
                let c = a.charpoly_berkowitz();
                for p in [2, 3, 5, 7, 11, 17, 19, 23] {
                    let expected: Vec<_> = c.iter().map(|x| residue(x, p)).collect();
                    assert_eq!(hessenberg(a.as_slice(), d, &[], p).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn hessenberg_pivoting_and_singular_blocks() {
        // The first subdiagonal pivot vanishes, and the final two
        // coordinates are an independent repeated-eigenvalue block.
        let a = Matrix::new(
            5,
            5,
            [
                1, 2, -3, 0, 0, 0, 4, 12, 0, 0, -7, 0, -5, 0, 0, 0, 0, 0, 6, 1, 0, 0, 0, 0, 6,
            ]
            .map(Int::from)
            .to_vec(),
        );
        let c = a.charpoly_berkowitz();
        for p in [2, 3, 5, 7, 11, primes().next().unwrap()] {
            let expected: Vec<_> = c.iter().map(|x| residue(x, p)).collect();
            assert_eq!(
                hessenberg(a.as_slice(), a.rows(), &[], p).unwrap(),
                expected
            );
        }
    }

    #[cfg(feature = "rational")]
    #[test]
    fn skip_primes_dividing_a_row_denominator() {
        use crate::Rational as Q;
        let d = primes().take(2).fold(Int::ONE, |v, p| v.mul_u64(p));
        let a = Matrix::from_fn(7, 7, |i, j| {
            let x = Int::from((i + 1) * (j + 3) % 17 + 1);
            Q::new(
                x,
                if i == 3 {
                    d.clone()
                } else {
                    Int::from(i + j + 1)
                },
            )
        });
        assert_eq!(rationals(&a, false).unwrap(), a.charpoly_berkowitz());
    }
}
