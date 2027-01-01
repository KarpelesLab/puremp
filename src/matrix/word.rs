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

pub(crate) fn integers(a: &Matrix<Int>) -> Option<Vec<Int>> {
    let n = a.rows();
    if n < 6 || !a.is_square() {
        return None;
    }
    let bits = height(a.as_slice(), n, &[])?;
    characteristic(a.as_slice(), n, &[], Int::ONE, |_| bits)
}

#[cfg(feature = "rational")]
pub(crate) fn rationals(a: &Matrix<crate::Rational>) -> Option<Vec<crate::Rational>> {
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
    let poly = characteristic(&data, n, &scales, leading.clone(), |_| bits)?;
    Some(
        poly.into_iter()
            .map(|x| Rational::new(x, leading.clone()))
            .collect(),
    )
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
    let mut modulus = Int::ONE;
    let mut out = vec![Int::ZERO; d + 1];
    out[d] = leading;
    let mut active = d;
    for p in primes() {
        let Some(residues) = hessenberg(a, d, scales, p) else {
            continue;
        };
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
            let inverse = power(denominator, p - 2, p);
            for x in row {
                *x = mul(*x, inverse, p);
            }
        }
    }
    for j in 1..d {
        let Some(pivot) = (j..d).find(|&r| h[r * d + j - 1] != 0) else {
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
        let inv = power(h[j * d + j - 1], p - 2, p);
        for r in j + 1..d {
            let scale = mul(h[r * d + j - 1], inv, p);
            if scale == 0 {
                continue;
            }
            h[r * d + j - 1] = 0;
            for c in j..d {
                let x = h[r * d + c] + p - mul(scale, h[j * d + c], p);
                h[r * d + c] = if x >= p { x - p } else { x };
            }
            for row in h.chunks_exact_mut(d) {
                let x = row[j] + mul(scale, row[r], p);
                row[j] = if x >= p { x - p } else { x };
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
                for (x, &y) in next.iter_mut().zip(&polys[i]) {
                    let t = *x + p - mul(scale, y, p);
                    *x = if t >= p { t - p } else { t };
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
    polys.pop()
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(rationals(&a).unwrap(), a.charpoly_berkowitz());
    }
}
