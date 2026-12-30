//! Characteristic polynomials of cusp operators and local denominators.
use super::{ModularFormBasis, index};
use crate::{Error, Int, Matrix, Nat, Poly, Result, RingMatrix, lfunctions::EulerFactor};
use alloc::{vec, vec::Vec};

impl ModularFormBasis {
    /// Monic characteristic polynomial det(XI−Tₘ) on the cusp space.
    /// Coefficients are in ascending order. The zero space gives one.
    /// Supports 1 ≤ m ≤ 65,536 regardless of the basis precision.
    pub fn cusp_hecke_polynomial(&self, m: usize) -> Result<Poly<Int>> {
        if m == 1 {
            let d = self.cusp_dimension() as u64;
            let coefficients = (0..=d).map(|i| {
                let a = Int::binomial(d, i);
                if (d - i).is_multiple_of(2) { a } else { -a }
            });
            return Ok(Poly::new(coefficients.collect()));
        }
        let matrix = self.cusp_hecke_matrix(m)?;
        Ok(Poly::new(characteristic(&matrix, self.weight(), m)))
    }

    /// Product of the local factors of all normalized cusp eigenforms,
    /// including every conjugate, at a prime p ≤ 65,536. The denominator
    /// is det(I − TₚX + p^(k−1) X² I), of degree twice the cusp dimension.
    /// For a zero-dimensional space the empty product is one.
    pub fn cusp_euler_factor(&self, p: usize) -> Result<EulerFactor> {
        index(p)?;
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let d = self.cusp_dimension();
        if d == 0 {
            return EulerFactor::new(vec![Int::ONE]);
        }
        let chi = self.cusp_hecke_polynomial(p)?;
        let q = Int::from(p).pow(u64::from(self.weight() - 1));
        // Horner evaluation of X^d χ(X^(-1) + qX) through degree d.
        // Higher terms follow by reciprocity P_{d+j} = q^j P_{d-j}.
        let mut out = vec![Int::ZERO; 2 * d + 1];
        out[0] = Int::ONE;
        for i in 1..=d {
            for j in (2..=d.min(2 * i)).rev() {
                let (left, right) = out.split_at_mut(j);
                right[0].addmul(&q, &left[j - 2]);
            }
            out[i] += &chi.coeffs()[d - i];
        }
        let mut power = Int::ONE;
        for j in 1..=d {
            power = power.mul(&q);
            out[d + j] = out[d - j].mul(&power);
        }
        EulerFactor::new(out)
    }
}

// The division-free ring method suffices for small spaces. At high
// weights, multiplying growing integer minors dominates its cost.
fn characteristic(matrix: &Matrix<Int>, weight: u32, m: usize) -> Vec<Int> {
    let d = matrix.rows();
    if d == 0 {
        return vec![Int::ONE];
    }
    if d < 20 {
        return matrix.charpoly();
    }

    // In the norm sup y^(k/2)|f(z)|, each summand of T_m has norm
    // at most m^(k/2−1). There are σ₁(m) ≤ m² summands. Thus the jth
    // elementary symmetric function is bounded by 2^d m^((k/2+1)j).
    let height = Int::from(m).pow(u64::from(weight / 2 + 1)).bit_len();
    let mut modulus = Int::ONE;
    let mut out = vec![Int::ZERO; d + 1];
    out[d] = Int::ONE;
    let mut active = d;
    for p in primes() {
        let residues = hessenberg(matrix, p);
        let inverse = power(residue(&modulus, p), p - 2, p);
        for (x, &y) in out[..active].iter_mut().zip(&residues) {
            // x + M t ≡ y (mod p), preserving 0 ≤ x < Mp.
            let t = mul(y + p - residue(x, p), inverse, p);
            x.addmul(&modulus, &Int::from(t));
        }
        modulus.mul_assign_u64(p);
        // Recover each signed coefficient once the modulus exceeds
        // twice its bound, starting with the one below the leading term.
        while modulus.bit_len() > 1 + d as u32 + height * (d + 1 - active) as u32 {
            active -= 1;
            if out[active].mul_u64(2) > modulus {
                out[active] -= &modulus;
            }
            if active == 0 {
                return out;
            }
        }
    }
    matrix.charpoly()
}

// Use distinct primes p = c·2³² + 1 < 2⁶¹. A witness with
// a^((p−1)/2) = −1 proves primality, since the order of a modulo
// every prime divisor is divisible by 2³², larger than √p.
fn primes() -> impl Iterator<Item = u64> {
    (1..1u32 << 29).step_by(3).rev().filter_map(|c| {
        let p = (u64::from(c) << 32) + 1;
        (power(3, (p - 1) / 2, p) == p - 1).then_some(p)
    })
}

fn residue(x: &Int, p: u64) -> u64 {
    let r = match x.limbs() {
        [] => return 0,
        [a] => a % p,
        _ => x.magnitude_in(&mut Nat::zero()).rem_small(p),
    };
    if x.is_negative() && r != 0 { p - r } else { r }
}

#[inline]
fn mul(x: u64, y: u64, p: u64) -> u64 {
    ((u128::from(x) * u128::from(y)) % u128::from(p)) as u64
}

fn power(mut x: u64, mut n: u64, p: u64) -> u64 {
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

// Similarity transformations reduce to upper Hessenberg form in O(d³).
// Row operations on the left are paired with inverse column operations.
fn hessenberg(matrix: &Matrix<Int>, p: u64) -> Vec<u64> {
    let d = matrix.rows();
    let mut h: Vec<_> = matrix.as_slice().iter().map(|x| residue(x, p)).collect();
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
    polys.pop().unwrap()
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
        let c = a.charpoly();
        for p in [2, 3, 5, 7, 11, primes().next().unwrap()] {
            let expected: Vec<_> = c.iter().map(|x| residue(x, p)).collect();
            assert_eq!(hessenberg(&a, p), expected);
        }
    }
}
