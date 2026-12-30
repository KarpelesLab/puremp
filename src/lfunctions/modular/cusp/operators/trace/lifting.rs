//! Integral solutions of the cusp trace pairing by Dixon lifting.
use super::super::word::{mul, power, primes, residue};
use crate::Int;
use alloc::{vec, vec::Vec};

// Invert the d × d coefficient block of [G | b] by Gauss–Jordan
// elimination. The positive definite integer G may be singular mod p.
fn inverse(d: usize, data: &[Int], p: u64) -> Option<Vec<u64>> {
    let width = 2 * d;
    let mut rows = vec![0; d * width];
    for (i, row) in rows.chunks_exact_mut(width).enumerate() {
        for (x, a) in row.iter_mut().zip(&data[i * (d + 1)..]).take(d) {
            *x = residue(a, p);
        }
        row[d + i] = 1;
    }
    for i in 0..d {
        let j = (i..d).find(|&j| rows[j * width + i] != 0)?;
        let (top, bottom) = rows.split_at_mut(i * width);
        let (pivot, rest) = bottom.split_at_mut(width);
        if i != j {
            let row = &mut rest[(j - i - 1) * width..][..width];
            pivot.swap_with_slice(row);
        }
        let inv = power(pivot[i], p - 2, p);
        for x in &mut pivot[i..] {
            *x = mul(*x, inv, p);
        }
        for row in top
            .chunks_exact_mut(width)
            .chain(rest.chunks_exact_mut(width))
        {
            let factor = row[i];
            if factor != 0 {
                for (x, &y) in row[i..].iter_mut().zip(&pivot[i..]) {
                    let v = *x + p - mul(factor, y, p);
                    *x = if v >= p { v - p } else { v };
                }
            }
        }
    }
    Some(
        rows.chunks_exact(width)
            .flat_map(|r| &r[d..])
            .copied()
            .collect(),
    )
}

pub(super) fn solve(d: usize, data: &[Int]) -> Option<Vec<Int>> {
    let (p, inv) = primes()
        .take(4)
        .find_map(|p| inverse(d, data, p).map(|v| (p, v)))?;
    let divisor = Int::from(p);
    let mut scale = Int::ONE;
    let mut c = vec![Int::ZERO; d];
    let mut r: Vec<_> = data.chunks_exact(d + 1).map(|row| row[d].clone()).collect();
    let mut b = vec![0; d];
    let mut digit = vec![Int::ZERO; d];
    // At iteration i, b_original − Gc = p^i r. Solve Gt ≡ r (mod p).
    // Balanced digits make both positive and negative integer solutions
    // terminate. Limit the optimization to 256 digits before falling back.
    for _ in 0..256 {
        for (x, y) in b.iter_mut().zip(&r) {
            *x = residue(y, p);
        }
        for (row, t) in inv.chunks_exact(d).zip(&mut digit) {
            // d ≤ 42 and p < 2^61, so the full dot product fits in u128.
            let dot: u128 = row
                .iter()
                .zip(&b)
                .map(|(&x, &y)| u128::from(x) * u128::from(y))
                .sum();
            let x = (dot % u128::from(p)) as u64;
            *t = if x > p / 2 {
                -Int::from(p - x)
            } else {
                Int::from(x)
            };
        }
        for (x, t) in c.iter_mut().zip(&digit) {
            x.addmul(&scale, t);
        }
        for (row, y) in data.chunks_exact(d + 1).zip(&mut r) {
            for (a, t) in row.iter().zip(&digit) {
                y.submul(a, t);
            }
            *y = y.div_exact(&divisor);
        }
        if r.iter().all(Int::is_zero) {
            return Some(c);
        }
        scale.mul_assign_u64(p);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivoting_singular_prime_and_signed_lifts() {
        let p = Int::from(primes().next().unwrap());
        let x = -Int::from(17).pow(200);
        let y = Int::from(21).pow(100);
        // det G = −p. The first prime fails, the next requires a swap.
        let data = [Int::ZERO, p.clone(), &p * &y, Int::ONE, Int::ONE, &x + &y];
        assert_eq!(solve(2, &data), Some(vec![x, y]));
        let singular = vec![Int::ZERO; 6];
        assert_eq!(solve(2, &singular), None);
    }
}
