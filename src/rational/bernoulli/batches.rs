//! Four derivatives per row for the largest tangent tables.

use super::{Nat, Vec};

// On the odd powers of t=tan(x), two differentiations send the
// coefficients at t^(x−1), t^(x+1), t^(x+3) to a·left + b·mid + c·right
// at t^(x+1), x=2j. Applying the same rule once more gives five
// weights for the fourth derivative. Negative indices have weight 0.
fn weights(j: usize) -> [u64; 5] {
    let x = 2 * j as u64;
    let a = x * x.saturating_sub(1);
    let b = 2 * (x + 1).pow(2);
    let c = (x + 2) * (x + 3);
    [
        a * x.saturating_sub(2) * x.saturating_sub(3),
        a * (b + 2 * x.saturating_sub(1).pow(2)),
        a * x * (x + 1) + b * b + c * (x + 2) * (x + 1),
        c * (b + 2 * (x + 3).pow(2)),
        c * (x + 4) * (x + 5),
    ]
}

pub(super) fn tangent_numbers(n: usize) -> Vec<Nat> {
    debug_assert!(n <= 1024);
    // Row r holds the coefficients at t^(2j+1) after 2r derivatives.
    // Each coefficient occupies width limbs. Two zero columns on the
    // left and four on the right also cover growth by two columns.
    let mut row = alloc::vec![0, 0, 1, 0, 0, 0, 0];
    let mut next = Vec::new();
    let mut out = Vec::with_capacity(n);
    let mut width = 1;
    for r in (0..n).step_by(2) {
        // The linear coefficient gives T_{r+1}. The next two
        // derivatives give T_{r+2} = 2 [t] + 6 [t³] in this same row.
        let x = Nat::from_limbs(&row[2 * width..3 * width]);
        if r + 1 == n {
            out.push(x);
            break;
        }
        let y = Nat::from_limbs(&row[3 * width..4 * width]);
        let second = x.mul_u64(2).add(&y.mul_u64(6));
        out.push(x);
        out.push(second);
        if r + 2 == n {
            break;
        }
        // A column j requires j ≤ r in its own row, and at least
        // 2j remaining derivatives to affect a linear coefficient.
        let cols = (r + 2).min(n - r - 3) + 1;
        // Since x=2j ≤ 1024, the sum of the five weights is bounded
        // by (2·(1024+5))^4 < 2^45. With 45 high zeros we can reuse
        // the width, otherwise one extra limb absorbs the carry.
        let grow = row[width - 1..]
            .iter()
            .step_by(width)
            .any(|&x| x >> 19 != 0);
        let w = width + usize::from(grow);
        next.resize((cols + 6) * w, 0);
        next[..2 * w].fill(0);
        next[(cols + 2) * w..].fill(0);
        for (j, dest) in next[2 * w..(cols + 2) * w].chunks_exact_mut(w).enumerate() {
            let [a, b, c, d, e] =
                core::array::from_fn(|k| &row[(j + k) * width..(j + k + 1) * width]);
            let [u, v, x, y, z] = weights(j);
            let mut carry = 0u128;
            for i in 0..width {
                let t = carry
                    + a[i] as u128 * u as u128
                    + b[i] as u128 * v as u128
                    + c[i] as u128 * x as u128
                    + d[i] as u128 * y as u128
                    + e[i] as u128 * z as u128;
                dest[i] = t as u64;
                carry = t >> 64;
            }
            if grow {
                dest[width] = carry as u64;
            } else {
                debug_assert_eq!(carry, 0);
            }
        }
        core::mem::swap(&mut row, &mut next);
        width = w;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::derivative_row;
    use super::tangent_numbers;

    #[test]
    fn batched_rows_match_single_derivatives() {
        for n in [1, 2, 3, 4, 63, 64, 65, 66, 127, 128] {
            assert_eq!(tangent_numbers(n), derivative_row::<2>(n as u64));
        }
    }

    #[test]
    #[ignore = "large tangent rows, run in release mode"]
    fn largest_batched_rows() {
        let reference = derivative_row::<2>(1024);
        for n in 1021..=1024 {
            assert_eq!(tangent_numbers(n), reference[..n]);
        }
    }
}
