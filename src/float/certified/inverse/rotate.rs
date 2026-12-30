//! Reduce a real arctangent by a short sum of dyadic arctangents.

use super::{
    Function, Int, Nat,
    angles::{ANGLES, BITS},
    odd_sum,
};

// Small integer shifts choose a few rotations (2^k ± i) at each
// scale. These hints have no bearing on the final error bound.
// Starting from |x|+|y| ≤ 2^59, they increase the 1-norm by a factor
// at most (5/4)^4 · exp(9/60) < 3, plus < 2 units per shifted pair
// before amplification. All intermediate values fit in i64.
fn steps(x: &mut i64, y: &mut i64, k: u32) -> i64 {
    let sign = y.signum();
    let mut n = 0;
    let limit = if k == 2 { 4 } else { 9 };
    while n < limit && *y * sign > (*x >> (k + 1)) {
        (*x, *y) = (*x + sign * (*y >> k), *y - sign * (*x >> k));
        n += 1;
    }
    n * sign
}

pub(super) fn atan(t: &Nat, w: u64) -> Option<(Int, u64)> {
    if !(384..=BITS).contains(&w) || t.bit_len() + 25 < w {
        return None;
    }
    let mut x = 1i64 << 58;
    let mut y = crate::binary::shifted_word(t.as_limbs(), w - 58) as i64;
    // The product has less than 1200 bits even at the digit limits.
    let mut p = Nat::from_limbs_with_capacity(&[1], 19);
    let mut q = Nat::from_limbs_with_capacity(&[], 19);
    let mut previous = Nat::from_limbs_with_capacity(&[], 19);
    let mut mid = Int::ZERO;
    let mut error = 0;
    let mut words = alloc::vec::Vec::with_capacity((w / 64) as usize + 2);
    let drop = BITS - w;
    for (k, sig) in &ANGLES {
        let n = steps(&mut x, &mut y, *k);
        if n == 0 {
            continue;
        }
        let count = n.unsigned_abs();
        error += count;
        words.clear();
        words.extend_from_slice(&sig[(drop / 64) as usize..]);
        let mut a = Nat::from_limb_vec(words);
        a.shr_assign_bits(drop % 64);
        a.mul_assign_u64(count);
        let theta = Int::from(a);
        if n > 0 {
            mid += &theta;
        } else {
            mid -= &theta;
        }
        words = theta.into_magnitude().into_limbs();
        // The first nonzero rotation is positive. All smaller scales
        // combined contribute at most (9/15)·2^(-k), less than
        // atan(2^(-k)). Thus both coordinates remain nonnegative.
        for _ in 0..count {
            previous.assign_div_word(&p, 1);
            p.mul_assign_u64(1 << k);
            if n > 0 {
                p.sub_assign_limbs(q.as_limbs());
                q.mul_assign_u64(1 << k);
                q.add_assign_limbs(previous.as_limbs());
            } else {
                p.add_assign_limbs(q.as_limbs());
                q.mul_assign_u64(1 << k);
                q.sub_assign_limbs(previous.as_limbs());
            }
        }
    }
    // The exact accumulated angle A satisfies |A| ≤ 4/4 +
    // 9 Σ_{j≥1} 2^(-2-4j) = 1.15 < π/2. The integer p+iq is a
    // positive multiple of exp(iA). A positive denominator means
    // atan(t/S)−A lies in (−π/2,π/2), so no branch correction is
    // needed. Each tabulated angle contributes <1 unit per copy.
    let a = t.mul(&p);
    let b = q.shl(w);
    let negative = a < b;
    let numerator = if negative {
        b.checked_sub(&a)?
    } else {
        a.checked_sub(&b)?
    };
    let mut denominator = p.shl(w);
    denominator.add_assign_limbs(t.mul(&q).as_limbs());
    if numerator.bit_len() + 8 >= denominator.bit_len() {
        return None;
    }
    let z = numerator.shl(w).quotient_large(&denominator);
    // atan has derivative ≤1. Charge one unit each for the
    // truncated quotient and final multiplication.
    let (ratio, tail) = odd_sum(&z, w, Function::Atan);
    let correction = Int::from(z.mul(&ratio).shr(w));
    Some((
        if negative {
            mid.sub(&correction)
        } else {
            mid.add(&correction)
        },
        error + tail + 2,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::atan_recip_scaled;

    #[test]
    fn exact_table_floors() {
        // Independent binary splitting, with one unit for truncation
        // and one for the tail. The full interval must fit the bin.
        for (index, (k, sig)) in ANGLES.iter().enumerate() {
            assert_eq!(*k, 2 + 4 * index as u32);
            let reference = atan_recip_scaled::<false>(1 << k, BITS + 32);
            let lower = Nat::from_limbs(sig).shl(32);
            assert!(reference >= lower.add_u64(2));
            assert!(reference.add_u64(2) < lower.add_u64(1 << 32));
        }
    }

    #[test]
    fn enclosures_at_rotation_boundaries() {
        use crate::float::certified::constant;
        for w in [384, 447, 512, 1025, 4096] {
            let unit = Nat::one().shl(w);
            // On [0,1/2] the direct series converges rapidly enough
            // for comparison. On (1/2,1] subtract from π/4 first.
            for j in [1, 2, 3, 5, 6, 7, 8, 9, 12, 15, 16, 23, 24, 31, 32] {
                let t0 = unit.mul_u64(j).shr(5);
                for t in [
                    t0.checked_sub_u64(1).unwrap(),
                    t0.clone(),
                    t0.add_u64(1).min(unit.clone()),
                ] {
                    let (mid, err) = atan(&t, w).unwrap();
                    let complement = t > unit.shr(1);
                    let z = if complement {
                        unit.checked_sub(&t)
                            .unwrap()
                            .shl(w + 64)
                            .div_rem(&unit.add(&t))
                            .unwrap()
                            .0
                    } else {
                        t.shl(64)
                    };
                    let (ratio, bound) = odd_sum(&z, w + 64, Function::Atan);
                    let mut reference = Int::from(ratio.mul(&z).shr(w + 64));
                    if complement {
                        reference = constant(true, w + 64).div_2k_trunc(1).sub(&reference);
                    }
                    let diff = mid.mul_2k(64).sub(&reference).abs();
                    assert!(
                        diff.add_u64(bound + 5) <= Int::from_u64(err).mul_2k(64),
                        "w={w}, j={j}"
                    );
                }
            }
        }
    }
}
