//! Certified fixed-point logarithms for short and medium precisions.
//! All errors below count units of 2^-w. The caller still rounds both
//! endpoints and retries at higher precision if they disagree.

use super::constant;
use crate::float_mp::{PRIMES, SIGS};
use crate::float_mp_consts::PLOG_BITS;
use crate::performance::ArithmeticScratch;
use crate::{Int, Nat};
use alloc::vec::Vec;

/// Same recurrence and proof as the direct atanh loop in `logarithm`.
/// Here m = a / unit is exact. Split the initial division at 63 bits,
/// so even a 65-bit denominator times the remaining shift fits in u128.
pub(super) fn word(a: u64, e: i128, w: u64) -> (Int, Int) {
    let unit = 1u64 << (63 - a.leading_zeros());
    let n = u128::from(a - unit) << 63;
    let d = u128::from(a) + u128::from(unit);
    let power = ((n / d) << (w - 63)) + (((n % d) << (w - 63)) / d);

    let (sum, k) = word_atanh(power, w);
    let mut mid = Int::from_u128(2 * sum);
    let e = Int::from_i128(e);
    if !e.is_zero() {
        mid.addmul(&e, &constant(false, w));
    }
    (mid, e.abs().mul_u64(2).add_u64(6 * k + 10))
}

// Fixed-point odd powers at scale S=2^w. With y ≤ 1/3, the sum
// is at most (1/3)/(1−1/9) < 1 and thus fits in w bits.
fn word_atanh(mut power: u128, w: u64) -> (u128, u64) {
    let z = super::product_shift(power, power, w);
    let mut sum = power;
    let mut k = 1;
    loop {
        power = super::product_shift(power, z, w);
        if power == 0 {
            break;
        }
        sum += power / u128::from(2 * k + 1);
        k += 1;
    }
    (sum, k)
}

// For each leading byte find the greatest j ≤ 256 + byte whose prime
// factors have certified logarithms. Every bin has a fallback at 256.
const ANCHORS: [u16; 256] = {
    let mut table = [0; 256];
    let mut anchor = 256;
    let mut i = 0;
    while i < table.len() {
        let mut j = 256 + i as u64;
        let mut p = 0;
        while p < PRIMES.len() {
            while j.is_multiple_of(PRIMES[p]) {
                j /= PRIMES[p];
            }
            p += 1;
        }
        if j == 1 {
            anchor = 256 + i as u16;
        }
        table[i] = anchor;
        i += 1;
    }
    table
};

/// For longer inputs choose A = 2^k N/D close to m. The short logarithm
/// only suggests prime exponents. Reconstruct ln(A) from certified tables
/// and the atanh argument from the full input, independently of the hint.
fn prime_reduced(m: &Nat, e: i128, w: u64) -> Option<(Int, Int)> {
    let lead = m.shr(w - 63).to_u64()?;
    // Use the smallest fixed-point scale accepted by the reducer.
    let hint = word(lead, 0, 80).0.mul_2k(384 - 80);
    let powers = crate::float_mp::exponents(&hint, 384)?;
    let weight: u64 = powers[1..].iter().map(|v| v.unsigned_abs()).sum();
    if weight > 512 {
        return None;
    }
    let mut numerator = Nat::one();
    let mut denominator = Nat::one();
    let mut mid = Int::ZERO;
    let shift = PLOG_BITS - w;
    for ((&power, &prime), sig) in powers[1..].iter().zip(&PRIMES[1..]).zip(SIGS) {
        if power == 0 {
            continue;
        }
        let factor = if power < 0 {
            &mut denominator
        } else {
            &mut numerator
        };
        for _ in 0..power.unsigned_abs() {
            factor.mul_assign_u64(prime);
        }
        let digits = &sig[(shift / 64) as usize..];
        let mut log = Nat::from_limbs_with_capacity(digits, digits.len() + 1);
        log.shr_assign_bits(shift % 64);
        log.mul_assign_u64(power.unsigned_abs());
        if power < 0 {
            mid -= Int::from(log);
        } else {
            mid += Int::from(log);
        }
    }
    let x = m.mul(&denominator);
    let a = numerator.shl(w.checked_add_signed(powers[0])?);
    let (negative, difference) = if x >= a {
        (false, x.checked_sub(&a)?)
    } else {
        (true, a.checked_sub(&x)?)
    };
    let d = x.add(&a);
    // Demand |(m−A)/(m+A)| < 1/4, independently of the search hint.
    // A failed reduction leaves the simpler anchor table available.
    if difference.bit_len() + 2 >= d.bit_len() {
        return None;
    }
    let y = difference.shl(w).quotient_large(&d);
    let (sum, err) = atanh(&y, w);
    let delta = Int::from(sum.shl(1));
    mid = if negative {
        mid.sub(&delta)
    } else {
        mid.add(&delta)
    };
    let e = Int::from_i128(e + i128::from(powers[0]));
    if !e.is_zero() {
        mid.addmul(&e, &constant(false, w));
    }
    // The input truncation costs <1 unit and flooring the ratio <3
    // units after applying 2 atanh. Each prime log costs at most two units.
    Some((mid, e.abs().mul_u64(2).add_u64(2 * (err + weight) + 4)))
}

/// Compute ln(m·2^e) with m in [1,2), supplied as floor(m·2^w).
/// Choose a = j/256 ≤ m. Then ln(m) = ln(a) + 2 atanh((m−a)/(m+a)).
/// The table is only an accelerator: 1 ≤ a ≤ m guarantees y ≤ 1/3.
/// The truncated input costs < 1 unit and flooring y costs < 3 units.
pub(super) fn reduced(m: &Nat, e: i128, w: u64) -> (Int, Int) {
    if w >= 2048
        && let Some(value) = prime_reduced(m, e, w)
    {
        return value;
    }
    let index = crate::binary::shifted_word(m.as_limbs(), w - 8) as u8;
    let j = u64::from(ANCHORS[usize::from(index)]);
    let a = Nat::from_u64(j).shl(w - 8);
    let y = m.checked_sub(&a).unwrap().shl(w).quotient_large(&m.add(&a));
    let (sum, series_error) = atanh(&y, w);
    let mut mid = Int::from(sum.shl(1));
    let mut error = 2 * series_error + 4;

    // Reconstruct ln(j/256) from the existing prime tables. Their full
    // precision error and truncation cost at most two units per copy.
    let twos = j.trailing_zeros();
    let factor = Int::from_i128(e + i128::from(twos) - 8);
    if !factor.is_zero() {
        mid.addmul(&factor, &constant(false, w));
    }
    let mut odd = j >> twos;
    let shift = PLOG_BITS - w;
    for (prime, sig) in PRIMES[1..].iter().zip(SIGS) {
        if odd == 1 {
            break;
        }
        if odd.is_multiple_of(*prime) {
            let mut log = Nat::from_limbs(&sig[(shift / 64) as usize..]);
            log.shr_assign_bits(shift % 64);
            let log = Int::from(log);
            while odd.is_multiple_of(*prime) {
                mid = mid.add(&log);
                error += 2;
                odd /= prime;
            }
        }
    }
    debug_assert_eq!(odd, 1);
    (mid, factor.abs().mul_u64(2).add_u64(error))
}

/// Rectangular splitting of y·Σ z^k/(2k+1) with z = floor(y²·2^w)/2^w.
/// All products round down. The derivative of the series in z is at
/// most 1/(1-z)² ≤ 4. The tail after t terms where z^t < 2^-w costs
/// < 2 units. Each saved power has error < 2 units by geometric summation.
/// Thus a c-term block costs ≤ 3c units including coefficient divisions.
/// In the outer Horner recurrence, each previous error is attenuated by
/// z^c ≤ 1/2, and each product adds ≤ 5 units (power error times a sum ≤ 2,
/// plus truncation). Finally multiply by y with one more truncation.
fn atanh(y: &Nat, w: u64) -> (Nat, u64) {
    if y.is_zero() {
        return (Nat::zero(), 0);
    }
    // For short series the direct recurrence avoids building the
    // power table. With y ≤ 1/3 the direct logarithm error analysis
    // in the parent module gives <3 units per term plus the tail.
    if w <= 126 {
        let (sum, k) = word_atanh(y.to_u128().unwrap(), w);
        return (Nat::from_u128(sum), 3 * k + 3);
    }
    let mut z = y.square();
    z.shr_assign_bits(w);
    if w <= 192 {
        let mut scratch = ArithmeticScratch::new();
        let mut sum = y.clone();
        let mut power = y.clone();
        let mut next = Nat::zero();
        let mut term = Nat::zero();
        let mut k = 1;
        loop {
            scratch.mul_shr_into(&mut next, &power, &z, w);
            if next.is_zero() {
                break;
            }
            term.assign_div_word(&next, 2 * k + 1);
            sum.add_assign_limbs(term.as_limbs());
            core::mem::swap(&mut next, &mut power);
            k += 1;
        }
        return (sum, 3 * k + 3);
    }
    let terms = w / (w - z.bit_len()) + 1;
    let c = terms.isqrt() as usize;
    let mut scratch = ArithmeticScratch::new();
    let mut powers = Vec::with_capacity(c + 1);
    powers.push(Nat::one().shl(w));
    powers.push(z);
    for i in 2..=c {
        // Balanced products allow squaring every other step. Both inputs
        // are ≤ 1/9, so two errors below 2 units cost ≤ 4/9 before flooring.
        let mut power = Nat::zero();
        scratch.mul_shr_into(&mut power, &powers[i / 2], &powers[i.div_ceil(2)], w);
        powers.push(power);
    }
    let mut acc = Nat::zero();
    let mut next = Nat::zero();
    let mut term = Nat::zero();
    for block in (0..(terms as usize).div_ceil(c)).rev() {
        if !acc.is_zero() {
            scratch.mul_shr_into(&mut next, &acc, &powers[c], w);
            core::mem::swap(&mut acc, &mut next);
        }
        for (r, power) in powers[..c].iter().enumerate() {
            let k = (block * c + r) as u64;
            term.assign_div_word(power, 2 * k + 1);
            acc.add_assign_limbs(term.as_limbs());
        }
    }
    scratch.mul_shr_into(&mut next, &acc, y, w);
    (next, 2 * (3 * c as u64 + 5) + 7)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_enclosures_contain_independent_agm() {
        // Probe every reduction bin close to the next anchor. The AGM
        // reference has its own rigorous radius and no prime table.
        for i in 256..512u64 {
            let m = Nat::from_u64((i << 55) | ((1 << 55) - 1));
            let e = i128::from(i % 13) - 6;
            let (exact, error) = super::super::log_agm(m.shl(256 - 63), e, 256).unwrap();
            for w in [64, 77, 96, 97, 126, 127, 159, 192, 193] {
                let (mid, radius) = if w <= 96 {
                    word(m.to_u64().unwrap(), e, w)
                } else {
                    reduced(&m.shl(w - 63), e, w)
                };
                let deviation = exact.sub(&mid.mul_2k(256 - w)).abs().add(&error);
                assert!(deviation <= radius.mul_2k(256 - w), "bin={i}, w={w}");
            }
        }
    }

    #[test]
    fn prime_reduction_encloses_agm_at_large_precision() {
        let mut count = 0;
        for (i, w) in [2048, 2079, 4096, 4117, 8192].into_iter().enumerate() {
            for high in [1 << 63, (1 << 63) + 1, 0xc03f_471e_95ba_aaaa, u64::MAX] {
                let m = Nat::from_u64(high).shl(w - 63).add_u64(19);
                let e = i as i128 - 2;
                if let Some((mid, radius)) = prime_reduced(&m, e, w) {
                    let (exact, error) = super::super::log_agm(m.shl(64), e, w + 64).unwrap();
                    assert!(exact.sub(&mid.mul_2k(64)).abs().add(&error) <= radius.mul_2k(64));
                    count += 1;
                }
            }
        }
        assert!(count >= 10);
    }

    #[test]
    fn shifted_product_reuses_work_across_size_changes() {
        let mut scratch = ArithmeticScratch::new();
        let mut out = Nat::zero();
        for size in [69, 13, 4096, 0, 133, 17] {
            let a = Nat::from_u64(19).shl(size).add(&Nat::from_u64(3));
            let b = a.add(&Nat::from_u64(91));
            for drop in [0, 1, 63, 64, 65, size, 2 * size, u64::MAX] {
                scratch.mul_shr_into(&mut out, &a, &b, drop);
                assert_eq!(out, a.mul(&b).shr(drop));
            }
        }
    }
}
