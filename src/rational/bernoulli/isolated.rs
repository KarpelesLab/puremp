//! Recover single large numbers from their known denominators and Euler
//! products. All operations use integers, including the final rounding.

use super::{Int, Nat, Rational};
use crate::{int_roots::primes_up_to, two_over_pi::RECIPROCAL};

pub(super) const CROSSOVER: u64 = 32;

pub(super) fn bernoulli(n: u64) -> Rational {
    // By von Staudt–Clausen this is the reduced denominator of B_n.
    let mut den = Int::ONE;
    for p in primes_up_to(n + 1) {
        if n.is_multiple_of(p - 1) {
            den.mul_assign_u64(p);
        }
    }
    // |B_n| D = 2 n! D (2/π)^n ζ(n) / 2^(2n).
    let a = Int::factorial(n).mul(&den).mul_2k(1);
    let v = recover(a, 2 * n, n);
    let num = if n % 4 == 2 { v } else { -v };
    Rational { num, den }
}

pub(super) fn euler(n: u64) -> Int {
    // |E_n| = 2 n! (2/π)^(n+1) β(n+1).
    let v = recover(Int::factorial(n).mul_2k(1), 0, n + 1);
    if n % 4 == 0 { v } else { -v }
}

// The stored 2/π differs by less than two units (see certify_reciprocal).
// Taking w whole bits costs less than one more unit. Since all factors
// are in [0,1], the errors of two inputs add on multiplication. Including
// truncation, the total error is below (4s−1) units for the s-th power.
fn power(s: u64, w: u64) -> Nat {
    let base = Nat::from_limbs(&RECIPROCAL[RECIPROCAL.len() - (w / 64) as usize..]);
    let mut y = base.clone();
    for i in (0..s.ilog2()).rev() {
        y = y.square().shr(w);
        if s & (1 << i) != 0 {
            y = y.mul(&base).shr(w);
        }
    }
    y
}

fn recover(a: Int, shift: u64, s: u64) -> Int {
    const EXTRA: u64 = 24;
    // Scale the leading term by 2^EXTRA. The error before shifting
    // down is <4s / 2^16, so truncation leaves <2 units of error.
    let bits = u64::from(a.bit_len()).saturating_sub(shift) + EXTRA + 16;
    let w = bits.next_multiple_of(64);
    let mut y = a
        .mul(&Int::from(power(s, w)))
        .div_2k_trunc(w + shift - EXTRA);

    // q^s > y. The absolute tail from integers >=q is at most
    // (y+2) q^(-s) (1+q/(s−1)), including all omitted prime factors.
    let q = 1 << u64::from(y.bit_len()).div_ceil(s);
    debug_assert!(q <= 1 << 17);
    for p in primes_up_to(q) {
        let negative = s % 2 == 1 && p % 4 == 3;
        if s % 2 == 1 && p == 2 {
            continue;
        }
        let z = Int::from(p).pow(s);
        // Once p^s exceeds the leading term by more than one,
        // every remaining quotient rounds down to zero.
        if z.bit_len() > y.bit_len() + 1 {
            break;
        }
        if negative {
            y -= &y.div_trunc(&z.add_u64(1));
        } else {
            y += &y.div_trunc(&z.sub_u64(1));
        }
    }
    // Each factor costs <1 unit. Any later subproduct is bounded by
    // ζ(s)<2, so the error including the tail is well below 2^(EXTRA−1).
    y.add_u64(1 << (EXTRA - 1)).div_2k_trunc(EXTRA)
}

#[cfg(test)]
mod tests {
    use super::super::{MAX_DEGREE, derivative_row};
    use super::*;

    fn compare_even_indices(limit: u64) {
        let b = Rational::bernoulli_numbers(limit).unwrap();
        let e = derivative_row::<1>(limit / 2);
        for n in (0..=limit).step_by(2) {
            let expected = &b[n as usize];
            assert_eq!(&Rational::bernoulli(n).unwrap(), expected, "B_{n}");
            if n > 0 {
                let z = Rational::riemann_zeta_at_nonpositive(n - 1).unwrap();
                assert_eq!(
                    &z.mul(&Rational::from(Int::from(n))).neg(),
                    expected,
                    "ζ(1−{n})"
                );
            }
            if n < limit {
                let v = Int::from(e[(n / 2) as usize].clone());
                assert_eq!(
                    Int::euler_number(n).unwrap(),
                    if n % 4 == 0 { v } else { -v },
                    "E_{n}"
                );
            }
        }
    }

    #[test]
    fn products_match_derivatives() {
        compare_even_indices(160);
    }

    #[test]
    #[ignore = "cross-check every supported index in release mode"]
    fn all_products_match_derivatives() {
        compare_even_indices(MAX_DEGREE);
    }
}
