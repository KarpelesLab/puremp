#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, Rational, RoundingMode::*};

fuzz_target!(|bytes: &[u8]| {
    let &[case, bits, value, n, ref extra @ ..] = bytes else {
        return;
    };
    let p = u64::from(bits % 80) + 1;
    let m = [
        Nearest,
        TowardPositive,
        TowardNegative,
        TowardZero,
        AwayFromZero,
    ][usize::from(case % 5)];
    let f = |v: i64, e| Float::from_int_exp(&Int::from(v), e, 16, Nearest);
    if case & 8 == 0 {
        // Pfaff's identity at x=1-2^k. Both arguments and the exact
        // scale 2^(-k/2) are dyadic, so scaling commutes with rounding.
        let k = 2 + 2 * i64::from(n % 3);
        let x = f(1 - (1 << k), 0);
        let y = f((1 << k) - 1, -k);
        let a = f(1, -1);
        let b = f(i64::from(value % 11) + 1, -3);
        let c = f(3, -1);
        let lhs = x.checked_hypergeometric_2f1(&a, &b, &c, p, m).unwrap();
        let rhs = y
            .checked_hypergeometric_2f1(&a, &(&c - &b), &c, p, m)
            .unwrap();
        assert_eq!(lhs, rhs.ldexp(-k / 2));
    } else {
        // A terminating 3F2. Compare the exact Horner implementation
        // with a forward recurrence for terms in the rational field.
        let degree = i64::from(n % 12);
        let x = f(i64::from(value as i8), -3);
        let param = |i: usize| i64::from(extra.get(i).copied().unwrap_or(0) % 24) + 1;
        let [a, b, c, d] = [param(0), param(1), param(2), param(3)];
        let actual = x
            .checked_hypergeometric_pfq(
                &[f(-degree, 0), f(a, 0), f(b, 0)],
                &[f(c, 0), f(d, 0)],
                p,
                m,
            )
            .unwrap();
        let x = x.to_rational().unwrap();
        let (mut sum, mut term) = (Rational::ONE, Rational::ONE);
        for j in 0..degree {
            let num = (j - degree) * (j + a) * (j + b);
            let den = (j + 1) * (j + c) * (j + d);
            term = term
                .mul(&x)
                .mul(&Rational::new(Int::from(num), Int::from(den)));
            sum = sum.add(&term);
        }
        assert_eq!(actual, Float::from_rational(&sum, p, m));
    }
});
