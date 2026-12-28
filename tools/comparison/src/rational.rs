//! Exact rational workloads with common and cross-cancelling factors.

use super::{Run, operand};
use num_bigint::{BigInt, Sign};
use num_integer::Integer as _;
use puremp::{Int, Rational, RationalScratch};
use std::hint::black_box;

fn integer(n: &BigInt) -> Int {
    Int::from_signed_bytes_le(&n.to_signed_bytes_le())
}

// Four pairwise coprime factors give x = AB/CD and y = -AC/BD.
// The denominators share D, products cancel B and C, quotients cancel A and D.
fn inputs(bits: u32) -> [BigInt; 4] {
    let mut used = BigInt::from(1);
    let [a, b, c, d] = [1, 2, 3, 4].map(|seed| {
        let mut f = operand(bits / 2, seed).2;
        // Two leading ones ensure products have the requested bit width.
        f.set_bit(u64::from(bits / 2 - 2), true);
        while f.gcd(&used) != BigInt::from(1) {
            f += 2;
        }
        used *= &f;
        f
    });
    let values = [&a * &b, &c * &d, -(&a * &c), &b * &d];
    assert!(values.iter().all(|v| v.bits() == u64::from(bits)));
    values
}

fn check(value: &Rational, num: BigInt, den: BigInt) {
    // Reduce the full products independently and compare both components.
    let gcd = num.gcd(&den);
    let factor = if den.sign() == Sign::Minus { -gcd } else { gcd };
    assert_eq!(value.numerator(), &integer(&(num / &factor)));
    assert_eq!(value.denominator(), &integer(&(den / factor)));
}

fn case(
    run: Run,
    bits: u32,
    name: &str,
    (num, den): (BigInt, BigInt),
    ordinary: impl Fn() -> Rational,
    reused: impl Fn(&mut RationalScratch, &mut Rational),
) {
    let expected = ordinary();
    check(&expected, num, den);
    let mut scratch = RationalScratch::new();
    let mut out = Rational::ZERO;
    for _ in 0..2 {
        reused(&mut scratch, &mut out);
        assert_eq!(out, expected);
    }
    run.measure(name, bits, "puremp", ordinary);
    run.measure(&format!("{name}_reused"), bits, "puremp", || {
        reused(&mut scratch, &mut out);
        black_box(&out);
    });
}

pub(super) fn compare(run: Run, bits: u32) {
    let [a, b, c, d] = inputs(bits);
    let x = Rational::new(integer(&a), integer(&b));
    let y = Rational::new(integer(&c), integer(&d));
    case(
        run,
        bits,
        "rational.add",
        (&a * &d + &c * &b, &b * &d),
        || black_box(&x).add(&y),
        |ws, out| ws.add_into(out, black_box(&x), &y),
    );
    case(
        run,
        bits,
        "rational.sub",
        (&a * &d - &c * &b, &b * &d),
        || black_box(&x).sub(&y),
        |ws, out| ws.sub_into(out, black_box(&x), &y),
    );
    case(
        run,
        bits,
        "rational.mul",
        (&a * &c, &b * &d),
        || black_box(&x).mul(&y),
        |ws, out| ws.mul_into(out, black_box(&x), &y),
    );
    case(
        run,
        bits,
        "rational.div",
        (&a * &d, &b * &c),
        || black_box(&x).div(&y),
        |ws, out| ws.div_into(out, black_box(&x), &y).unwrap(),
    );
    case(
        run,
        bits,
        "rational.square",
        (&a * &a, &b * &b),
        || black_box(&x).square(),
        |ws, out| ws.square_into(out, black_box(&x)),
    );

    // A pair of opposite updates keeps the accumulator fixed between samples.
    let mut acc = x.clone();
    let mut out = x.clone();
    let mut scratch = RationalScratch::new();
    // Let each rotated output, factor and product buffer see both widths.
    for _ in 0..8 {
        acc.addmul(&x, &y);
        scratch.addmul(&mut out, &x, &y);
        check(&acc, &a * &d + &a * &c, &b * &d);
        assert_eq!(out, acc);
        acc.submul(&x, &y);
        scratch.submul(&mut out, &x, &y);
        assert_eq!(acc, x);
        assert_eq!(out, acc);
    }
    run.measure("rational.addmul_submul", bits, "puremp", || {
        acc.addmul(black_box(&x), &y);
        black_box(&acc);
        acc.submul(black_box(&x), &y);
        black_box(&acc);
    });
    run.measure("rational.addmul_submul_reused", bits, "puremp", || {
        scratch.addmul(&mut out, black_box(&x), &y);
        black_box(&out);
        scratch.submul(&mut out, black_box(&x), &y);
        black_box(&out);
    });
}

#[test]
fn compare_cancellation_across_limb_boundaries() {
    for bits in [126, 128, 130, 254, 258, 510, 1026] {
        compare(Run { check_only: true }, bits);
    }
}
