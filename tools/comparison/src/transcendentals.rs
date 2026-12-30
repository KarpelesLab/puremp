//! Replayable MPFR comparisons at mixed input and output precisions.

use super::{Float, Int, Nearest, RFloat, Sign, operand};
use puremp::RoundingMode::*;
use rug::{float::Round, integer::Order};

fn check(case: u64, bits: u32, input: u32, scale: i32) -> usize {
    let (n, z, _) = operand(input, case);
    let shift = scale + 1 - input as i32;
    let a = Float::from_int_exp(&n, i64::from(shift), input.into(), Nearest);
    let x = RFloat::with_val(input, z) << shift;
    let (a, x) = if case & 1 == 0 { (a, x) } else { (a.neg(), -x) };
    let (mode, round) = [
        (Nearest, Round::Nearest),
        (TowardNegative, Round::Down),
        (TowardPositive, Round::Up),
        (TowardZero, Round::Zero),
        (AwayFromZero, Round::AwayZero),
    ][(case % 5) as usize];

    let verify = |name: &str, got: puremp::Result<Float>, expected: RFloat| {
        let (sig, exponent) = expected.to_integer_exp().unwrap();
        let sign = if sig < 0 {
            Sign::Negative
        } else {
            Sign::Positive
        };
        let sig = Int::from_limb_vec(sign, sig.to_digits::<u64>(Order::Lsf));
        let target = Float::from_int_exp(&sig, exponent.into(), bits.into(), Nearest);
        assert!(
            got.as_ref()
                .is_ok_and(|v| v.precision() == u64::from(bits) && v == &target),
            "{name}, case={case}, bits={bits}, input={input}, scale={scale}, mode={mode:?}, error={:?}",
            got.err()
        );
    };
    let mut count = 0;
    macro_rules! compare {
        ($method:ident, $reference:ident) => {{
            let expected = RFloat::with_val_round(bits, x.$reference(), round).0;
            verify(stringify!($method), a.$method(bits.into(), mode), expected);
            count += 1;
        }};
    }
    compare!(checked_exp, exp_ref);
    if case & 1 == 0 {
        compare!(checked_ln, ln_ref);
    }
    compare!(checked_atan, atan_ref);
    // Vary the quadrant independently from the rounding mode. A
    // comparable magnitude exercises the rotation even for tiny x.
    let (b, y) = super::dyadic(bits, case.wrapping_add(1));
    let offset = scale + (case / 4 % 3) as i32 - 1;
    let (b, y) = (b.checked_ldexp(i64::from(offset)).unwrap(), y << offset);
    let (b, y) = if case & 2 == 0 { (b, y) } else { (b.neg(), -y) };
    verify(
        "atan2",
        a.checked_atan2(&b, bits.into(), mode),
        RFloat::with_val_round(bits, x.atan2_ref(&y), round).0,
    );
    count += 1;
    compare!(checked_asinh, asinh_ref);
    if scale < 0 {
        compare!(checked_asin, asin_ref);
        compare!(checked_acos, acos_ref);
        compare!(checked_atanh, atanh_ref);
    }
    compare!(checked_sin, sin_ref);
    compare!(checked_cos, cos_ref);
    compare!(checked_tan, tan_ref);
    compare!(checked_sinpi, sin_pi_ref);
    compare!(checked_cospi, cos_pi_ref);
    compare!(checked_sinh, sinh_ref);
    compare!(checked_cosh, cosh_ref);
    compare!(checked_tanh, tanh_ref);
    let pair = a.checked_sin_cos(bits.into(), mode);
    verify(
        "sin_cos.0",
        pair.clone().map(|v| v.0),
        RFloat::with_val_round(bits, x.sin_ref(), round).0,
    );
    verify(
        "sin_cos.1",
        pair.map(|v| v.1),
        RFloat::with_val_round(bits, x.cos_ref(), round).0,
    );
    count + 2
}

#[test]
fn series_transitions() {
    for (i, bits) in [93, 127, 193, 987, 1024, 1110, 1120, 1152, 2049, 4097]
        .into_iter()
        .enumerate()
    {
        for k in 0..5 {
            check(
                (i * 5 + k) as u64,
                bits,
                [53, bits, bits + 61, 129, 521][k],
                [-1, -3, -38, 0, 4][k],
            );
        }
    }
}

// Derive all parameters solely from the case number. Shards can run
// concurrently, and a single case can be replayed without a warm-up.
fn parameters(case: u64) -> (u32, u32, i32) {
    let mut x = case.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as u32
    };
    let center = [
        64, 96, 126, 192, 256, 512, 768, 1024, 1152, 1536, 2048, 4096, 8192, 16384, 32768, 65536,
        131072,
    ][next() as usize % 17];
    let bits = if next().is_multiple_of(2) {
        center - next() % 52
    } else {
        center / 2 + next() % (center / 2 + 1)
    };
    let input = [53, bits, bits + 17, 127, 255, 64 + next() % bits][next() as usize % 6];
    let scale =
        [-1, -2, -3, -31, -33, -97, 0, 1, 7, -((next() % 512) as i32)][next() as usize % 10];
    (bits, input, scale)
}

#[test]
#[ignore = "long MPFR differential run, see docs/comparison.md"]
fn stress() {
    let variable =
        |name, default| std::env::var(name).map_or(default, |v| v.parse::<u64>().unwrap());
    let start = variable("PUREMP_START", 0);
    let cases = variable("PUREMP_CASES", 1000);
    let mut comparisons = 0;
    for i in 0..cases {
        let case = start.checked_add(i).unwrap();
        let (p, input, scale) = parameters(case);
        comparisons += check(case, p, input, scale);
        if (i + 1) % 100 == 0 || i + 1 == cases {
            eprintln!("through case {case}, {comparisons} comparisons");
        }
    }
}
