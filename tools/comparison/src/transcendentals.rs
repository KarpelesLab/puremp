//! Replayable MPFR comparisons at mixed input and output precisions.

use super::{Float, Int, Nearest, RFloat, Sign, operand};
use puremp::RoundingMode::*;
use rug::{float::Round, integer::Order, ops::Pow};

fn rounding(case: u64) -> (puremp::RoundingMode, Round) {
    [
        (Nearest, Round::Nearest),
        (TowardNegative, Round::Down),
        (TowardPositive, Round::Up),
        (TowardZero, Round::Zero),
        (AwayFromZero, Round::AwayZero),
    ][(case % 5) as usize]
}

fn as_float(expected: RFloat) -> Float {
    let bits = expected.prec();
    let (sig, exponent) = expected.to_integer_exp().unwrap();
    let sign = if sig < 0 {
        Sign::Negative
    } else {
        Sign::Positive
    };
    let sig = Int::from_limb_vec(sign, sig.to_digits::<u64>(Order::Lsf));
    Float::from_int_exp(&sig, exponent.into(), bits.into(), Nearest)
}

fn check(case: u64, bits: u32, input: u32, scale: i32) -> usize {
    let (n, z, _) = operand(input, case);
    let shift = scale + 1 - input as i32;
    let a = Float::from_int_exp(&n, i64::from(shift), input.into(), Nearest);
    let x = RFloat::with_val(input, z) << shift;
    let (a, x) = if case & 1 == 0 { (a, x) } else { (a.neg(), -x) };
    let (mode, round) = rounding(case);

    let verify = |name: &str, got: puremp::Result<Float>, expected: RFloat| {
        let target = as_float(expected);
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

// Exercise exact and truncated products, reciprocals and reciprocal roots
// without constructing the exponent from a rounded floating-point input.
fn check_powers(case: u64, bits: u32, input: u32, scale: i32) {
    let (n, z, _) = operand(input, case);
    let shift = scale + 1 - input as i32;
    let a = Float::from_int_exp(&n, i64::from(shift), input.into(), Nearest);
    let x = RFloat::with_val(input, z) << shift;
    let (mode, round) = rounding(case);

    let verify = |base: &Float, exponent: Float, expected: RFloat| {
        let got = base.checked_pow(&exponent, bits.into(), mode);
        let target = as_float(expected);
        assert!(
            got.as_ref()
                .is_ok_and(|v| v.precision() == u64::from(bits) && v == &target),
            "pow, case={case}, bits={bits}, input={input}, scale={scale}, mode={mode:?}, y={}, error={:?}",
            exponent.to_f64(),
            got.err()
        );
    };
    verify(
        &a,
        Float::from_int_exp(&(-Int::ONE), -1, 53, Nearest),
        RFloat::with_val_round(bits, x.recip_sqrt_ref(), round).0,
    );
    let (a, x) = if case & 1 == 0 { (a, x) } else { (a.neg(), -x) };
    let e = [
        1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 16, 31, 64, 127, 256, 1000, 1024, 65535,
    ];
    let k = e[(case / 2 % e.len() as u64) as usize];
    for exponent in [k, -k] {
        verify(
            &a,
            Float::from_int(&Int::from(exponent), 64, Nearest),
            RFloat::with_val_round(bits, (&x).pow(exponent), round).0,
        );
    }
}

#[test]
fn power_transitions() {
    for case in 0..360 {
        let bits = [1, 53, 64, 128, 257, 511, 512, 521, 1024, 2049, 4096][(case % 11) as usize];
        let input = [bits, bits + 7, 64, bits * 2][(case / 7 % 4) as usize];
        check_powers(case, bits, input, (case % 17) as i32 - 8);
    }
}

#[test]
#[ignore = "long MPFR power differential run, see docs/comparison.md"]
fn powers_stress() {
    let variable =
        |name, default| std::env::var(name).map_or(default, |v| v.parse::<u64>().unwrap());
    let start = variable("PUREMP_START", 0);
    let cases = variable("PUREMP_CASES", 1000);
    for i in 0..cases {
        let case = start.checked_add(i).unwrap();
        let (bits, input, scale) = parameters(case);
        check_powers(case, bits, input, scale);
        if (i + 1) % 1000 == 0 || i + 1 == cases {
            eprintln!("through case {case}, {} comparisons", 3 * (i + 1));
        }
    }
}

fn check_roots(case: u64) {
    let (bits, input, scale) = parameters(case);
    let degrees = [
        2, 3, 4, 5, 7, 8, 9, 11, 16, 31, 64, 101, 127, 256, 513, 1024, 4095, 4096,
    ];
    let k = degrees[(case / 2 % degrees.len() as u64) as usize];
    let (n, z, _) = operand(input, case);
    let expected = rug::Integer::from(z.root_ref(k));
    assert_eq!(
        n.magnitude().nth_root_floor(k).as_limbs(),
        expected.to_digits::<u64>(Order::Lsf),
        "integer root, case={case}, input={input}, k={k}"
    );

    // Keep the scaled integer radicand below 2^17 bits.
    let bits = bits.min((1 << 17) / k - 2);
    let shift = scale + 1 - input as i32;
    let a = Float::from_int_exp(&n, i64::from(shift), input.into(), Nearest);
    let x = RFloat::with_val(input, z) << shift;
    let (a, x) = if k % 2 == 1 && case % 2 == 1 {
        (a.neg(), -x)
    } else {
        (a, x)
    };
    let (mode, round) = rounding(case);
    let got = a.checked_rootn(k, bits.into(), mode);
    let expected = as_float(RFloat::with_val_round(bits, x.root_ref(k), round).0);
    assert!(
        got.as_ref()
            .is_ok_and(|v| v.precision() == u64::from(bits) && v == &expected),
        "floating root, case={case}, input={input}, bits={bits}, k={k}, mode={mode:?}, error={:?}",
        got.err()
    );
}

#[test]
fn root_transitions() {
    for case in 0..180 {
        check_roots(case);
    }
}

#[test]
#[ignore = "long GMP and MPFR root differential run, see docs/comparison.md"]
fn roots_stress() {
    let variable =
        |name, default| std::env::var(name).map_or(default, |v| v.parse::<u64>().unwrap());
    let start = variable("PUREMP_START", 0);
    let cases = variable("PUREMP_CASES", 1000);
    for i in 0..cases {
        let case = start.checked_add(i).unwrap();
        check_roots(case);
        if (i + 1) % 1000 == 0 || i + 1 == cases {
            eprintln!("through case {case}, {} comparisons", 2 * (i + 1));
        }
    }
}

// Bound x^(n/d) with two MPFR roots and two integer powers. MPFR
// rounds both endpoints to the requested mode independently.
fn check_ratio(case: u64) {
    let (p, input, scale) = parameters(case);
    let bits = p.min(4096);
    let input = input.min(8192);
    let (mantissa, z, _) = operand(input, case);
    let shift = scale + 1 - input as i32;
    let a = Float::from_int_exp(&mantissa, i64::from(shift), input.into(), Nearest);
    let x = RFloat::with_val(input, z) << shift;
    let denominators = [
        2,
        3,
        4,
        5,
        7,
        9,
        11,
        16,
        17,
        31,
        127,
        256,
        1023,
        4096,
        65537,
        u32::MAX,
    ];
    let d = denominators[(case / 2 % denominators.len() as u64) as usize];
    let numerators = [
        -1024i32, -129, -64, -31, -9, -8, -3, -2, -1, 1, 2, 3, 7, 12, 17, 29, 333,
    ];
    let n = numerators[(case / 32 % numerators.len() as u64) as usize];
    let (a, x) = if d % 2 == 1 && case % 2 == 1 {
        (a.neg(), -x)
    } else {
        (a, x)
    };
    let (mode, round) = rounding(case);
    // Reduce first to resolve exact boundaries such as n=d=2.
    // The tested operation receives the original unreduced pair.
    let g = num_integer::Integer::gcd(&n.unsigned_abs(), &d);
    let bound = |direction| {
        let root = RFloat::with_val_round(bits + 96, x.root_ref(d / g), direction).0;
        RFloat::with_val_round(bits, (&root).pow(n / g as i32), round).0
    };
    let expected = bound(Round::Down);
    assert_eq!(
        expected,
        bound(Round::Up),
        "ambiguous reference at case={case}"
    );
    let target = as_float(expected);
    let got = a.checked_pow_ratio(n.into(), d, bits.into(), mode);
    assert!(
        got.as_ref()
            .is_ok_and(|v| v.precision() == u64::from(bits) && v == &target),
        "ratio power, case={case}, input={input}, bits={bits}, n={n}, d={d}, mode={mode:?}, error={:?}",
        got.err()
    );
}

#[test]
fn ratio_transitions() {
    for case in (0..2720).step_by(13) {
        check_ratio(case);
    }
}

#[test]
#[ignore = "long MPFR rational power differential run, see docs/comparison.md"]
fn ratios_stress() {
    let variable =
        |name, default| std::env::var(name).map_or(default, |v| v.parse::<u64>().unwrap());
    let start = variable("PUREMP_START", 0);
    let cases = variable("PUREMP_CASES", 1000);
    for i in 0..cases {
        let case = start.checked_add(i).unwrap();
        check_ratio(case);
        if (i + 1) % 1000 == 0 || i + 1 == cases {
            eprintln!("through case {case}, {} comparisons", i + 1);
        }
    }
}

#[cfg(feature = "root-checks")]
fn check_algebraic(case: u64, dense: bool) -> usize {
    use puremp::{Poly, Rational};
    let (bits, input, _) = parameters(case);
    let bits = bits.min(if dense { 4096 } else { 512 });
    let input = input.min(384);
    let degree = [2, 3, 4, 5, 7, 8, 9, 16][case as usize % 8];
    let (a, z, _) = operand(input, case);
    let shift = ((case.wrapping_mul(0xd134_2543_de82_ef95) >> 32) % 2049) as i32 - 1024;
    let x = RFloat::with_val(input, z) << shift;
    let c = Rational::from_integer(a).mul(&Rational::power_of_two(shift));
    let negative = degree % 2 == 1 && case & 8 != 0;
    let mut f = Poly::monomial(Rational::ONE, degree as usize).add(&Poly::constant(if negative {
        c
    } else {
        c.neg()
    }));
    if case.is_multiple_of(13) {
        f = f.mul(&f);
    }
    if case % 7 == 1 {
        f = f.mul(&Poly::new(vec![
            Rational::ONE,
            Rational::ZERO,
            Rational::ONE,
        ]));
    }
    if dense {
        // Q^2 + 1 is positive on the entire real axis, so even a
        // nontrivial dense factor preserves the MPFR reference roots.
        let mut state = case.wrapping_add(1);
        let q = Poly::new(
            (0..=4 + case as usize % 6)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    Rational::from((state >> 48) as i64 - 32768)
                })
                .collect(),
        );
        f = f.mul(&q.mul(&q).add(&Poly::constant(Rational::ONE)));
    }
    let (mode, round) = rounding(case);
    let roots = f.real_roots(bits.into(), mode);
    let reference = |r| as_float(RFloat::with_val_round(bits, x.root_ref(degree), r).0);
    let mut expected = Vec::new();
    if negative || degree % 2 == 0 {
        let opposite = match round {
            Round::Down => Round::Up,
            Round::Up => Round::Down,
            r => r,
        };
        expected.push(reference(opposite).neg());
    }
    if !negative {
        expected.push(reference(round));
    }
    assert_eq!(
        roots, expected,
        "root case {case}, bits={bits}, shift={shift}, degree={degree}, mode={mode:?}"
    );
    assert!(roots.iter().all(|x| x.precision() == u64::from(bits)));
    roots.len()
}

#[cfg(feature = "root-checks")]
#[test]
fn algebraic_transitions() {
    for case in 0..80 {
        check_algebraic(case, false);
        if case < 12 {
            check_algebraic(case, true);
        }
    }
}

#[cfg(feature = "root-checks")]
#[test]
#[ignore = "long MPFR comparison for polynomial roots, see docs/comparison.md"]
fn algebraic_stress() {
    algebraic_cases(false);
}

#[cfg(feature = "root-checks")]
#[test]
#[ignore = "dense high-precision root checks against MPFR, see docs/comparison.md"]
fn algebraic_dense_stress() {
    algebraic_cases(true);
}

#[cfg(feature = "root-checks")]
fn algebraic_cases(dense: bool) {
    let variable =
        |name, default| std::env::var(name).map_or(default, |v| v.parse::<u64>().unwrap());
    let start = variable("PUREMP_START", 0);
    let cases = variable("PUREMP_CASES", 1000);
    let mut count = 0;
    for i in 0..cases {
        let case = start.checked_add(i).unwrap();
        count += check_algebraic(case, dense);
        if (i + 1) % 1000 == 0 || i + 1 == cases {
            eprintln!("through case {case}, {count} comparisons");
        }
    }
}
