#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Complex, Float, Int, RoundingMode::*};

fuzz_target!(|bytes: &[u8]| {
    let &[case, bits, x, y, ref extra @ ..] = bytes else {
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
    let f = |v: u8| Float::from_int_exp(&Int::from(v as i8 as i64), -6, 8, Nearest);
    let z = Complex::new(f(x), f(y));
    let rotate = |z: Complex<Float>| Complex::new(z.im.neg(), z.re);
    let iz = rotate(z.clone());
    let n = i64::from(extra.first().copied().unwrap_or(0) % 13) - 6;
    // Multiplication by i only exchanges components and changes a
    // sign. Reversing the two directed modes accounts for negation.
    let flip = match m {
        TowardPositive => TowardNegative,
        TowardNegative => TowardPositive,
        _ => m,
    };
    let turn = |v: Complex<Float>, k: i64| {
        let mut t = v;
        for _ in 0..k.rem_euclid(4) {
            t = rotate(t);
        }
        t
    };
    let (lhs, a, b, k) = match (case >> 3) % 3 {
        0 => (
            iz.checked_erf(p, m),
            z.checked_erfi(p, m),
            z.checked_erfi(p, flip),
            1,
        ),
        1 => (
            iz.checked_bessel_j(n, p, m),
            z.checked_bessel_i(n, p, m),
            z.checked_bessel_i(n, p, flip),
            n,
        ),
        _ => (
            iz.checked_bessel_i(n, p, m),
            z.checked_bessel_j(n, p, m),
            z.checked_bessel_j(n, p, flip),
            n,
        ),
    };
    let a = turn(a.unwrap(), k);
    let b = turn(b.unwrap(), k);
    let phase = k.rem_euclid(4);
    let re = if phase == 1 || phase == 2 { b.re } else { a.re };
    let im = if phase >= 2 { b.im } else { a.im };
    assert_eq!(lhs.unwrap(), Complex::new(re, im));
});
