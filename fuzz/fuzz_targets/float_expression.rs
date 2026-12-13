#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, RoundingMode::*};

fuzz_target!(|bytes: &[u8]| {
    let &[bits, flags, ref data @ ..] = bytes else {
        return;
    };
    let p = u64::from(bits % 96) + 1;
    let mode = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ][usize::from(flags % 5)];

    // Exercise malformed expressions too. Restrict the alphabet to prevent
    // arbitrary powers or long-running transcendental calls. Leave room for
    // the extra level of nesting in the second evaluation.
    const CHARS: &[u8] = b"0123456789.+-*/() \t";
    let raw: String = data
        .iter()
        .take(48)
        .map(|&b| char::from(CHARS[usize::from(b) % CHARS.len()]))
        .collect();
    if let Ok(value) = Float::eval(&raw, p, mode) {
        assert!(value.is_finite());
        assert_eq!(value.precision(), p);
        let wrapped = Float::eval(&format!("( {raw} )"), p, mode).unwrap();
        assert_eq!(value, wrapped);
        assert_eq!(value.is_sign_negative(), wrapped.is_sign_negative());
    }

    // Valid syntax with nested arguments, a unary sign, and mixed
    // precedence. Compare every rounded operation with the direct API.
    let &[a, b, c, d, ..] = data else { return };
    let eval = |x: u8| Float::from_int(&Int::from(x), p, mode);
    let (expr, term) = if flags & 8 == 0 {
        (
            format!("-{a} + {b} * {c} / {d}"),
            eval(b).mul(&eval(c), p, mode),
        )
    } else {
        (
            format!("-{a} + fma({b}, {c}, -{a}) / {d}"),
            eval(b)
                .checked_fma(&eval(c), &eval(a).neg(), p, mode)
                .unwrap(),
        )
    };
    let expected = term
        .checked_div(&eval(d), p, mode)
        .map(|v| eval(a).neg().add(&v, p, mode));
    let got = Float::eval(&expr, p, mode);
    assert_eq!(got, expected, "{expr}");
    if let (Ok(a), Ok(b)) = (got, expected) {
        assert_eq!(a.precision(), p);
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
    }
});
