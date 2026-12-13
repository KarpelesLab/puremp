#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Decimal, DecimalContext, Error, Int, Rounding::*};

// A small independent exact oracle. The largest scaled operand has at most
// 35 digits (an i16 times 10^30), so even doubling a remainder fits i128.
fuzz_target!(|bytes: &[u8]| {
    let &[x, y, mode, ref extra @ ..] = bytes else {
        return;
    };
    let byte = |i| extra.get(i).copied().unwrap_or(0);
    let coeff = |lo, hi| i64::from(i16::from_le_bytes([lo, hi]));
    let exp = |c: u8| i64::from(c % 21) - 10;
    let (x, y) = (coeff(x, byte(3)), coeff(y, byte(4)));
    let (a, b, target) = (exp(byte(0)), exp(byte(1)), exp(byte(2)));
    let mode = [Down, Up, Floor, Ceiling, HalfUp, HalfDown, HalfEven][usize::from(mode % 7)];
    let (lhs, rhs) = (Decimal::new(Int::from(x), a), Decimal::new(Int::from(y), b));
    let mut ctx = DecimalContext::new(3, mode);
    let got = ctx.div_quantized(&lhs, &rhs, target);
    assert_eq!(got, lhs.checked_div_quantized(&rhs, target, mode));
    if y == 0 {
        assert_eq!(got, Err(Error::DivisionByZero));
        assert!(ctx.status().division_by_zero);
        return;
    }
    let shift = a - b - target;
    let num = i128::from(x) * 10i128.pow(shift.max(0) as u32);
    let den = i128::from(y) * 10i128.pow((-shift).max(0) as u32);
    let (q, r) = (num / den, (num % den).abs());
    let sign = num.signum() * den.signum();
    let away = r != 0
        && match mode {
            Down => false,
            Up => true,
            Floor => sign < 0,
            Ceiling => sign > 0,
            HalfUp => 2 * r >= den.abs(),
            HalfDown => 2 * r > den.abs(),
            HalfEven => 2 * r > den.abs() || 2 * r == den.abs() && q % 2 != 0,
        };
    let value = got.unwrap();
    assert_eq!(value.exponent(), target);
    assert_eq!(
        value.coefficient().to_i128(),
        Some(if away { q + sign } else { q })
    );
    assert_eq!(ctx.status().inexact, r != 0);
    assert_eq!(ctx.quantize(&value, target).unwrap(), value);
    assert_eq!(ctx.status().inexact, r != 0);
});
