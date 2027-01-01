//! Narrow format encodings, directed rounding and double-rounding traps.
#![cfg(feature = "float")]

use puremp::{
    Error, Float,
    FloatFormat::{self, *},
    FloatOverflow::*,
    Result,
    RoundingMode::{self, *},
};

const NARROW: [FloatFormat; 7] = [Binary16, BFloat16, E5M2, E4M3Fn, E3M2, E2M3, E2M1];
const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardPositive,
    TowardNegative,
    AwayFromZero,
];

#[test]
fn interchange_ranges() -> Result<()> {
    for (fmt, bits, precision, minimum, maximum, largest) in [
        (Binary16, 16, 11, -24, 0x7bff, 65504.),
        (
            BFloat16,
            16,
            8,
            -133,
            0x7f7f,
            f64::from(f32::from_bits(0x7f7f0000)),
        ),
        (E5M2, 8, 3, -16, 0x7b, 57344.),
        (E4M3Fn, 8, 4, -9, 0x7e, 448.),
        (E3M2, 6, 3, -4, 0x1f, 28.),
        (E2M3, 6, 4, -3, 0x1f, 7.5),
        (E2M1, 4, 2, -1, 7, 6.),
    ] {
        assert_eq!((fmt.bit_width(), fmt.precision()), (bits, precision));
        assert_eq!(fmt.max_finite_bits(), maximum);
        assert_eq!(fmt.decode(1)?.to_f64(), 2f64.powi(minimum));
        assert_eq!(fmt.decode(maximum)?.to_f64(), largest);
        assert!(fmt.decode(1 << (bits - 1))?.is_sign_negative());
        assert_eq!(fmt.decode(1 << bits), Err(Error::Domain));
        assert_eq!(fmt.decode(u64::MAX), Err(Error::Domain));
    }
    Ok(())
}

#[test]
fn every_narrow_code_roundtrips() -> Result<()> {
    for fmt in NARROW {
        let sign = 1 << (fmt.bit_width() - 1);
        for code in 0..2 * sign {
            let x = fmt.decode(code)?;
            assert_eq!(x.precision(), fmt.precision());
            if x.is_nan() {
                let canonical = canonical_nan(fmt);
                assert_eq!(fmt.encode(&x, Nearest, Saturate)?, canonical);
                assert!(fmt.decode(canonical)?.is_nan());
            } else {
                assert_eq!(x.is_sign_negative(), code >= sign);
                for m in MODES {
                    assert_eq!(fmt.encode(&x, m, Native)?, code);
                }
            }
        }
    }
    Ok(())
}

fn canonical_nan(fmt: FloatFormat) -> u64 {
    match fmt {
        Binary16 => 0x7e00,
        BFloat16 => 0x7fc0,
        E5M2 => 0x7e,
        E4M3Fn => 0x7f,
        _ => panic!("unexpected NaN"),
    }
}

#[test]
fn adjacent_midpoints_and_neighbors() -> Result<()> {
    for fmt in NARROW {
        let sign = 1 << (fmt.bit_width() - 1);
        for lo in 0..fmt.max_finite_bits() {
            // All narrow values and their midpoints are exact binary64.
            let a = fmt.decode(lo)?.to_f64();
            let b = fmt.decode(lo + 1)?.to_f64();
            assert!(a < b);
            let mid = Float::from_f64(0.5 * (a + b), 137, Nearest);
            for (x, near) in [
                (mid.next_down(), lo),
                (mid.next_up(), lo + 1),
                (mid, lo + (lo & 1)),
            ] {
                for (y, mask, up, down) in [
                    (&x, 0, TowardPositive, TowardNegative),
                    (&x.neg(), sign, TowardNegative, TowardPositive),
                ] {
                    assert_eq!(fmt.encode(y, Nearest, Native)?, mask | near);
                    assert_eq!(fmt.encode(y, TowardZero, Native)?, mask | lo);
                    assert_eq!(fmt.encode(y, AwayFromZero, Native)?, mask | (lo + 1));
                    assert_eq!(fmt.encode(y, up, Native)?, mask | (lo + 1));
                    assert_eq!(fmt.encode(y, down, Native)?, mask | lo);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn overflow_and_underflow() -> Result<()> {
    let x = |v| Float::from_f64(v, 113, Nearest);
    for (fmt, midpoint) in [
        (Binary16, 65520.),
        (E5M2, 61440.),
        (E4M3Fn, 464.),
        (E2M1, 7.),
    ] {
        let tie = x(midpoint);
        let max = fmt.max_finite_bits();
        assert_eq!(fmt.encode(&tie.next_down(), Nearest, Native)?, max);
        assert_eq!(fmt.encode(&tie.next_up(), Nearest, Saturate)?, max);
        assert_eq!(fmt.encode(&tie.next_up(), TowardZero, Native)?, max);
        if fmt == E4M3Fn {
            assert_eq!(fmt.encode(&tie, Nearest, Native)?, max);
            assert!(fmt.quantize(&tie.next_up(), Nearest, Native)?.is_nan());
        } else if fmt == E2M1 {
            assert_eq!(fmt.encode(&tie, Nearest, Native), Err(Error::Overflow));
        } else {
            assert!(fmt.quantize(&tie, Nearest, Native)?.is_infinite());
        }
    }
    for fmt in [E2M1, E2M3, E3M2] {
        assert_eq!(
            fmt.encode(&Float::nan(20), Nearest, Saturate),
            Err(Error::Domain)
        );
        assert_eq!(
            fmt.encode(&Float::infinity(20), Nearest, Native),
            Err(Error::Overflow)
        );
    }
    for fmt in NARROW {
        let tiny = Float::zero(81).next_up();
        let large = Float::infinity(81).next_down();
        let sign = 1 << (fmt.bit_width() - 1);
        assert_eq!(fmt.encode(&tiny, Nearest, Native)?, 0);
        assert_eq!(fmt.encode(&tiny.neg(), TowardNegative, Native)?, sign | 1);
        assert_eq!(
            fmt.encode(&large, Nearest, Saturate)?,
            fmt.max_finite_bits()
        );
        assert_eq!(
            fmt.encode(&large.neg(), TowardPositive, Native)?,
            sign | fmt.max_finite_bits()
        );
        assert_eq!(
            fmt.encode(&Float::neg_infinity(1), Nearest, Saturate)?,
            sign | fmt.max_finite_bits()
        );
    }
    Ok(())
}

#[test]
fn native_interoperability() -> Result<()> {
    for v in [
        0.,
        -0.,
        1.,
        -1.,
        f64::from_bits(1),
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::INFINITY,
    ] {
        assert_eq!(
            Binary64.decode(v.to_bits())?.to_f64().to_bits(),
            v.to_bits()
        );
        let x = Float::from_f64(v, 128, Nearest);
        for y in [&x, &x.next_down(), &x.next_up()] {
            for mode in MODES {
                assert_eq!(
                    Binary64.encode(y, mode, Native)?,
                    y.to_f64_round(mode).to_bits()
                );
                let b = y.to_f32_round(mode).to_bits();
                assert_eq!(Binary32.encode(y, mode, Native)?, u64::from(b));
                assert_eq!(Binary32.decode(u64::from(b))?.to_f32().to_bits(), b);
            }
        }
    }
    Ok(())
}
