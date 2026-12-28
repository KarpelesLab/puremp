//! Single-rounding floating-point vector operations.

use super::{Run, dyadic, float_case};
use gmp_mpfr_sys::mpfr::{self, rnd_t::RNDN};
use puremp::{Float, FloatScratch, RoundingMode::Nearest};
use rug::Float as RFloat;
use std::hint::black_box;

const LEN: u32 = 16;

fn inputs(bits: u32) -> [(Vec<Float>, Vec<RFloat>); 2] {
    // Stagger the binary scales so low bits can affect the rounded sum.
    let left = (0..LEN)
        .map(|i| {
            let (a, x) = dyadic(bits, u64::from(i + 1));
            let a = a.checked_ldexp(-i128::from(i)).unwrap();
            let x = x >> i;
            if i % 2 == 0 { (a, x) } else { (-a, -x) }
        })
        .unzip();
    let right = (0..LEN)
        .map(|i| dyadic(bits, u64::from(LEN + i + 1)))
        .unzip();
    [left, right]
}

// Scaling the left vector to one integer grid costs LEN-1 extra bits.
// Allow the full square and enough carry bits for all LEN terms.
fn square_bits(bits: u32) -> u32 {
    2 * (bits + LEN - 1) + LEN.next_power_of_two().ilog2()
}

pub(super) fn compare(run: Run, bits: u32) {
    let [(xs, x), (ys, y)] = inputs(bits);
    let prec = u64::from(bits);
    let wide = square_bits(bits);
    // MPFR takes arrays of mutable pointers but reads the inputs only.
    // Keep the vectors alive and fixed for the duration of all three calls.
    let px: Vec<_> = x.iter().map(|v| v.as_raw().cast_mut()).collect();
    let py: Vec<_> = y.iter().map(|v| v.as_raw().cast_mut()).collect();

    float_case(
        run,
        bits,
        "float.sum",
        || Float::sum(black_box(&xs), prec, Nearest),
        || RFloat::with_val(bits, RFloat::sum(black_box(&x).iter())),
        || {
            let mut out = RFloat::new(bits);
            // SAFETY: px contains LEN live source pointers distinct from out.
            unsafe { mpfr::sum(out.as_raw_mut(), black_box(px.as_ptr()), LEN.into(), RNDN) };
            out
        },
    );
    float_case(
        run,
        bits,
        "float.dot",
        || Float::dot(black_box(&xs), &ys, prec, Nearest),
        || RFloat::with_val(bits, RFloat::dot(black_box(&x).iter().zip(&y))),
        || {
            let mut out = RFloat::new(bits);
            // SAFETY: both LEN input arrays refer to live values, disjoint from out.
            unsafe {
                mpfr::dot(
                    out.as_raw_mut(),
                    black_box(px.as_ptr()),
                    py.as_ptr(),
                    LEN.into(),
                    RNDN,
                )
            };
            out
        },
    );
    float_case(
        run,
        bits,
        "float.norm",
        || Float::norm(black_box(&xs), prec, Nearest),
        || {
            let sum = RFloat::with_val(wide, RFloat::dot(black_box(&x).iter().zip(&x)));
            RFloat::with_val(bits, sum.sqrt_ref())
        },
        || {
            let mut sum = RFloat::new(wide);
            let mut out = RFloat::new(bits);
            // SAFETY: the same LEN live values are read twice. Each
            // destination is initialized and distinct from all sources.
            unsafe {
                mpfr::dot(
                    sum.as_raw_mut(),
                    black_box(px.as_ptr()),
                    px.as_ptr(),
                    LEN.into(),
                    RNDN,
                );
                mpfr::sqrt(out.as_raw_mut(), sum.as_raw(), RNDN);
            }
            out
        },
    );

    macro_rules! reused {
        ($name:literal, $method:ident, $ternary:ident, $($operand:ident),+) => {{
            let mut scratch = FloatScratch::new();
            let mut out = Float::zero(prec);
            let (expected, direction) = Float::$ternary($(&$operand,)+ prec, Nearest);
            for _ in 0..2 {
                assert_eq!(scratch.$method(&mut out, $(&$operand,)+ Nearest), Ok(direction));
                assert_eq!(out, expected);
            }
            run.measure($name, bits, "puremp", || {
                let dir = scratch.$method(&mut out, $(black_box(&$operand),)+ Nearest).unwrap();
                black_box(&out);
                dir
            });
        }};
    }
    reused!("float.sum_reused", sum_into, sum_ternary, xs);
    reused!("float.dot_reused", dot_into, dot_ternary, xs, ys);
    reused!("float.norm_reused", norm_into, norm_ternary, xs);
}

#[test]
fn compare_reduction_rounding() {
    use super::exact;
    use puremp::RoundingMode::*;
    use rug::float::Round;
    use std::cmp::Ordering;

    let mut scratch = FloatScratch::new();
    for bits in [1, 53, 64, 65, 127, 256, 521, 1024, 4096] {
        let [(xs, x), (ys, y)] = inputs(bits);
        let (squares, dir) = RFloat::with_val_round(
            square_bits(bits),
            RFloat::dot(x.iter().zip(&x)),
            Round::Nearest,
        );
        assert_eq!(dir, Ordering::Equal);
        let mut out = Float::zero(bits.into());
        for (mode, rnd) in [
            (Nearest, Round::Nearest),
            (TowardNegative, Round::Down),
            (TowardPositive, Round::Up),
            (TowardZero, Round::Zero),
            (AwayFromZero, Round::AwayZero),
        ] {
            macro_rules! check {
                ($reference:expr, $method:ident, $ternary:ident, $($operand:ident),+) => {{
                    let (reference, dir) = RFloat::with_val_round(bits, $reference, rnd);
                    let expected = exact(&reference);
                    let (value, flag) = Float::$ternary($(&$operand,)+ bits.into(), mode);
                    assert_eq!((&value, flag), (&expected, dir));
                    assert_eq!(scratch.$method(&mut out, $(&$operand,)+ mode), Ok(dir));
                    assert_eq!(out, expected);
                    assert_eq!(out.precision(), u64::from(bits));
                }};
            }
            check!(RFloat::sum(x.iter()), sum_into, sum_ternary, xs);
            check!(RFloat::dot(x.iter().zip(&y)), dot_into, dot_ternary, xs, ys);
            check!(squares.sqrt_ref(), norm_into, norm_ternary, xs);
        }
    }
}
