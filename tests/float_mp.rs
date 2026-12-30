//! Cross-check multi-prime reduction against the independent exponential
//! series and AGM logarithm above the embedded table precision.
#![cfg(feature = "float")]

use core::str::FromStr;
use puremp::{Error, Float, RoundingMode, RoundingMode::*};

const MODES: &[RoundingMode] = &[
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn check_rounding(
    x: &Float,
    f: fn(&Float, u64, RoundingMode) -> Float,
    precisions: &[u64],
    modes: &[RoundingMode],
) {
    // Use an enclosure to rule out double rounding of the reference.
    let lo = f(x, 33_024, TowardNegative);
    let hi = lo.next_up();
    for &p in precisions {
        for &mode in modes {
            let want = lo.round(p, mode);
            assert_eq!(want, hi.round(p, mode), "ambiguous reference");
            assert_eq!(f(x, p, mode), want, "{x:?} at {p} bits with {mode:?}");
        }
    }
}

#[test]
fn multiprime_exp_matches_series_random() {
    let mut seed = 0x0BADF00Du64;
    for prec in [
        384, 512, 1000, 2048, 4096, 8000, 9000, 12_288, 16_384, 32_768,
    ] {
        for _ in 0..40 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let whole = (seed >> 40) as i64 % 200 - 100;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let frac = (seed >> 40) % 1_000_000_000;
            let x = Float::from_str(&format!("{whole}.{frac:09}")).unwrap();
            check_rounding(&x, Float::exp, &[prec], &[Nearest]);
        }
    }
}

#[test]
fn multiprime_exp_edge_cases() {
    for s in [
        "0.0001",
        "-0.0001",
        "1",
        "-1",
        "0.6931471805599453",
        "3.14159",
        "88.5",
        "-88.5",
        "709.78",
    ] {
        let x = Float::from_str(s).unwrap();
        check_rounding(&x, Float::exp, &[500, 1500, 2048, 4096], MODES);
    }
}

#[test]
fn upper_reduction_transitions() {
    // Exp reserves a full guard limb before switching to halving. Ln uses
    // the table until its initial 24 guard bits exceed 32,832 bits.
    let x = Float::from_f64(0.8125, 53, Nearest);
    let exp_precisions = &[8192, 8193, 16_384, 16_385, 32_768, 32_769];
    let log_precisions = &[9192, 9193, 16_424, 16_425, 32_808, 32_809];
    check_rounding(&x, Float::exp, exp_precisions, MODES);
    check_rounding(&x.neg(), Float::exp, exp_precisions, MODES);
    check_rounding(&x, Float::exp2, exp_precisions, MODES);
    check_rounding(&x.neg(), Float::expm1, exp_precisions, MODES);
    check_rounding(&x, Float::ln, log_precisions, MODES);
    check_rounding(&x, Float::log2, log_precisions, MODES);
    check_rounding(&x, Float::log1p, log_precisions, MODES);
}

#[test]
fn agm_logarithm_respects_work_limits() {
    let x = Float::from_f64(1. + 2f64.powi(-20), 53, Nearest);
    let large = x.checked_ldexp(1000).unwrap();
    for p in [32_808, 32_809, 49_152] {
        let reference = |input: &Float| {
            let lo = input.ln(p + 256, TowardNegative);
            let want = lo.round(p, Nearest);
            assert_eq!(want, lo.next_up().round(p, Nearest));
            Ok(want)
        };
        // Twenty bits of cancellation exhaust a small budget. At the
        // last table precision a retry has to cross over to the AGM.
        assert_eq!(
            x.checked_ln_with_limit(p, Nearest, p + 24),
            Err(Error::ResourceLimit)
        );
        assert_eq!(x.checked_ln_with_limit(p, Nearest, p + 64), reference(&x));
        // A tight limit may still suffice for a larger result.
        assert_eq!(
            large.checked_ln_with_limit(p, Nearest, p + 24),
            reference(&large)
        );
    }
}
