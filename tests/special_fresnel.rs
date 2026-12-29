//! Signed corrections to exact rounding boundaries in Fresnel integrals.
#![cfg(feature = "float")]

use puremp::{Float, Int, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardPositive,
    TowardNegative,
    TowardZero,
    AwayFromZero,
];

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn tiny_argument_and_exact_midpoints() {
    let x = pow2(-65536);
    // S(x) = πx³/6 + O(x⁷). At this x the next term is smaller
    // than 2^-262144 times the leading term, given here to 237 bits.
    let s = Float::from_exact_string(
        "115639869973426286150689106870565370767400543635175205853389788029333399p-196845@237",
    )
    .unwrap();
    for p in [1, 2, 53, 128] {
        let y = x.round(p, Nearest);
        for m in MODES {
            let lower = matches!(m, TowardNegative | TowardZero);
            let upper = matches!(m, TowardPositive | TowardZero);
            let c = if lower { y.next_down() } else { y.clone() };
            let neg_c = if upper { y.neg().next_up() } else { y.neg() };
            assert_eq!(x.checked_fresnel_c(p, m), Ok(c));
            assert_eq!(x.neg().checked_fresnel_c(p, m), Ok(neg_c));
            assert_eq!(x.checked_fresnel_s(p, m), Ok(s.round(p, m)));
            assert_eq!(x.neg().checked_fresnel_s(p, m), Ok(s.neg().round(p, m)));
        }
        // C(t) is just below t. Even a midpoint that would tie up
        // when rounded directly must round down here.
        let t = y.next_up().round(p + 1, Nearest).next_up();
        assert_eq!(t.checked_fresnel_c(p, Nearest), Ok(y.next_up()));
    }
}

#[test]
fn huge_integer_and_fractional_phases() {
    // The signs of the corrections to 1/2 follow from the first
    // nonzero terms in sin(φ)/(πx) − cos(φ)/(π²x³) for C and
    // −cos(φ)/(πx) − sin(φ)/(π²x³) for S, where φ = πx²/2.
    let offset = |n| {
        pow2(8192).add(
            &Float::from_int_exp(&Int::from(n), -1, 2, Nearest),
            8194,
            Nearest,
        )
    };
    for (x, c_above, s_above) in [
        (pow2(65536), false, false), // φ = 0 mod 2π
        (offset(2), true, false),    // π/2
        (offset(1), true, false),    // π/8
        (offset(3), false, true),    // 9π/8
    ] {
        for p in [1, 2, 53, 128] {
            // The exact results are closer to 1/2 than either
            // adjacent (p+2)-bit value and on the indicated side.
            let half = pow2(-1).round(p + 2, Nearest);
            for m in MODES {
                for neg in [false, true] {
                    let arg = if neg { x.neg() } else { x.clone() };
                    let expected = |above: bool| {
                        let y = if above {
                            half.next_up()
                        } else {
                            half.next_down()
                        };
                        let y = if neg { -y } else { y };
                        y.round(p, m)
                    };
                    assert_eq!(arg.checked_fresnel_c(p, m), Ok(expected(c_above)));
                    assert_eq!(arg.checked_fresnel_s(p, m), Ok(expected(s_above)));
                }
            }
        }
    }
}

#[test]
fn cancellation_at_half() {
    // Adjacent 192-bit inputs straddle C(x) = 1/2 near sqrt(102).
    // mpmath gives C(x) − 1/2 ≈ −5.96e−58 at the larger input
    // and +1.95e−57 at its predecessor.
    let x = Float::from_exact_string(
        "3962264829712587311562257994528329089801447899004550452643p-188@192",
    )
    .unwrap();
    let half = pow2(-1).round(53, Nearest);
    assert_eq!(
        x.checked_fresnel_c(53, TowardNegative),
        Ok(half.next_down())
    );
    assert_eq!(
        x.next_down().checked_fresnel_c(53, TowardPositive),
        Ok(half.next_up())
    );
}

#[test]
fn series_crossover() {
    // Independent mpmath values on either side of x² = p + 48.
    for (x, c, s) in [
        (
            11.5,
            "451014757526259476897569726935338388074603855651079103542251182112993955p-239@239",
            "838197157797150611367508469125403583146862671505526671737139440947447613p-240@239",
        ),
        (
            11.75,
            "1757683807861580520251787230986973924068641967042883780399621639990049811p-241@240",
            "931067354959451902937022560860847542993055759420474508412628853771943543p-240@240",
        ),
    ] {
        let x = Float::from_f64(x, 53, Nearest);
        let c = Float::from_exact_string(c).unwrap();
        let s = Float::from_exact_string(s).unwrap();
        for m in MODES {
            assert_eq!(x.checked_fresnel_c(88, m), Ok(c.round(88, m)));
            assert_eq!(x.checked_fresnel_s(88, m), Ok(s.round(88, m)));
        }
    }
}
