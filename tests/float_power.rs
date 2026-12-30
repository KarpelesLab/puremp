//! Exact dyadic powers, signed results and extreme scale cancellation.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn x(n: i64, e: i64) -> Float {
    Float::from_int_exp(
        &Int::from_i64(n),
        e,
        64 - n.unsigned_abs().leading_zeros() as u64,
        Nearest,
    )
}

#[test]
fn exact_powers_and_midpoints() {
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            x(81, 0).checked_pow_with_limit(&x(3, -2), 4, mode, 4),
            Ok(x(27, 0).round(4, mode))
        );
        assert_eq!(x(81, -4).pow(&x(1, -2), 5, mode), x(3, -1));
        assert_eq!(x(-3, 0).pow(&x(3, 0), 4, mode), x(-27, 0).round(4, mode));
        assert_eq!(
            x(-3, 0).pow(&x(-3, 0), 12, mode),
            x(-1, 0).div(&x(27, 0), 12, mode)
        );
        assert_eq!(x(1, 8).pow(&x(-3, -3), 1, mode), x(1, -3));
    }
}

#[test]
fn wide_scales() {
    let near = x(1, 0).add(&x(1, -70000), 70001, Nearest);
    assert_eq!(
        near.checked_pow(&x(1, 70000), 53, Nearest),
        Float::checked_e(53, Nearest)
    );
    assert_eq!(
        x(3, 0).checked_pow(&x(1, i64::MAX), 53, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        x(1, 1).checked_pow(&x(-1, 63), 1, Nearest),
        Ok(x(1, i64::MIN))
    );
    assert_eq!(
        x(1, 1).checked_pow(&x(1, 63), 2, Nearest),
        Ok(Float::from_int_exp(&Int::from(2), i64::MAX, 2, Nearest))
    );
    assert_eq!(
        x(3, 0).pow(&x(1, i64::MIN), 53, TowardPositive),
        x(1, 0).round(53, Nearest).next_up()
    );
}

#[test]
fn domains_and_budgets() {
    let z = Float::neg_zero(64);
    assert!(z.pow(&x(3, 0), 53, Nearest).is_sign_negative());
    assert_eq!(z.pow(&x(-3, 0), 53, Nearest), Float::neg_infinity(53));
    assert_eq!(z.pow(&z, 53, Nearest), x(1, 0));
    assert_eq!(z.checked_pow(&x(-3, 0), 53, Nearest), Err(Error::Domain));
    assert_eq!(
        x(-1, 0).checked_pow(&x(1, -1), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x(3, 0).checked_pow_with_limit(&x(1, -3), 53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        x(1, 0).checked_pow(&Float::nan(1), 53, Nearest),
        Err(Error::Domain)
    );
}

const MODES: [puremp::RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

#[test]
fn reciprocal_root_with_no_extra_precision() {
    let y = x(-1, -1).round(1025, Nearest);
    for a in [
        x(1, 6),
        x(1, -7),
        x(3, 0),
        x(5, i64::MIN),
        x(3, i64::MAX),
        Float::pi(5000, Nearest),
    ] {
        for p in [1, 2, 11, 53, 257, 4096] {
            for mode in MODES {
                let expected = a.checked_recip_sqrt(p, mode).unwrap();
                let actual = a.checked_pow_with_limit(&y, p, mode, p).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(actual.precision(), p);
            }
        }
    }
    assert_eq!(x(-1, 0).checked_pow(&y, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        Float::neg_zero(53).checked_pow(&y, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x(3, 0).checked_pow_with_limit(&y, 53, Nearest, 52),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn dense_integer_powers_round_once() {
    for p in [53, 257, 521, 1024] {
        let a = Float::pi(p, Nearest);
        for base in [a.clone(), a.neg().checked_ldexp(-2).unwrap()] {
            for n in [-8, -5, -3, -2, -1, 1, 2, 3, 5, 8] {
                let value = base.to_rational().unwrap().pow(n);
                let exponent = x(n.into(), 0).round(512, Nearest);
                for mode in MODES {
                    let actual = base.checked_pow_with_limit(&exponent, p, mode, p).unwrap();
                    assert_eq!(actual, Float::from_rational(&value, p, mode));
                    assert_eq!(actual.precision(), p);
                }
            }
        }
    }
}

#[test]
fn reciprocal_and_square_with_extreme_scales() {
    for value in [x(-3, i64::MAX), x(7, i64::MIN), x(-1, i64::MIN)] {
        for mode in MODES {
            for p in [1, 2, 53, 257] {
                assert_eq!(
                    value.checked_pow(&x(-1, 0), p, mode),
                    x(1, 0).checked_div(&value, p, mode)
                );
                assert_eq!(
                    value.checked_pow(&x(1, 0), p, mode),
                    value.checked_round(p, mode)
                );
                assert_eq!(
                    value.checked_pow(&x(2, 0), p, mode),
                    value.checked_mul(&value, p, mode)
                );
            }
        }
    }
}

#[test]
fn bounded_products_and_logarithmic_fallback() {
    let p = 193;
    let unit = x(1, 0);
    let near = unit.add(&x(1, -999), 1000, Nearest);
    for base in [x(3, -1), Float::pi(193, Nearest).neg(), near] {
        for n in [-129, -32, -9, 8, 23, 64, 127] {
            let value = base.to_rational().unwrap().pow(n);
            for mode in MODES {
                assert_eq!(
                    base.checked_pow(&x(n.into(), 0), p, mode),
                    Ok(Float::from_rational(&value, p, mode))
                );
            }
        }
    }
    for m in [65_535, 65_536] {
        let a = Float::pi(p, Nearest);
        let midpoint = a.checked_pow(&x(m, 0), 2 * p, Nearest).unwrap();
        for mode in MODES {
            assert_eq!(
                a.checked_pow(&x(m, 0), p, mode),
                midpoint.checked_round(p, mode)
            );
        }
    }
}

#[test]
fn exact_rational_exponents_reduce_before_domain_checks() {
    for mode in MODES {
        for p in [1, 3, 53, 128, 257] {
            for (n, d, base) in [
                (5, 3, x(-7, -2)),
                (4, 5, x(-13, 1)),
                (-3, 7, x(-17, 2)),
                (-2, 3, x(9, -2)),
                (3, 2, x(5, 4)),
            ] {
                let source = base.checked_powi(d, 256, Nearest).unwrap();
                let exact = base.to_rational().unwrap().pow(n);
                let expected = Float::from_rational(&exact, p, mode);
                for multiple in [1, 2, 117] {
                    assert_eq!(
                        source.checked_pow_ratio(
                            i64::from(n) * multiple,
                            (d * multiple) as u32,
                            p,
                            mode
                        ),
                        Ok(expected.clone())
                    );
                }
            }
            for d in [2, 3, 5, 17, 32, 115, 257, 4096] {
                let base = x(if d % 2 == 0 { 7 } else { -7 }, -1);
                assert_eq!(
                    base.checked_pow_ratio(1, d, p, mode),
                    base.checked_rootn(d, p, mode)
                );
            }
            assert_eq!(
                x(-1, 0).checked_pow_ratio(i64::MIN, 1 << 31, p, mode),
                Ok(x(1, 0))
            );
            assert_eq!(
                x(1, 0).checked_pow_ratio(i64::MAX, u32::MAX, p, mode),
                Ok(x(1, 0))
            );
            assert_eq!(x(-1, 3).checked_pow_ratio(-4, 6, p, mode), Ok(x(1, -2)));
            assert_eq!(
                x(-1, 3).checked_pow_ratio(-3, 6, p, mode),
                Err(Error::Domain)
            );
            assert_eq!(x(2, 0).checked_pow_ratio(0, 0, p, mode), Err(Error::Domain));
            let z = Float::neg_zero(8);
            assert!(
                z.checked_pow_ratio(3, 5, p, mode)
                    .unwrap()
                    .is_sign_negative()
            );
            assert!(
                !z.checked_pow_ratio(2, 3, p, mode)
                    .unwrap()
                    .is_sign_negative()
            );
            assert_eq!(z.checked_pow_ratio(-3, 5, p, mode), Err(Error::Domain));
            assert_eq!(z.checked_pow_ratio(0, 1, p, mode), Ok(x(1, 0)));
        }
    }
}

#[test]
fn rational_powers_at_extreme_scales() {
    assert_eq!(
        x(1, i64::MIN).checked_pow_ratio(-3, 2, 16, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        x(-1, 3).checked_pow_ratio(i64::MIN, 3, 1, Nearest),
        Ok(x(1, i64::MIN))
    );
    assert_eq!(x(-1, 0).powi(i64::MAX, 53, Nearest), x(-1, 0));
    let up = x(1, 0).add(&x(1, -8192), 8193, Nearest);
    assert_eq!(
        up.checked_pow_ratio(1, u32::MAX, 53, TowardPositive),
        Ok(x(1, 0).round(53, Nearest).next_up())
    );
    assert_eq!(
        up.checked_pow_ratio(-1, u32::MAX, 53, TowardNegative),
        Ok(x(1, 0).round(53, Nearest).next_down())
    );
}

#[test]
fn small_dyadic_roots_with_two_guard_bits() {
    for k in 2..=4 {
        let y = x(1, -k);
        for mode in MODES {
            for p in [1, 2, 53, 127, 256, 1024] {
                let a = x(3, 0);
                let result = a.checked_pow_with_limit(&y, p, mode, p + 2).unwrap();
                assert_eq!(result, a.checked_rootn(1 << k, p, mode).unwrap());
            }
        }
    }
}

#[test]
fn rational_roots_close_to_rounding_boundaries() {
    // At 65 bits the ulp at 2^65 is two. Perturb the 65th power
    // of a midpoint or a grid point by just 1/4 (over 4200 bits down).
    let unit = Int::ONE.mul_2k(65);
    for (offset, mode, below, above) in [(1, Nearest, 0, 2), (2, TowardNegative, 2, 4)] {
        let power = (&unit + Int::from(offset)).pow(65).mul_2k(2);
        for (delta, expected) in [(-1, below), (1, above)] {
            let radicand = -(&power + Int::from(delta));
            let x = Float::from_int_exp(&radicand, -2, u64::from(radicand.bit_len()), Nearest);
            let reference = Float::from_int(&(-&unit - Int::from(expected)), 65, Nearest);
            assert_eq!(x.checked_rootn(65, 65, mode), Ok(reference.clone()));
            assert_eq!(x.checked_pow_ratio(2, 130, 65, mode), Ok(reference));
        }
    }
    // Larger degrees can still succeed on the logarithmic path.
    let two = x(1, 1);
    assert_eq!(
        two.checked_rootn(4097, 53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert!(two.checked_pow_ratio(1, 4097, 53, Nearest).is_ok());
}
