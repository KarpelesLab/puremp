//! Real rational powers of truncated Taylor series.
#![cfg(feature = "series")]

use puremp::{Error, Int, Rational, Ring, Taylor};

fn q(s: &str) -> Rational {
    s.parse().unwrap()
}

#[test]
fn signed_exact_powers_and_reduced_exponents() {
    for order in [0, 1, 2, 11, 24] {
        let t = Taylor::variable(Rational::ZERO, order);
        let x = Taylor::constant(q("-8/27"), order) + t.clone() - t.pow(3);
        let y = x.cbrt().unwrap();
        assert_eq!(y.value(), &q("-2/3"));
        assert_eq!(y.pow(3), x);
        assert_eq!(x.pow_ratio(2, 6).unwrap(), y);
        assert_eq!(
            x.pow_ratio(-4, 6).unwrap(),
            y.pow(2).checked_recip().unwrap()
        );
        assert_eq!(
            x.pow_ratio(-2, 1).unwrap(),
            x.pow(2).checked_recip().unwrap()
        );
        assert_eq!(x.pow_ratio(12, 4).unwrap(), x.pow(3));
        let z = Taylor::constant(q("81/16"), order) + t;
        assert_eq!(z.pow_ratio(3, 4).unwrap().pow(4), z.pow(3));
        assert_eq!(z.rootn(4).unwrap(), z.sqrt().unwrap().sqrt().unwrap());
    }
}

#[test]
fn exact_binomial_coefficients_and_large_exponents() {
    let x = Taylor::variable(Rational::ONE, 20);
    for (p, d) in [(-7, 5), (11, 3), (i32::MIN, 1 << 31), (i32::MIN, u32::MAX)] {
        let y = x.pow_ratio(p, d).unwrap();
        let exponent = Rational::new(Int::from(p), Int::from(d));
        let mut expected = Rational::ONE;
        for (i, c) in y.coefficients().iter().enumerate() {
            assert_eq!(c, &expected);
            expected =
                expected * (&exponent - &Rational::from(i as i64)) / Rational::from(i as i64 + 1);
        }
    }
    let two = Taylor::variable(q("2"), 1);
    assert_eq!(two.rootn(u32::MAX), Err(Error::Domain));
    assert_eq!(two.pow_ratio(i32::MIN, 1), Err(Error::ResourceLimit));
}

#[test]
fn zero_and_nonrepresentable_centers() {
    let t = Taylor::variable(Rational::ZERO, 6);
    assert_eq!(t.rootn(1).unwrap(), t);
    assert_eq!(t.pow_ratio(0, 9).unwrap(), t.one());
    assert_eq!(t.pow_ratio(6, 2).unwrap(), t.pow(3));
    assert_eq!(t.pow_ratio(i32::MAX, 1).unwrap(), t.zero());
    assert_eq!(t.pow_ratio(-2, 2), Err(Error::DivisionByZero));
    assert_eq!(t.pow_ratio(-1, 3), Err(Error::Domain));
    assert_eq!(t.pow(3).cbrt(), Err(Error::Domain));
    assert_eq!(t.pow_ratio(0, 0), Err(Error::Domain));
    assert_eq!(t.one().rootn(0), Err(Error::Domain));
    for bad in ["8/9", "7/27", "-2", "0"] {
        assert_eq!(Taylor::constant(q(bad), 0).cbrt(), Err(Error::Domain));
    }
    let neg = Taylor::variable(q("-16"), 6);
    assert_eq!(neg.rootn(4), Err(Error::Domain));
    assert_eq!(neg.pow_ratio(6, 4), Err(Error::Domain));
}

#[cfg(feature = "float")]
#[test]
fn real_powers_and_low_precision_constants() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 176;
    let x = Taylor::variable(Float::from_f64(-1.25, p, Nearest), 12);
    let y = x.pow_ratio(-5, 3).unwrap();
    assert!(y.value().is_sign_negative());
    let tolerance = Float::from_int_exp(&Int::ONE, -144, p, Nearest);
    let error = y.pow(3) * x.pow(5) - x.one();
    assert!(error.coefficients().iter().all(|v| v.abs() < tolerance));
    assert_eq!(x.rootn(2), Err(Error::Domain));
    assert_eq!(x.cbrt().unwrap().value(), &x.value().cbrt(p, Nearest));
    // Compare the rounded constant with the single correctly rounded
    // root of an exact integer power. Rounding the root first can differ.
    for prec in 3..=15 {
        for n in [-5, -3, 2, 7] {
            let base = Float::from_int(&Int::from(n), prec, Nearest);
            for (a, b) in [(2, 3), (4, 5), (7, 3)] {
                let exact = Float::from_int(&Int::from(n).pow(a as u64), 64, Nearest);
                let expected = exact.rootn(b, prec, Nearest);
                let y = Taylor::constant(base.clone(), 0).pow_ratio(a, b).unwrap();
                assert_eq!(y.value(), &expected);
                assert_eq!(y.value().precision(), prec);
            }
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn nonfinite_and_resource_errors() {
    use puremp::{Float, RoundingMode::Nearest};
    let x = Float::from_f64(3., 80, Nearest);
    let bad = Taylor::new(vec![x.clone(), Float::infinity(80)]);
    assert_eq!(bad.cbrt(), Err(Error::Domain));
    assert_eq!(
        Taylor::constant(Float::nan(80), 1).pow_ratio(7, 3),
        Err(Error::Domain)
    );
    assert_eq!(
        Taylor::constant(x, 1).rootn(4097),
        Err(Error::ResourceLimit)
    );
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX / 2, 80, Nearest);
    assert_eq!(
        Taylor::constant(huge, 0).pow_ratio(7, 3),
        Err(Error::Overflow)
    );
}

#[cfg(feature = "float")]
#[test]
fn wide_scales_cancel_before_rounding_power_coefficients() {
    use puremp::{Float, RoundingMode::Nearest};
    let one = Float::from_int(&Int::ONE, 53, Nearest);
    let huge = Float::from_int_exp(&Int::ONE.mul_2k(52), i64::MAX, 53, Nearest);
    let top = i128::from(i64::MAX) + 52;
    for (n, d) in [(1, 3), (2, 3), (2, 4097)] {
        // q*x0 overflows although both y0 and y1 = n*y0/(q*x0) fit.
        let y = Taylor::variable(huge.clone(), 1).pow_ratio(n, d).unwrap();
        let center = huge
            .checked_pow_ratio(i64::from(n), d, 53, Nearest)
            .unwrap();
        let slope = center
            .mul(&Float::from_int(&Int::from(n), 53, Nearest), 53, Nearest)
            .div(&Float::from_int(&Int::from(d), 53, Nearest), 53, Nearest)
            .checked_ldexp(-top)
            .unwrap();
        assert_eq!(y.coefficients(), &[center, slope]);
    }
    // Every nonzero coefficient of (2^k * x)^(n/d) carries scale 2^(k*n/d).
    // Products can be far outside the output exponent range in either direction.
    let x = Taylor::new(vec![
        one.clone(),
        one.clone(),
        one.neg(),
        one.clone(),
        one.neg(),
    ]);
    for k in [
        top.div_euclid(6) * 6,
        (i128::from(i64::MIN) + 58).div_euclid(6) * 6,
    ] {
        let input = Taylor::new(x.coefficients().iter().map(|a| a.ldexp(k)).collect());
        for (n, d) in [(1, 2), (1, 3), (2, 3), (-2, 3)] {
            let expected = x.pow_ratio(n, d).unwrap();
            let y = input.pow_ratio(n, d).unwrap();
            for (a, b) in y.coefficients().iter().zip(expected.coefficients()) {
                assert_eq!(*a, b.ldexp(k / i128::from(d) * i128::from(n)));
            }
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn exponent_gaps_and_unrepresentable_power_coefficients() {
    use puremp::{Float, RoundingMode::Nearest};
    let one = Float::from_int(&Int::ONE, 53, Nearest);
    let huge = Float::from_int_exp(&Int::ONE.mul_2k(52), i64::MAX, 53, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE.mul_2k(53), i64::MIN, 53, Nearest);
    // The square of the slope is too small to represent and cannot
    // affect the rounding of the quadratic coefficient.
    let x = Taylor::new(vec![one.clone(), tiny.clone(), huge.clone()]);
    let y = x.sqrt().unwrap();
    assert_eq!(y.coefficients(), &[one, tiny.ldexp(-1), huge.ldexp(-1)]);
    for (a, b) in [(&huge, &tiny), (&tiny, &huge)] {
        let x = Taylor::new(vec![a.clone(), b.clone()]);
        assert_eq!(x.pow_ratio(2, 3), Err(Error::Overflow));
        assert_eq!(x.rootn(2), Err(Error::Overflow));
    }
    let z = Float::zero(53);
    let x = Taylor::new(vec![z.clone(), huge.clone(), z.clone()]);
    assert_eq!(x.pow_ratio(2, 1), Err(Error::Overflow));
    let t = Taylor::new(vec![z.clone(), z.clone(), huge, z.clone()]);
    assert_eq!(t.pow_ratio(2, 1), Ok(t.zero()));

    // A zero center still uses repeated squaring, including the
    // component precisions of the original truncated products.
    let mut c = vec![z; 13];
    for (i, a) in c.iter_mut().enumerate().take(4).skip(1) {
        *a = Float::from_f64(0.1 * i as f64, 11 * i as u64, Nearest);
    }
    let t = Taylor::new(c);
    for n in [2, 3, 5, 6] {
        let y = t.pow_ratio(n, 1).unwrap();
        let reference = t.pow(n as u64);
        assert_eq!(y, reference);
        for (a, b) in y.coefficients().iter().zip(reference.coefficients()) {
            assert_eq!(a.precision(), b.precision());
        }
    }
}
