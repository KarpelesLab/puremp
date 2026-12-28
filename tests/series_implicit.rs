//! Implicit Taylor solutions from an independently specified partial derivative.
#![cfg(feature = "series")]

use puremp::{Error, Int, ModInt, Rational, Ring, Taylor};

#[test]
fn implicit_catalan_numbers_and_nonzero_centers() {
    for n in [0, 1, 2, 7, 8, 15, 32, 64] {
        let t = Taylor::variable(Rational::ZERO, n);
        let mut orders = Vec::new();
        let y = t
            .solve_implicit(Rational::ONE, |t, y| {
                orders.push(t.order());
                assert_eq!(y.order(), t.order());
                let ty = t * y;
                Ok((y - &y.one() - &ty * y, y.one() - (&ty + &ty)))
            })
            .unwrap();
        assert_eq!(orders.last(), Some(&n));
        assert!(orders.windows(2).all(|pair| pair[0] < pair[1]));
        for (k, c) in y.coefficients().iter().enumerate() {
            let expected = Rational::new(Int::binomial(2 * k as u64, k as u64), Int::from(k + 1));
            assert_eq!(c, &expected);
        }

        let x = Taylor::constant(Rational::from(4), n) + t.clone() - t.pow(2);
        let negative = x
            .solve_implicit(Rational::from(-2), |x, y| Ok((y.pow(2) - x.clone(), y + y)))
            .unwrap();
        assert_eq!(negative, -x.sqrt().unwrap());
    }
}

#[test]
fn modular_implicit_function_needs_only_the_partial_inverse() {
    // In characteristic two, y²+y=t has y=t+t²+t⁴+... and F_y=1.
    let z = ModInt::new(Int::ZERO, Int::from(2));
    let t = Taylor::variable(z.clone(), 130);
    let y = t
        .solve_implicit(z, |t, y| Ok((y.pow(2) + y.clone() - t.clone(), y.one())))
        .unwrap();
    for (k, c) in y.coefficients().iter().enumerate() {
        assert_eq!(!c.is_zero(), k.is_power_of_two());
    }
    let z = ModInt::new(Int::ZERO, Int::from(4));
    let t = Taylor::variable(z.clone(), 10);
    assert_eq!(
        t.solve_implicit(z, |t, y| Ok((y + y - t.clone(), y.one() + y.one()))),
        Err(Error::Domain)
    );
}

#[test]
fn invalid_branches_and_callback_failures() {
    for n in [0, 1, 7] {
        let t = Taylor::variable(Rational::ZERO, n);
        let singular =
            |x: &Taylor<Rational>, y: &Taylor<Rational>| Ok((y.pow(2) - x.clone(), y + y));
        assert_eq!(
            t.solve_implicit(Rational::ZERO, singular),
            Err(Error::Domain)
        );
        assert_eq!(
            t.solve_implicit(Rational::ONE, singular),
            Err(Error::Domain)
        );
        let wrong = Taylor::constant(Rational::ONE, n + 1);
        assert_eq!(
            t.solve_implicit(Rational::ZERO, |x, _| Ok((wrong.zero(), x.one()))),
            Err(Error::Domain)
        );
        assert_eq!(
            t.solve_implicit(Rational::ZERO, |x, _| Ok((x.zero(), wrong.clone()))),
            Err(Error::Domain)
        );
        assert_eq!(
            t.solve_implicit(Rational::ZERO, |_, _| Err(Error::ResourceLimit)),
            Err(Error::ResourceLimit)
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn nonlinear_rounded_equation_and_nonfinite_inputs() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 180;
    let t = Taylor::variable(Float::zero(p), 15);
    // y - x cos(y) = 0 is nonlinear in both arguments.
    let y = t
        .solve_implicit(Float::zero(p), |x, y| {
            let (s, c) = y.sin_cos()?;
            Ok((y - &(x * &c), y.one() + x * &s))
        })
        .unwrap();
    let residual = &y - &(&t * &y.cos().unwrap());
    let tolerance = Float::from_int_exp(&Int::ONE, -155, p, Nearest);
    assert!(residual.coefficients().iter().all(|c| c.abs() < tolerance));

    let bad = Taylor::new(vec![Float::zero(p), Float::infinity(p)]);
    assert_eq!(
        bad.solve_implicit(Float::zero(p), |_, _| panic!()),
        Err(Error::Domain)
    );
    assert_eq!(
        t.solve_implicit(Float::nan(p), |_, _| panic!()),
        Err(Error::Domain)
    );
    assert_eq!(
        t.solve_implicit(Float::zero(p), |x, _| Ok((x.zero(), bad.clone()))),
        Err(Error::Domain)
    );
    assert_eq!(
        t.solve_implicit(Float::zero(p), |x, _| Ok((bad.clone(), x.one()))),
        Err(Error::Domain)
    );
}

#[test]
fn exact_lambert_coefficients_and_substitution() {
    for n in [0, 1, 2, 11, 16, 25] {
        let t = Taylor::variable(Rational::ZERO, n);
        let w = t.lambert_w().unwrap();
        assert!(w.value().is_zero());
        for (k, derivative) in w.derivatives().iter().enumerate().skip(1) {
            assert_eq!(derivative, &Rational::from(-(k as i64)).pow(k as i32 - 1));
        }
        let x = t.clone() - t.pow(2) + t.pow(5);
        let w = x.lambert_w().unwrap();
        assert_eq!(&w * &w.exp().unwrap(), x);
        assert_eq!(t.lambert_wm1(), Err(Error::Domain));
        assert_eq!(t.one().lambert_w(), Err(Error::Domain));
    }
}

#[cfg(feature = "float")]
#[test]
fn both_real_lambert_branches() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 112;
    let t = Taylor::variable(Float::from_f64(-0.25, p, Nearest), 6);
    let principal = t.lambert_w().unwrap();
    let lower = t.lambert_wm1().unwrap();
    assert!(principal.value() > &-t.value().one());
    assert!(lower.value() < &-t.value().one());
    let tolerance = Float::from_int_exp(&Int::ONE, -82, p, Nearest);
    for w in [principal, lower] {
        let residual = &w * &w.exp().unwrap() - t.clone();
        assert!(residual.coefficients().iter().all(|x| x.abs() < tolerance));
        let slope = w.value() / &(t.value() * &(w.value() + &w.value().one()));
        assert!((w.derivative(1).unwrap() - slope).abs() < tolerance);
    }
    for center in [-0.375, -1.] {
        let x = Taylor::variable(Float::from_f64(center, p, Nearest), 2);
        assert_eq!(x.lambert_w(), Err(Error::Domain));
        assert_eq!(x.lambert_wm1(), Err(Error::Domain));
    }
    assert_eq!(t.zero().lambert_wm1(), Err(Error::Domain));
    assert_eq!(t.one().lambert_wm1(), Err(Error::Domain));
}
