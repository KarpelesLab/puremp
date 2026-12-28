//! Analytic Taylor expansions and inverse identities.
#![cfg(feature = "series")]

use puremp::{Error, Rational, Ring, Taylor};

fn q(s: &str) -> Rational {
    s.parse().unwrap()
}

#[test]
fn odd_maclaurin_coefficients() {
    let t = Taylor::variable(Rational::ZERO, 15);
    for (value, fifth, seventh) in [
        (t.tan().unwrap(), "2/15", "17/315"),
        (t.tanh().unwrap(), "2/15", "-17/315"),
        (t.atan().unwrap(), "1/5", "-1/7"),
        (t.atanh().unwrap(), "1/5", "1/7"),
        (t.asin().unwrap(), "3/40", "5/112"),
        (t.asinh().unwrap(), "3/40", "-5/112"),
    ] {
        assert_eq!(value.order(), 15);
        assert_eq!(value.coefficient(1), Some(&Rational::ONE));
        assert_eq!(value.coefficient(5), Some(&q(fifth)));
        assert_eq!(value.coefficient(7), Some(&q(seventh)));
        assert!(
            value
                .coefficients()
                .iter()
                .step_by(2)
                .all(Rational::is_zero)
        );
    }
}

#[test]
fn nonlinear_inputs_and_inverse_identities() {
    let t = Taylor::variable(Rational::ZERO, 14);
    let x = &t + &t.pow(2) - t.pow(5);
    let (s, c) = x.sinh_cosh().unwrap();
    assert_eq!(s, x.sinh().unwrap());
    assert_eq!(c, x.cosh().unwrap());
    assert_eq!(&s + &c, x.exp().unwrap());
    assert_eq!(c.pow(2) - s.pow(2), t.one());
    assert_eq!(s.checked_div(&c).unwrap(), x.tanh().unwrap());
    assert_eq!(s.asinh().unwrap(), x);
    assert_eq!(x.atanh().unwrap().tanh().unwrap(), x);
    assert_eq!(x.tan().unwrap().atan().unwrap(), x);
    assert_eq!(x.asin().unwrap().sin().unwrap(), x);
    assert_eq!(t.atan().unwrap(), t.tan().unwrap().revert().unwrap());
}

#[test]
fn zero_order_and_rational_domains() {
    let z = Taylor::constant(Rational::ZERO, 0);
    assert_eq!(z.sinh_cosh().unwrap(), (z.clone(), z.one()));
    for f in [z.tan(), z.tanh(), z.atan(), z.atanh(), z.asin(), z.asinh()] {
        assert_eq!(f.as_ref(), Ok(&z));
    }
    assert_eq!(z.acos(), Err(Error::Domain));
    assert_eq!(z.acosh(), Err(Error::Domain));
    let h = Taylor::variable(q("1/2"), 8);
    for f in [
        h.tan(),
        h.sinh(),
        h.cosh(),
        h.tanh(),
        h.asin(),
        h.atan(),
        h.asinh(),
        h.atanh(),
    ] {
        assert_eq!(f, Err(Error::Domain));
    }
}

#[test]
fn exact_sparse_and_dense_square_root_recurrences() {
    use puremp::Int;
    // sqrt(1-4t) = 1 - 2t C(t), where C generates Catalan numbers.
    let t = Taylor::variable(Rational::ZERO, 128);
    let f = t.one() - Taylor::constant(q("4"), 128) * t;
    let root = f.sqrt().unwrap();
    for n in 1u64..=128 {
        let expected = Rational::new(-Int::binomial(2 * n - 2, n - 1).mul_u64(2), Int::from(n));
        assert_eq!(root.coefficient(n as usize), Some(&expected));
    }
    // Exercise both sides of the density cutoff, including large gaps
    // and a nonunit expansion value.
    for order in [0, 7, 8, 15, 16, 23, 24, 31, 32, 48] {
        let mut coefficients = vec![Rational::ZERO; order + 1];
        coefficients[0] = q("9/16");
        for (i, c) in [(3, "2/3"), (6, "-5"), (12, "1/7"), (25, "-3")] {
            if i <= order {
                coefficients[i] = q(c);
            }
        }
        let series = Taylor::new(coefficients);
        let root = series.sqrt().unwrap();
        assert_eq!(root.value(), &q("3/4"));
        assert_eq!(root.pow(2), series);
    }
}

#[cfg(feature = "float")]
#[test]
fn real_branches_at_nonzero_centers() {
    use puremp::{Float, Int, RoundingMode::Nearest};
    let p = 192;
    let t = Taylor::variable(Float::from_f64(0.25, p, Nearest), 10);
    let one = t.one();
    let y = &t + &one;
    let tolerance = Float::from_int_exp(&Int::ONE, -142, p, Nearest);
    for error in [
        t.asin().unwrap().sin().unwrap() - t.clone(),
        t.acos().unwrap().cos().unwrap() - t.clone(),
        t.atan().unwrap().tan().unwrap() - t.clone(),
        t.asinh().unwrap().sinh().unwrap() - t.clone(),
        y.acosh().unwrap().cosh().unwrap() - y,
        t.atanh().unwrap().tanh().unwrap() - t.clone(),
        t.sinh().unwrap() + t.cosh().unwrap() - t.exp().unwrap(),
    ] {
        assert!(error.coefficients().iter().all(|x| x.abs() < tolerance));
    }
    for x in [one.clone(), -one, Taylor::variable(Float::nan(p), 5)] {
        assert_eq!(x.asin(), Err(Error::Domain));
        assert_eq!(x.acos(), Err(Error::Domain));
        assert_eq!(x.atanh(), Err(Error::Domain));
        assert_eq!(x.acosh(), Err(Error::Domain));
    }
}

#[cfg(feature = "float")]
#[test]
fn derivatives_near_saturation_and_singularities() {
    use puremp::{Float, Int, RoundingMode::Nearest};
    let p = 128;
    let one = Float::from_int(&Int::ONE, p, Nearest);
    let tolerance = Float::from_int_exp(&Int::ONE, -115, p, Nearest);
    let large = Taylor::variable(Float::from_f64(100., p, Nearest), 2);
    let h = large.tanh().unwrap();
    assert_eq!(h.value(), &one);
    // The relative correction to 4 exp(-200) is below 2^-280.
    let expected = Float::from_f64(-200., p, Nearest).exp(p, Nearest).ldexp(2);
    let relative = h.derivative(1).unwrap() / expected - one.clone();
    assert!(relative.abs() < tolerance);

    let x = &one - Float::from_int_exp(&Int::ONE, -100, p, Nearest);
    let first = Taylor::variable(x.clone(), 1)
        .asin()
        .unwrap()
        .derivative(1)
        .unwrap();
    let root = (&one - x.mul(&x, 256, Nearest)).sqrt(256, Nearest);
    assert!((first * root - one).abs() < tolerance);
}
