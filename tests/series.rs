//! Checks for truncated arithmetic, differentiation and elementary recurrences.
#![cfg(feature = "series")]

use puremp::{Error, Int, ModInt, Rational, Ring, series::Taylor};

fn r(n: i64) -> Rational {
    Rational::from(n)
}

#[test]
fn coefficients_and_derivatives() {
    assert_eq!(Taylor::<Rational>::try_new(vec![]), None);
    let c = Taylor::variable(r(5), 0);
    assert_eq!(c.value(), &r(5));
    assert_eq!(c.derivative(1), None);
    assert_eq!(c.differentiate(), None);
    let x = Taylor::variable(r(2), 6);
    let y = x.pow(4);
    assert_eq!(y.order(), 6);
    assert_eq!(y.coefficients(), [16, 32, 24, 8, 1, 0, 0].map(r));
    assert_eq!(y.derivatives(), [16, 32, 48, 48, 24, 0, 0].map(r));
    assert_eq!(y.coefficient(7), None);
    assert_eq!(y.eval(&r(1)), r(81));
    let dy = y.differentiate().unwrap();
    assert_eq!(dy.order(), 5);
    assert_eq!(dy.antiderivative(r(16)).unwrap(), y);
    assert_eq!(x.pow(0), x.one());
    assert_eq!(-x.clone() + x.clone(), x.zero());
}

#[test]
fn quotient_and_composition() {
    let t = Taylor::variable(r(0), 8);
    let base = &t.one() - &t;
    let geom = base.checked_recip().unwrap();
    assert_eq!(geom, Taylor::new(vec![r(1); 9]));
    assert_eq!(&t.one() / &base, geom);
    assert_eq!(&geom * &base, t.one());
    let evens = geom.compose(&t.pow(2)).unwrap();
    assert_eq!(evens.coefficients(), [1, 0, 1, 0, 1, 0, 1, 0, 1].map(r));
    assert_eq!(t.checked_recip(), Err(Error::DivisionByZero));
    assert_eq!(
        t.checked_div(&Taylor::constant(r(1), 9)),
        Err(Error::Domain)
    );
    assert_eq!(geom.compose(&base), Err(Error::Domain));
    assert_eq!(geom.compose(&Taylor::variable(r(0), 7)), Err(Error::Domain));
}

#[test]
fn exact_elementary_identities() {
    let t = Taylor::variable(r(0), 14);
    let e = t.exp().unwrap();
    assert_eq!(e.derivatives(), vec![r(1); 15]);
    assert_eq!(e.ln().unwrap(), t);
    let f = t.one() + t.clone() + t.pow(2);
    assert_eq!(f.ln().unwrap().exp().unwrap(), f);
    let g = Taylor::constant(r(9), 14) - t.pow(3);
    assert_eq!(g.sqrt().unwrap().pow(2), g);
    assert_eq!(f.sqrt().unwrap().pow(2), f);
    let (s, c) = t.sin_cos().unwrap();
    assert_eq!(s.derivative(11), Some(r(-1)));
    assert_eq!(c.derivative(12), Some(r(1)));
    assert_eq!(s.pow(2) + c.pow(2), t.one());
    assert_eq!(s.compose(&t.pow(2)).unwrap(), t.pow(2).sin().unwrap());
    assert_eq!(c.compose(&s).unwrap(), s.cos().unwrap());
    assert_eq!(t.ln(), Err(Error::Domain));
    assert_eq!(t.sqrt(), Err(Error::Domain));
    assert_eq!(Taylor::variable(r(2), 2).sqrt(), Err(Error::Domain));
    assert_eq!(f.exp(), Err(Error::Domain));
    assert_eq!(f.sin_cos(), Err(Error::Domain));
    assert_eq!(
        Taylor::constant(r(1), 0).ln().unwrap(),
        Taylor::constant(r(0), 0)
    );
}

#[test]
fn characteristic_five() {
    let z = ModInt::new(Int::ZERO, Int::from(5));
    let t = Taylor::variable(z.clone(), 5);
    assert!(t.pow(5).differentiate().unwrap().is_zero());
    assert_eq!(t.antiderivative(z), Err(Error::Domain));
}

#[cfg(feature = "float")]
#[test]
fn floating_point_at_nonzero_center() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 144;
    let a = Float::from_int(&Int::ONE, p, Nearest);
    let tol = Float::from_int_exp(&Int::ONE, -116, p, Nearest);
    let x = Taylor::variable(a.clone(), 12);
    let e = a.exp(p, Nearest);
    for value in x.exp().unwrap().derivatives() {
        assert!((&value - &e).abs() < tol);
    }
    let around_two = x.clone() + x.one();
    let identity = around_two.ln().unwrap().exp().unwrap() - around_two.clone();
    let square = around_two.sqrt().unwrap().pow(2) - around_two;
    let (s, c) = x.sin_cos().unwrap();
    let trig = s.pow(2) + c.pow(2) - x.one();
    for y in [identity, square, trig] {
        for v in y.coefficients() {
            assert!(v.abs() < tol);
        }
    }
    assert_eq!(Taylor::variable(Float::nan(p), 2).exp(), Err(Error::Domain));
    assert_eq!(Taylor::variable(a.neg(), 2).ln(), Err(Error::Domain));
    assert_eq!(Taylor::variable(a.neg(), 2).sqrt(), Err(Error::Domain));
    let huge = Taylor::variable(Float::from_int_exp(&Int::ONE, 5000, p, Nearest), 2);
    assert_eq!(huge.exp(), Err(Error::Overflow));
    assert_eq!(huge.sin_cos(), Err(Error::ResourceLimit));
}
