//! Algebraic identities and validation of exact symbolic expressions.
#![cfg(feature = "symbolic")]

use puremp::{Error, Expr, MultiPoly, Rational};

#[test]
fn cancellation_and_exact_division() {
    let x = Expr::variable("x");
    let y = Expr::variable("y");
    let f = (&x + &y) * (&x - &y);
    assert_eq!(f.to_string(), "x^2 - y^2");
    assert_eq!(f.div_exact(&(&x - &y)), Ok(&x + &y));
    assert_eq!(x.div_exact(&y), Err(Error::Domain));
    assert_eq!(x.div_exact(&Expr::from(0)), Err(Error::DivisionByZero));
    assert_eq!(&f - &f, Expr::from(0));
    let z = &x - &x;
    assert_eq!(z.pow(0).eval(&[]), Ok(Rational::ONE));
    assert_eq!(f.derivative("y").to_string(), "-2*y");
    assert_eq!(f.derivative("y").derivative("y"), Expr::from(-2));
    assert_eq!(f.derivative("z"), Expr::from(0));
}

#[test]
fn variable_order_and_substitution() {
    let x = Expr::variable("x");
    let z = Expr::variable("z");
    let a = Expr::variable("a");
    let f = (&x + &z).pow(3);
    let g = &a - &z;
    assert_eq!(f.substitute("x", &g), a.pow(3));
    assert_eq!(
        f.substitute("z", &(&a + &z)).derivative("x"),
        Expr::from(3) * (&x + &(&z + &a)).pow(2)
    );
    let v = Expr::from_polynomial(
        vec!["z".into(), "a".into()],
        MultiPoly::new(2, [([1, 2], Rational::from(3))]),
    )
    .unwrap();
    assert_eq!(v.to_string(), "3*a^2*z");
    assert_eq!(
        v.eval(&[("z", 3.into()), ("a", 2.into())]),
        Ok(Rational::from(36))
    );
    assert_eq!(v.eval(&[("z", 3.into())]), Err(Error::Domain));
    assert_eq!(
        x.eval(&[("x", 3.into()), ("x", 4.into())]),
        Err(Error::Domain)
    );
    let h = Expr::from("1/3".parse::<Rational>().unwrap()) * x.pow(3);
    assert_eq!(h.derivative("x"), x.pow(2));
    assert_eq!(h.to_string(), "1/3*x^3");
}

#[test]
fn invalid_names() {
    for s in ["", "a*", "9z", "a + b"] {
        assert_eq!(Expr::try_variable(s), Err(Error::Parse));
    }
    assert_eq!(
        Expr::from_polynomial(vec!["x".into(), "x".into()], MultiPoly::zero(2)),
        Err(Error::Domain)
    );
    assert_eq!(
        Expr::from_polynomial(vec![], MultiPoly::variable(1, 0, &Rational::ONE)),
        Err(Error::Domain)
    );
}
