//! Exact and rounded forward derivatives.
#![cfg(feature = "rational")]
use puremp::{Dual, Rational, Ring};

#[test]
fn quotient_and_directional_seed() {
    let x = Dual::new(Rational::from(2), Rational::from(-3));
    let y = x.clone() / (x.clone() + x.one());
    assert_eq!(y.value, "2/3".parse().unwrap());
    assert_eq!(y.derivative, "-1/3".parse().unwrap());
    assert!(x.zero().is_zero());
    assert_eq!(x.pow(0), x.one());
    let nested = Dual::variable(Dual::variable(Rational::from(2))).pow(4);
    assert_eq!(nested.derivative.derivative, Rational::from(48));
}

#[cfg(feature = "float")]
#[test]
fn elementary_chain_rule() {
    use puremp::{Float, RoundingMode::Nearest};
    let x = Dual::variable(Float::from_f64(0.25, 192, Nearest));
    // The first-order method must remain unambiguous with nested duals.
    assert_eq!(Dual::sin(&x), x.sin());
    let f = x.sin().pow(2) + x.cos().pow(2);
    assert!(f.derivative.to_f64().abs() < 1e-55);
    let g = x.ln().exp().sqrt();
    assert_eq!(g.value.to_f64(), 0.5);
    assert_eq!(g.derivative.to_f64(), 1.0);
    assert_eq!(x.tan().derivative.to_f64(), 1.0 + 0.25f64.tan().powi(2));
}
