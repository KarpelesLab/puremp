//! Branch cuts, directed bounds and cancellation in complex arithmetic.
#![cfg(all(feature = "complex", feature = "float"))]

use puremp::{
    Complex, Error, Float, Int,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up},
};

fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(x, 53, Nearest),
        Float::from_f64(y, 53, Nearest),
    )
}

#[test]
fn signed_axis_and_square_roots() {
    let root = z(-4., -0.).checked_sqrt(17, Nearest).unwrap();
    assert!(root.re.is_zero() && !root.re.is_sign_negative());
    assert_eq!(root.im.to_f64(), -2.);
    assert_eq!(z(-3., 4.).checked_sqrt(8, Up).unwrap(), z(1., 2.));
    let cut = z(-1., -0.).checked_ln(53, Up).unwrap();
    assert!(cut.re.is_zero());
    assert_eq!(cut.im, Float::pi(53, Down).neg());
    let at = z(0., -0.).checked_exp(23, Nearest).unwrap();
    assert_eq!(at.re.to_f64(), 1.);
    assert!(at.im.is_zero() && at.im.is_sign_negative());
}

#[test]
fn near_unit_and_large_hyperbolic_argument() {
    let mut a = z(1., 0.);
    a.im = Float::from_int_exp(&Int::ONE, -10000, 53, Nearest);
    assert_eq!(
        a.checked_ln(80, Nearest).unwrap().re,
        Float::from_int_exp(&Int::ONE, -20001, 80, Nearest)
    );
    let a = z(1., 100.);
    let lo = a.checked_tan(80, Down).unwrap();
    let hi = a.checked_tan(80, Up).unwrap();
    assert!(!lo.re.is_zero());
    assert_eq!(lo.re.next_up(), hi.re);
    assert_eq!(lo.im.next_up(), hi.im);
    let c = a.checked_cot(80, Nearest).unwrap();
    assert!(c.im.is_sign_negative() && !c.re.is_zero());
}

#[test]
fn invalid_and_too_large_arguments() {
    assert_eq!(z(0., 0.).checked_ln(53, Nearest), Err(Error::Domain));
    assert_eq!(z(0., 0.).checked_cot(53, Nearest), Err(Error::Domain));
    assert_eq!(z(1., 1.).checked_exp(0, Nearest), Err(Error::Domain));
    assert_eq!(
        z(f64::INFINITY, 1.).checked_cos(53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        z(1., 1.).checked_tanh(u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    let a = Complex::new(
        Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest),
        Float::zero(1),
    );
    assert_eq!(a.checked_sqrt(53, Nearest), Err(Error::ResourceLimit));
}

#[test]
fn principal_inverses_and_branch_endpoints() {
    let a = z(2., 0.);
    let b = z(2., -0.);
    let up = a.checked_asin(80, Nearest).unwrap();
    assert!(!up.im.is_sign_negative());
    assert_eq!(up.conj(), b.checked_asin(80, Nearest).unwrap());
    assert_eq!(a.checked_acos(80, Nearest).unwrap().im, up.im.neg());
    assert_eq!(
        z(-2., -0.).checked_acosh(80, Nearest).unwrap().im,
        Float::pi(80, Nearest).neg()
    );
    assert_eq!(z(0., 1.).checked_atan(80, Nearest), Err(Error::Domain));
    assert_eq!(z(-1., 0.).checked_atanh(80, Nearest), Err(Error::Domain));
    let tiny = Float::from_int_exp(&Int::ONE, -10000, 80, Nearest);
    let z = Complex::new(a.re, tiny);
    let cos = z.checked_acos(80, Nearest).unwrap();
    assert!(!cos.re.is_zero() && !cos.re.is_sign_negative());
}

#[test]
fn principal_powers_and_exact_breakpoints() {
    assert_eq!(
        z(1., 1.).checked_pow(&z(2., 0.), 80, Nearest).unwrap(),
        z(0., 2.)
    );
    assert_eq!(
        z(1., 1.).checked_pow(&z(-2., 0.), 80, Nearest).unwrap(),
        z(0., -0.5)
    );
    assert_eq!(
        z(-4., -0.).checked_pow(&z(0.5, 0.), 80, Nearest).unwrap(),
        z(0., -2.)
    );
    assert_eq!(
        z(-4., -0.).checked_pow(&z(1.5, 0.), 80, Nearest).unwrap(),
        z(0., 8.)
    );
    assert_eq!(
        z(0., 0.).checked_pow(&z(-1., 0.), 53, Nearest),
        Err(Error::Domain)
    );
    let a = z(0.25, -2.);
    let b = z(-0.125, 0.5);
    let hi = a.checked_pow(&b, 53, Up).unwrap();
    let lo = a.checked_pow(&b, 53, Down).unwrap();
    assert_eq!(lo.re.next_up(), hi.re);
    assert_eq!(lo.im.next_up(), hi.im);
}
