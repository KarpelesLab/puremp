//! Arithmetic on reduced fractions, checked against unreduced integer formulas.
#![cfg(feature = "rational")]

use puremp::{Error, Int, Rational};

#[test]
fn powers_and_reciprocals_remain_canonical() {
    let wide = Int::ONE.mul_2k(257).add(&Int::from(3));
    for x in [
        Rational::ZERO,
        Rational::MINUS_ONE,
        Rational::from(-12),
        Rational::new(Int::from(-7), Int::from(11)),
        Rational::new(wide.neg(), Int::from(3)),
        Rational::new(wide.clone(), wide.add(&Int::ONE)),
    ] {
        let (n, d) = (x.numerator(), x.denominator());
        assert_eq!(x.square(), Rational::new(n.square(), d.square()));
        assert_eq!(x.mul(&x), x.square());
        assert_eq!(-x.clone(), x.neg());
        for e in [0, 1, 2, 3, 10] {
            let a = n.pow(e);
            let b = d.pow(e);
            assert_eq!(x.pow(e as i32), Rational::new(a.clone(), b.clone()));
            if e > 0 {
                assert_eq!(
                    x.checked_pow(-(e as i32)),
                    Rational::checked_new(b, a).ok_or(Error::DivisionByZero)
                );
            }
        }
        assert_eq!(x.checked_recip(), x.checked_pow(-1));
    }
    assert_eq!(Rational::MINUS_ONE.pow(i32::MIN), Rational::ONE);
}

#[test]
fn shared_and_coprime_denominators() {
    let g = Int::ONE.mul_2k(384).sub(&Int::ONE);
    let a = Rational::new(Int::from(-8), g.clone());
    let b = Rational::new(Int::from(2), g.clone());
    let c = Rational::new(g.add(&Int::ONE), g.mul(&Int::from(11)));
    let d = Rational::new(g.clone(), g.add(&Int::from(2)));
    let values = [
        a.clone(),
        a.neg(),
        b,
        c,
        d,
        Rational::from(-3),
        Rational::ZERO,
    ];
    for x in &values {
        for y in &values {
            let (a, b, c, d) = (
                x.numerator(),
                x.denominator(),
                y.numerator(),
                y.denominator(),
            );
            let (ad, bc) = (a.mul(d), b.mul(c));
            assert_eq!(x.cmp(y), ad.cmp(&bc));
            assert_eq!(x.add(y), Rational::new(ad.add(&bc), b.mul(d)));
            assert_eq!(x.sub(y), Rational::new(ad.sub(&bc), b.mul(d)));
            assert_eq!(x.mul(y), Rational::new(a.mul(c), b.mul(d)));
            assert_eq!(
                x.checked_div(y),
                Rational::checked_new(ad, bc).ok_or(Error::DivisionByZero)
            );
        }
    }
}
