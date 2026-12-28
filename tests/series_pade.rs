//! Exact and rounded Padé approximants.
#![cfg(feature = "series")]

use puremp::{Error, Int, ModInt, Rational, Ring, Taylor};

fn q(s: &str) -> Rational {
    s.parse().unwrap()
}

#[test]
fn exponential_and_logarithm() {
    let t = Taylor::variable(Rational::ZERO, 16);
    let exp = t.exp().unwrap();
    let ratio = exp.pade(2, 2).unwrap();
    assert_eq!(ratio.numerator(), ["1", "1/2", "1/12"].map(q));
    assert_eq!(ratio.denominator(), ["1", "-1/2", "1/12"].map(q));
    assert_eq!(ratio.checked_eval(&q("1")).unwrap(), q("19/7"));
    assert_eq!(ratio.checked_eval(&q("-1")).unwrap(), q("7/19"));
    let log = (&t.one() + &t).ln().unwrap();
    let ratio = log.pade(2, 2).unwrap();
    assert_eq!(ratio.numerator(), ["0", "1", "1/2"].map(q));
    assert_eq!(ratio.denominator(), ["1", "1", "1/6"].map(q));
    for degree in 0..=10 {
        for m in 0..=degree {
            let ratio = exp.pade(m, degree - m).unwrap();
            assert!(ratio.numerator().len() <= m + 1);
            assert!(ratio.denominator().len() <= degree - m + 1);
            assert_eq!(ratio.denominator()[0], Rational::ONE);
            assert_eq!(
                ratio.to_taylor(degree).unwrap().coefficients(),
                &exp.coefficients()[..=degree]
            );
        }
    }
}

#[test]
fn lower_degree_exact_fits_and_poles() {
    let t = Taylor::variable(Rational::ZERO, 12);
    let f = (&t.one() - &t).checked_recip().unwrap();
    let ratio = f.pade(4, 3).unwrap();
    assert_eq!(ratio.numerator(), [Rational::ONE]);
    assert_eq!(ratio.denominator(), [q("1"), q("-1")]);
    assert_eq!(ratio.to_taylor(12).unwrap(), f);
    assert_eq!(ratio.checked_eval(&q("1")), Err(Error::DivisionByZero));
    assert_eq!(ratio.checked_eval(&q("1/2")), Ok(q("2")));
    assert_eq!(ratio.to_taylor(usize::MAX), Err(Error::ResourceLimit));

    let z = t.zero().pade(3, 2).unwrap();
    assert_eq!(z.numerator(), [Rational::ZERO]);
    assert_eq!(z.denominator(), [Rational::ONE]);
    assert_eq!(z.to_taylor(0).unwrap().value(), &Rational::ZERO);
    let polynomial = &t + &t.pow(2);
    let ratio = polynomial.pade(4, 4).unwrap();
    assert_eq!(ratio.numerator(), [q("0"), q("1"), q("1")]);
    assert_eq!(ratio.denominator(), [Rational::ONE]);
    assert_eq!(ratio.to_taylor(15).unwrap().order(), 15);
}

#[test]
fn domain_errors_and_finite_characteristic() {
    let t = Taylor::variable(Rational::ZERO, 3);
    assert_eq!(t.pade(0, 1), Err(Error::Domain));
    assert_eq!(t.pow(2).pade(1, 2), Err(Error::Domain));
    assert_eq!(t.pade(2, 2), Err(Error::Domain));
    assert_eq!(t.pade(usize::MAX, 1), Err(Error::Domain));
    assert_eq!(t.pade(1, usize::MAX), Err(Error::Domain));
    let t = Taylor::variable(ModInt::new(Int::ZERO, Int::from(5)), 8);
    let f = (&t.one() + &t)
        .checked_div(&(&t.one() - &t.pow(2) + t.pow(3)))
        .unwrap();
    assert_eq!(f.pade(2, 4).unwrap().to_taylor(8).unwrap(), f);
}

#[test]
fn all_small_binary_series_match_exhaustive_denominator_search() {
    // Every polynomial of degree at most four over F₂. Enumerate the
    // possible normalized denominators and test Q*f above degree m.
    for bits in 0u32..32 {
        let f = Taylor::new(
            (0..5)
                .map(|i| ModInt::new(Int::from((bits >> i) & 1), Int::from(2)))
                .collect(),
        );
        for m in 0..=4 {
            let n = 4 - m;
            let exists = (0..1u32 << n).any(|q| {
                let mut p = bits;
                for i in 0..n {
                    if q & (1 << i) != 0 {
                        p ^= bits << (i + 1);
                    }
                }
                (p & 31) >> (m + 1) == 0
            });
            let ratio = f.pade(m, n);
            assert_eq!(ratio.is_ok(), exists, "bits={bits}, m={m}");
            if let Ok(ratio) = ratio {
                assert_eq!(ratio.to_taylor(4).unwrap(), f);
            }
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn rounded_coefficients() {
    use puremp::{Float, RoundingMode::Nearest};
    let t = Taylor::variable(Float::zero(192), 12);
    let f = t.exp().unwrap();
    let p = f.pade(6, 6).unwrap();
    let tolerance = Float::from_int_exp(&Int::ONE, -145, 192, Nearest);
    for c in (p.to_taylor(12).unwrap() - f).coefficients() {
        assert!(c.abs() < tolerance);
    }
    assert_eq!(p.checked_eval(&Float::nan(192)), Err(Error::Domain));
    let bad = Taylor::new(vec![Float::zero(64), Float::infinity(64)]);
    assert_eq!(bad.pade(1, 0), Err(Error::Domain));
    assert!(bad.pade(0, 0).is_ok());
}
