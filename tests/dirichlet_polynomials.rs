//! Finite Dirichlet polynomials, exact cancellation and independent real and complex references.
#![cfg(feature = "lfunctions")]
use RoundingMode::*;
use puremp::{Complex, Error, Float, Int, Rational, RoundingMode, lfunctions::DirichletSeries};
const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
];
type C = Complex<Float>;
fn z(x: f64, y: f64) -> C {
    C::new(
        Float::from_f64(x, 53, Nearest),
        Float::from_f64(y, 53, Nearest),
    )
}
fn sample(n: usize) -> DirichletSeries {
    DirichletSeries::new(
        (1..=n)
            .map(|n| Int::from(((n * 71) % 23) as i32 - 11))
            .collect(),
    )
    .unwrap()
}

#[test]
fn exact_partial_sums() {
    for n in [0, 1, 2, 8, 33, 97] {
        let a = sample(n);
        for k in -8..=8 {
            let mut expected = Rational::ZERO;
            for (i, c) in a.coefficients().iter().enumerate() {
                expected.addmul(
                    &Rational::from(c.clone()),
                    &Rational::from(Int::from(i + 1)).pow(-k),
                );
            }
            assert_eq!(a.partial_sum_at_integer(k), Ok(expected.clone()));
            for m in MODES {
                let s = z(k as f64, 0.);
                assert_eq!(
                    a.checked_partial_sum(&s.re, 77, m),
                    Ok(Float::from_rational(&expected, 77, m))
                );
            }
        }
    }
}

#[test]
fn cancellation_and_rounding_boundaries() {
    for (i, j, x, y, s) in [
        (3, 9, 1, -3, 1.),
        (2, 8, 1, -2, 0.5),
        (2, 8, 2, -1, -0.5),
        (3, 48, 1, -2, 0.25),
        (5, 80, 8, -1, -0.75),
        (3, 768, 1, -2, 0.125),
    ] {
        let mut c = vec![Int::ZERO; j];
        c[i - 1] = Int::from(x);
        c[j - 1] = Int::from(y);
        for x in [0, 1, 17, -17] {
            c[0] = Int::from(x);
            let a = DirichletSeries::new(c.clone()).unwrap();
            for m in MODES {
                let value = a.checked_partial_sum(&z(s, 0.).re, 4, m).unwrap();
                assert_eq!(value, Float::from_f64(x as f64, 4, m), "s={s} m={m:?}");
            }
        }
    }
}

#[test]
fn complex_and_real_references() {
    // mpmath 1.4.1 at 105 decimal digits. Directly sum 250 terms.
    let a = sample(250);
    let refs = [
        (
            1.25,
            0.75,
            "-12.6159736117280588798497980620693080988427289992259008041005696652485056817054",
            "1.67361270095437425628263095795411498580735952530381101809587074945301627858988",
        ),
        (
            -1.25,
            1.5,
            "-1908.6778430406396694008087701063408673840925323611627508758840630412216772955",
            "-3721.49262183657092806412968473583894218496953494103884174574767304332330301479",
        ),
        (
            0.0,
            5.0,
            "-27.7326374305101647243423932674252828033131540801965792359900350835161070440496",
            "19.7202233505391003975611415887174902537108099064460609292525784508063363053808",
        ),
        (
            0.5,
            0.0,
            "-13.0300090508093569464119746957820726581938436550646271255280062943613543297802",
            "0.0",
        ),
        (
            -0.125,
            0.0,
            "-1.59874438679830042247264482924947998238107207214228550420460539372135158757711",
            "0.0",
        ),
    ];
    for (x, y, u, v) in refs {
        let s = z(x, y);
        for m in MODES {
            let value = |q: &str| Float::from_rational(&q.parse().unwrap(), 133, m);
            let expected = C::new(value(u), value(v));
            assert_eq!(
                a.checked_complex_partial_sum(&s, 133, m),
                Ok(expected.clone())
            );
            if y == 0. {
                assert_eq!(a.checked_partial_sum(&s.re, 133, m), Ok(expected.re));
            }
        }
    }
}

#[test]
fn precision_and_order_limits() {
    let a = sample(2);
    assert_eq!(
        a.partial_sum_at_integer(i32::MIN),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        a.partial_sum_at_integer(i32::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        a.checked_partial_sum(&z(1., 0.).re, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        a.checked_complex_partial_sum(&z(1., 1025.), 1, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        a.checked_complex_partial_sum(&z(1., 0.), 8192, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        sample(1).partial_sum_at_integer(i32::MIN),
        Ok(Rational::from(-9))
    );
}
