//! Hypergeometric, Dawson and orthogonal polynomial regression vectors.
#![cfg(feature = "float")]
use puremp::{Error, Float, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn independent_references() {
    let x = f(-0.75);
    let (a, b, c) = (f(-1.25), f(2.5), f(1.75));
    let actual = [
        x.checked_hypergeometric_0f1(&a, 53, Nearest),
        x.checked_hypergeometric_1f1(&a, &c, 53, Nearest),
        x.checked_hypergeometric_2f1(&a, &b, &c, 53, Nearest),
        x.checked_dawson(53, Nearest),
        f(120.).checked_dawson(53, Nearest),
        x.checked_legendre(35, 53, Nearest),
        x.checked_laguerre(35, 53, Nearest),
        x.checked_hermite(35, 53, Nearest),
        x.checked_chebyshev_t(35, 53, Nearest),
        x.checked_chebyshev_u(35, 53, Nearest),
    ];
    // Binary64 values rounded from mpmath evaluations at 95 digits.
    assert_eq!(
        actual.map(|y| y.unwrap().to_f64()),
        [
            2.230446754947505,
            1.5531229723310525,
            2.4725657449170684,
            -0.5230127677445182,
            0.004166811357665619,
            -0.15888900454646254,
            2642.785266862257,
            2.5980383110255407e+23,
            -0.9867517918901285,
            -1.170711457816651
        ]
    );
}

#[test]
fn termination_and_poles() {
    for m in [
        Nearest,
        TowardPositive,
        TowardNegative,
        TowardZero,
        AwayFromZero,
    ] {
        // ₂F₁(−3, 2; 2; x) = (1−x)^3, including outside the disk.
        assert_eq!(
            f(4.)
                .checked_hypergeometric_2f1(&f(-3.), &f(2.), &f(2.), 8, m)
                .unwrap(),
            f(-27.)
        );
        assert_eq!(
            f(2.)
                .checked_hypergeometric_1f1(&f(-1.), &f(2.), 1, m)
                .unwrap(),
            f(0.)
        );
        assert_eq!(f(1.).checked_legendre(2048, 1, m).unwrap(), f(1.));
        assert_eq!(f(0.).checked_laguerre(36, 1, m).unwrap(), f(1.));
        assert_eq!(f(-0.5).checked_chebyshev_u(2, 1, m).unwrap(), f(0.));
        assert!(f(-0.).checked_dawson(12, m).unwrap().is_sign_negative());
    }
    assert_eq!(
        f(1.).checked_hypergeometric_0f1(&f(-2.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(1.).checked_hypergeometric_2f1(&f(1.), &f(2.), &f(3.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(1.).checked_hermite(4097, 53, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn tiny_and_huge_dawson_resolve_open_bounds() {
    let x = Float::from_int_exp(&puremp::Int::ONE, -10000, 53, Nearest);
    let y = Float::from_int_exp(&puremp::Int::ONE, 10000, 53, Nearest);
    assert_eq!(x.checked_dawson(53, TowardNegative).unwrap(), x.next_down());
    assert_eq!(x.checked_dawson(53, TowardPositive).unwrap(), x);
    let lead = x.mul(&f(0.5), 53, Nearest);
    assert_eq!(y.checked_dawson(53, TowardNegative).unwrap(), lead);
    assert_eq!(
        y.checked_dawson(53, TowardPositive).unwrap(),
        lead.next_up()
    );
}
