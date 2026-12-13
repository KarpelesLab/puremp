//! Outward rounding, internal extrema and invalid input ranges.
#![cfg(feature = "interval")]
use puremp::{Error, Float, Interval, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}
fn iv(x: f64, y: f64) -> Interval {
    Interval::new(f(x), f(y), 80)
}

#[test]
fn directed_endpoints() {
    let x = iv(-0.25, 0.5);
    assert_eq!(
        x.erfi().lower(),
        &f(-0.25).checked_erfi(80, TowardNegative).unwrap()
    );
    assert_eq!(
        x.lambert_w().upper(),
        &f(0.5).checked_lambert_w(80, TowardPositive).unwrap()
    );
    assert_eq!(
        iv(-0.25, -0.125).lambert_wm1().lower(),
        &f(-0.125).checked_lambert_wm1(80, TowardNegative).unwrap()
    );
    assert!(iv(-1., 1.).erf_inv().upper().is_infinite());
    assert!(iv(0., 2.).erfc_inv().lower().is_infinite());
    assert!(
        x.elliptic_k()
            .contains(&Float::pi(120, Nearest).checked_ldexp(-1).unwrap())
    );
    assert_eq!(iv(0., 1.).elliptic_e().lower(), &f(1.));
    assert_eq!(
        iv(1., 3.).e1().lower(),
        &f(3.).checked_e1(80, TowardNegative).unwrap()
    );
    assert_eq!(
        iv(-2., -1.).checked_ei().unwrap().lower(),
        &f(-1.).checked_ei(80, TowardNegative).unwrap()
    );
    assert_eq!(
        iv(2., 4.).checked_zeta().unwrap().upper(),
        &f(2.).checked_zeta(80, TowardPositive).unwrap()
    );
    assert!(matches!(x.checked_ei(), Err(Error::Domain)));
    assert!(x.checked_zeta().is_err());
    assert!(x.checked_lambert_wm1().is_err());
    assert!(iv(0., 1.).checked_elliptic_k().is_err());
}

#[test]
fn convex_minimum() {
    for (a, b) in [(1., 2.), (0.5, 1.25), (1.5, 5.), (0.25, 10.), (1.375, 1.5)] {
        let x = iv(a, b);
        let g = x.checked_gamma().unwrap();
        let l = x.checked_ln_gamma().unwrap();
        for v in [a, (a + b) * 0.5, b, 1.4616321449683623] {
            if v >= a && v <= b {
                assert!(g.contains(&f(v).checked_gamma(150, Nearest).unwrap()));
                assert!(l.contains(&f(v).checked_ln_gamma(150, Nearest).unwrap()));
            }
        }
        if a < 1.46 && b > 1.47 {
            assert!(g.lower() > &f(0.885603194410888));
            assert!(g.lower() < &f(0.885603194410889));
        }
    }
    assert_eq!(iv(1., 2.).checked_gamma().unwrap().upper(), &f(1.));
    assert!(iv(1., 2.).checked_digamma().unwrap().contains_zero());
    assert_eq!(
        iv(1., 2.).checked_polygamma(1).unwrap().lower(),
        &f(2.).checked_polygamma(1, 80, TowardNegative).unwrap()
    );
    assert!(iv(-0.5, 1.).checked_gamma().is_err());
    assert!(iv(0., 1.).checked_digamma().is_err());
}
