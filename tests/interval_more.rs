//! Certified ranges on intervals containing extrema, zeros or poles.
#![cfg(feature = "interval")]
use puremp::{Error, Float, Int, Interval, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}
fn iv(x: f64, y: f64) -> Interval {
    Interval::new(f(x), f(y), 80)
}

#[test]
fn arithmetic_respects_dependence() {
    let x = iv(-3., 2.);
    assert_eq!(x.square().lower(), &f(0.));
    assert_eq!(x.square().upper(), &f(9.));
    assert_eq!(x.abs().upper(), &f(3.));
    assert_eq!(x.cosh().lower(), &f(1.));
    assert_eq!(x.powi(3).lower(), &f(-27.));
    assert_eq!(x.powi(4).lower(), &f(0.));
    assert_eq!(iv(-4., -2.).powi(-2).lower(), &f(0.0625));
    assert!(matches!(x.checked_powi(-3), Err(Error::DivisionByZero)));
    let y = x.fma(&iv(-4., 5.), &iv(1., 2.));
    assert_eq!((y.lower(), y.upper()), (&f(-14.), &f(14.)));
    let a = Interval::new(f(1.125), f(1.125), 3);
    let c = Interval::new(f(-1.25), f(-1.25), 3);
    assert_eq!(a.fma(&a, &c).lower(), &f(1. / 64.));
}

#[test]
fn monotone_and_decreasing_ranges() {
    let x = iv(-0.5, 0.75);
    assert_eq!(x.acospi().lower(), &f(0.75).acospi(80, TowardNegative));
    assert_eq!(x.erfc().upper(), &f(-0.5).erfc(80, TowardPositive));
    assert!(x.log1p().contains_zero());
    assert!(x.cbrt().contains_zero());
    assert!(x.asinh().contains_zero());
    assert!(x.erfcx().contains(&f(1.)));
    assert!(iv(-2., 1.).checked_log1p().is_err());
    assert!(iv(-2., 1.).checked_asin().is_err());
    assert!(iv(-2., 1.).checked_recip_sqrt().is_err());
}

#[test]
fn shifted_powers_and_logs_preserve_tiny_endpoints() {
    let tiny = Float::from_int_exp(&Int::ONE, -20_000, 1, Nearest);
    let x = Interval::new(tiny.neg(), tiny, 53);
    type Scalar = fn(&Float, u64, puremp::RoundingMode) -> Float;
    for (range, f) in [
        (x.exp2m1(), Float::exp2m1 as Scalar),
        (x.exp10m1(), Float::exp10m1),
        (x.log2p1(), Float::log2p1),
        (x.log10p1(), Float::log10p1),
    ] {
        assert_eq!(range.lower(), &f(x.lower(), 53, TowardNegative));
        assert_eq!(range.upper(), &f(x.upper(), 53, TowardPositive));
        assert!(range.lower() < &Float::zero(53) && range.upper() > &Float::zero(53));
    }
    for x in [iv(-1., 2.), iv(-2., 1.)] {
        assert!(matches!(x.checked_log2p1(), Err(Error::Domain)));
        assert!(matches!(x.checked_log10p1(), Err(Error::Domain)));
    }
}

#[test]
fn half_turn_grid_including_wrapped_indices() {
    for a in -18..=18 {
        for b in a..=a + 18 {
            let x = iv(a as f64 / 8., b as f64 / 8.);
            let pole = (a..=b).any(|k: i32| k.rem_euclid(8) == 4);
            assert_eq!(x.checked_tanpi().is_err(), pole, "{a} {b}");
            let s = x.sinpi();
            let c = x.cospi();
            for k in a..=b {
                let t = f(k as f64 / 8.);
                assert!(s.contains(&t.sinpi(96, Nearest)));
                assert!(c.contains(&t.cospi(96, Nearest)));
            }
        }
    }
    let big = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let huge = Interval::point(big);
    assert!(huge.sinpi().contains_zero());
    assert_eq!(huge.cospi().lower(), &f(1.));
}

#[test]
fn cardinal_sine_central_and_monotone_ranges() {
    let x = iv(-3., 4.);
    assert_eq!(x.sinc().lower(), &f(4.).sinc(80, TowardNegative));
    assert_eq!(x.sinc().upper(), &f(1.));
    assert_eq!(iv(-1., 1.).sincpi().lower(), &f(0.));
    assert_eq!(iv(-1., 1.).sincpi().upper(), &f(1.));
    let r = iv(-1.25, -0.5).sincpi();
    assert_eq!(r.lower(), &f(1.25).sincpi(80, TowardNegative));
    assert_eq!(r.upper(), &f(0.5).sincpi(80, TowardPositive));

    // Increasing and decreasing subintervals of the outer lobes.
    let r = iv(1.875, 2.125).sincpi();
    assert_eq!(r.lower(), &f(1.875).sincpi(80, TowardNegative));
    assert_eq!(r.upper(), &f(2.125).sincpi(80, TowardPositive));
    let r = iv(-9.5, -9.25).sinc();
    assert_eq!(r.lower(), &f(9.5).sinc(80, TowardNegative));
    assert_eq!(r.upper(), &f(9.25).sinc(80, TowardPositive));

    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let r = Interval::point(huge.clone()).sincpi();
    assert!(r.lower().is_zero() && r.upper().is_zero());
    let all = Interval::new(huge.neg(), huge, 80);
    for r in [all.sinc(), all.sincpi()] {
        assert_eq!(r.upper(), &f(1.));
        assert!(r.lower() >= &f(-0.26) && r.lower() <= &f(-0.217));
    }
    for bad in [iv(2., 1.), Interval::point(Float::infinity(53))] {
        assert!(matches!(bad.checked_sinc(), Err(Error::Domain)));
        assert!(matches!(bad.checked_sincpi(), Err(Error::Domain)));
    }
}

#[test]
fn cardinal_sine_encloses_oscillating_lobes() {
    // Compare against a dense grid with additional precision, including
    // intervals with a zero, one interior extremum and many extrema.
    let samples: Vec<_> = (-384..=384)
        .map(|i| {
            let x = f(i as f64 / 32.);
            (x.sinc(160, Nearest), x.sincpi(160, Nearest))
        })
        .collect();
    for p in [1, 4, 53, 113] {
        for start in (0..samples.len()).step_by(9) {
            for width in [0, 1, 7, 24, 67, 151, 273] {
                let end = (start + width).min(samples.len() - 1);
                let arg = |i| f(i as f64 / 32. - 12.);
                let x = Interval::new(arg(start), arg(end), p);
                let (r, s) = (x.sinc(), x.sincpi());
                for (rad, scaled) in &samples[start..=end] {
                    assert!(r.contains(rad), "sinc({x}) at {p} bits");
                    assert!(s.contains(scaled), "sincpi({x}) at {p} bits");
                }
            }
        }
    }
}

#[test]
fn relative_exponential_and_log_remainder_ranges() {
    let tiny = Float::from_int_exp(&Int::ONE, -20_000, 1, Nearest);
    let x = Interval::new(tiny.neg(), tiny.clone(), 80);
    let one = f(1.);
    let r = x.exprel();
    assert_eq!(r.lower(), &one.next_down());
    assert_eq!(r.upper(), &one.next_up());
    let r = x.expm1mx();
    assert!(r.lower().is_zero());
    assert_eq!(r.upper(), &tiny.expm1mx(80, TowardPositive));
    for (a, b) in [(0.5, 1.), (-0.5, -1.)] {
        let r = iv(f64::min(a, b), f64::max(a, b)).expm1mx();
        assert_eq!(r.lower(), &f(a).expm1mx(80, TowardNegative));
        assert_eq!(r.upper(), &f(b).expm1mx(80, TowardPositive));
    }
    let r = x.log1pmx();
    assert_eq!(r.lower(), &tiny.neg().log1pmx(80, TowardNegative));
    assert_eq!(r.upper(), &f(0.));
    let r = iv(-0.25, 2.).log1pmx();
    assert_eq!(r.lower(), &f(2.).log1pmx(80, TowardNegative));
    assert_eq!(r.upper(), &f(0.));
    for (a, b) in [(-0.8, -0.25), (2., 0.125)] {
        let r = iv(f64::min(a, b), f64::max(a, b)).log1pmx();
        assert_eq!(r.lower(), &f(a).log1pmx(80, TowardNegative));
        assert_eq!(r.upper(), &f(b).log1pmx(80, TowardPositive));
    }
    assert!(matches!(iv(-1., 1.).checked_log1pmx(), Err(Error::Domain)));
    assert!(matches!(iv(1., 0.).checked_exprel(), Err(Error::Domain)));
}

#[test]
fn cosine_differences_include_interior_extrema_and_tiny_ranges() {
    for r in [iv(-1., 4.).cosm1(), iv(-0.5, 1.5).cospi_m1()] {
        assert_eq!((r.lower(), r.upper()), (&f(-2.), &f(0.)));
    }
    let h = Float::from_int_exp(&Int::ONE, -20_000, 1, Nearest);
    let around = Interval::new(h.neg(), h.clone(), 80);
    assert_eq!(around.cosm1().lower(), &h.cosm1(80, TowardNegative));
    assert_eq!(around.cosm1().upper(), &f(0.));
    assert_eq!(around.cospi_m1().lower(), &h.cospi_m1(80, TowardNegative));
    assert_eq!(around.cospi_m1().upper(), &f(0.));
    let r = iv(0.5, 0.875).cospi_m1();
    assert_eq!(r.lower(), &f(0.875).cospi_m1(80, TowardNegative));
    assert_eq!(r.upper(), &f(-1.));
    let r = iv(3.4, 3.8).cosm1();
    assert_eq!(r.lower(), &f(3.4).cosm1(80, TowardNegative));
    assert_eq!(r.upper(), &f(3.8).cosm1(80, TowardPositive));
    assert!(matches!(
        iv(-1., 1.).checked_cosm1_with_limit(79),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(iv(2., 1.).checked_cospi_m1(), Err(Error::Domain)));
}

#[test]
fn probability_transforms_round_both_endpoints_outward() {
    let x = iv(-20_000., 20_000.);
    type Scalar = fn(&Float, u64, puremp::RoundingMode) -> Float;
    for (r, f) in [
        (x.sigmoid(), Float::sigmoid as Scalar),
        (x.softplus(), Float::softplus),
        (x.log_sigmoid(), Float::log_sigmoid),
    ] {
        assert_eq!(r.lower(), &f(x.lower(), 80, TowardNegative));
        assert_eq!(r.upper(), &f(x.upper(), 80, TowardPositive));
        assert!(!r.lower().is_zero() && !r.upper().is_zero());
    }
    let half = f(0.5);
    let x = Interval::new(half.next_down(), half.next_up(), 80);
    assert_eq!(x.logit().lower(), &x.lower().logit(80, TowardNegative));
    assert_eq!(x.logit().upper(), &x.upper().logit(80, TowardPositive));
    assert!(x.logit().contains_zero());
    for x in [iv(0., 0.5), iv(0.5, 1.), iv(1., 0.)] {
        assert!(matches!(x.checked_logit(), Err(Error::Domain)));
    }
}

#[test]
fn even_hyperbolic_ranges_follow_magnitude() {
    type Scalar = fn(&Float, u64, puremp::RoundingMode) -> Float;
    for (x, small, large) in [
        (iv(-3., 2.), f(0.), f(3.)),
        (iv(-2., -0.5), f(0.5), f(2.)),
        (iv(0.25, 1.), f(0.25), f(1.)),
        (iv(0., 0.), f(0.), f(0.)),
    ] {
        for (range, g, decreasing) in [
            (x.cosh(), Float::cosh as Scalar, false),
            (x.coshm1(), Float::coshm1, false),
            (x.sinhc(), Float::sinhc, false),
            (x.tanhc(), Float::tanhc, true),
            (x.asinhc(), Float::asinhc, true),
        ] {
            let (a, b) = if decreasing {
                (&large, &small)
            } else {
                (&small, &large)
            };
            assert_eq!(range.lower(), &g(a, 80, TowardNegative));
            assert_eq!(range.upper(), &g(b, 80, TowardPositive));
        }
    }
    let tiny = Float::from_int_exp(&Int::ONE, -20_000, 1, Nearest);
    let x = Interval::new(tiny.neg(), tiny, 53);
    assert!(x.coshm1().contains_zero() && x.coshm1().upper() > &f(0.));
    assert_eq!(x.sinhc().upper(), &f(1.).round(53, Nearest).next_up());
    assert_eq!(x.tanhc().lower(), &f(1.).round(53, Nearest).next_down());
    let unbounded = Interval::new(f(0.), Float::infinity(80), 80);
    for g in [
        Interval::checked_coshm1,
        Interval::checked_sinhc,
        Interval::checked_tanhc,
        Interval::checked_asinhc,
    ] {
        assert!(matches!(g(&unbounded), Err(Error::Domain)));
    }
}

#[test]
fn fractional_powers_use_the_reduced_parities() {
    let x = iv(-8., 27.);
    for (interval, n, d, lo, hi) in [
        (&x, 4, 6, 0., 9.),
        (&x, 1, 3, -2., 3.),
        (&iv(-8., -1.), -1, 3, -1., -0.5),
        (&iv(-8., -1.), -2, 3, 0.25, 1.),
        (&iv(4., 9.), 3, 2, 8., 27.),
    ] {
        let result = interval.checked_pow_ratio(n, d).unwrap();
        assert_eq!(result.lower(), &f(lo));
        assert_eq!(result.upper(), &f(hi));
    }
    assert!(matches!(x.checked_pow_ratio(1, 2), Err(Error::Domain)));
    assert!(matches!(x.checked_pow_ratio(1, 0), Err(Error::Domain)));
    assert!(matches!(
        x.checked_pow_ratio(-1, 3),
        Err(Error::DivisionByZero)
    ));
    let z = iv(2., 2.).checked_pow_ratio(-2, 3).unwrap();
    assert_eq!(z.lower().next_up(), *z.upper());
}
