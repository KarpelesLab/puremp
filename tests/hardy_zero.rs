//! Proof of sign changes and uniqueness against mpmath 1.4.1
//! siegelz values and zetazero ordinates computed at 110 decimal digits.
#![cfg(all(feature = "complex", feature = "interval"))]
use puremp::{Error, Float, Interval, Rational, RoundingMode::Nearest};

fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn bracket(x: f64, y: f64) -> Interval {
    Interval::new(f(x), f(y), 128)
}

#[test]
fn simple_zeros_have_certified_unique_brackets() {
    let tol = f(1.).checked_ldexp(-100).unwrap();
    for (x, y, reference) in [
        (
            14.,
            15.,
            "14.13472514173469379045725198356247027078425711569924317568556746014996342980925676495",
        ),
        (
            -22.,
            -21.,
            "-21.02203963877155499262847959389690277733434052490278175462952040358759858606889079971",
        ),
        (
            25.,
            26.,
            "25.01085758014568876321379099256282181865954967255799667249654200674509209844164427784",
        ),
        (
            49.,
            50.,
            "49.77383247767230218191678467856372405772317829967666210078195575043351161151573927873",
        ),
        // Zero 668 is the last one below the height limit.
        (
            1022.,
            1024.,
            "1022.88527091171634782599966343135907002758877971739685584072852907866544189546350388676755",
        ),
    ] {
        let start = bracket(x, y);
        let root = start.hardy_z_zero(&tol, 96).unwrap();
        let z = root.enclosure;
        assert!(root.unique);
        assert!(root.evaluations <= 96);
        assert!(z.width() <= tol);
        assert!(z.lower() >= start.lower() && z.upper() <= start.upper());
        let ordinate = Float::from_rational(&reference.parse::<Rational>().unwrap(), 240, Nearest);
        assert!(z.contains(&ordinate));
        assert!(z.checked_hardy_z().unwrap().contains_zero());
        assert!(!z.checked_hardy_z_derivative().unwrap().contains_zero());
        assert_ne!(
            z.lower()
                .checked_hardy_z(40, Nearest)
                .unwrap()
                .is_sign_negative(),
            z.upper()
                .checked_hardy_z(40, Nearest)
                .unwrap()
                .is_sign_negative()
        );
    }
}

#[test]
fn two_zeros_between_gram_points_with_matching_signs() {
    use puremp::RoundingMode::{TowardNegative, TowardPositive};

    // Gram's law first fails at g₁₂₆. Round both points inward so the
    // resulting brackets lie inside the exact Gram interval.
    let left = Float::checked_gram_point(126, 128, TowardPositive).unwrap();
    let right = Float::checked_gram_point(127, 128, TowardNegative).unwrap();
    let split = f(283.);
    let tol = f(1.).checked_ldexp(-100).unwrap();
    for t in [&left, &right] {
        assert!(t.checked_hardy_z(64, TowardPositive).unwrap() < f(0.));
    }
    let z =
        "0.33872956729249089962386858546859443763964332825538729977239017086309631379112191002326";
    assert_eq!(
        split.checked_hardy_z(128, TowardNegative).unwrap(),
        Float::from_rational(&z.parse().unwrap(), 128, TowardNegative)
    );
    let both = Interval::new(left.clone(), right.clone(), 128);
    assert!(matches!(both.hardy_z_zero(&tol, 96), Err(Error::Domain)));

    let all = both.hardy_z_zeros(&tol, 64).unwrap();
    assert_eq!(all.len(), 2);
    assert!(all[0].upper() < all[1].lower());

    // mpmath.im(mpmath.zetazero(n)) for n = 127 and 128.
    for (isolated, (lo, hi, reference)) in all.iter().zip([
        (
            left,
            split.clone(),
            "282.465114765052096233027201186501024205506836280345817359336214315410691532684354530633521",
        ),
        (
            split,
            right,
            "283.21118573323386742049383794332893829845568487895863394524552244723946053379205026630305",
        ),
    ]) {
        let bracket = Interval::new(lo, hi, 128);
        let root = bracket.hardy_z_zero(&tol, 96).unwrap();
        assert!(root.unique);
        assert!(root.enclosure.width() <= tol);
        let ordinate = Float::from_rational(&reference.parse::<Rational>().unwrap(), 240, Nearest);
        assert!(root.enclosure.contains(&ordinate));
        assert!(isolated.contains(&ordinate));
        assert!(isolated.width() <= tol);
        assert!(!isolated.checked_hardy_z_derivative().unwrap().contains_zero());
    }
}

#[test]
fn all_zeros_across_the_origin_and_empty_intervals() {
    let t = bracket(-26., 26.);
    // Even a tolerance larger than the interval must keep all roots separate.
    let roots = t.hardy_z_zeros(&f(128.), 64).unwrap();
    assert_eq!(roots.len(), 6);
    assert!(roots.windows(2).all(|r| r[0].upper() < r[1].lower()));
    assert!(roots.iter().all(|r| !r.contains_zero()));
    for (neg, pos) in roots.iter().zip(roots.iter().rev()) {
        assert_eq!(neg.lower(), &pos.upper().neg());
        assert_eq!(neg.upper(), &pos.lower().neg());
    }
    for (r, height) in roots.iter().zip([-25., -21., -14., 14., 21., 25.]) {
        assert!(r.lower() > &f(height - 1.) && r.upper() < &f(height + 1.));
    }

    let tol = f(1e-20);
    let negative = bracket(-26., -14.).hardy_z_zeros(&tol, 96).unwrap();
    assert_eq!(negative.len(), 3);
    for (r, coarse) in negative.iter().zip(&roots) {
        assert!(r.intersect(coarse).is_some() && r.width() <= tol);
    }

    let lo = Float::checked_gram_point(125, 96, Nearest).unwrap();
    let hi = Float::checked_gram_point(126, 96, Nearest).unwrap();
    let empty = Interval::new(lo, hi, 96);
    assert!(empty.hardy_z_zeros(&tol, 16).unwrap().is_empty());
    assert!(
        Interval::point(f(0.))
            .hardy_z_zeros(&tol, 1)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn isolation_limits_and_shared_budget() {
    let t = bracket(282., 284.);
    for tol in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(matches!(t.hardy_z_zeros(&f(tol), 64), Err(Error::Domain)));
    }
    assert!(matches!(
        bracket(-65537., 0.).hardy_z_zeros(&f(1.), 64),
        Err(Error::ResourceLimit)
    ));
    for budget in [0, 1, 2, 16] {
        assert!(matches!(
            t.hardy_z_zeros(&f(1e-25), budget),
            Err(Error::ResourceLimit)
        ));
    }
    assert!(matches!(
        t.hardy_z_zeros(&f(1e-100), 96),
        Err(Error::NoConvergence)
    ));
}

#[test]
fn broad_bracket_does_not_assert_uniqueness() {
    let interval = bracket(14., 26.);
    let result = interval.hardy_z_zero(&f(12.), 2).unwrap();
    assert!(!result.unique);
    assert_eq!(result.evaluations, 2);
    assert_eq!(result.enclosure.width(), f(12.));
    assert!(
        interval
            .checked_hardy_z_derivative()
            .unwrap()
            .contains_zero()
    );
}

#[test]
fn outward_ranges() {
    for (a, b) in [
        (-1024., 1024.),
        (-1024., -1024.),
        (-0.01, 0.01),
        (14.1347, 14.1348),
        (62., 62.0001),
        (1024., 1024.),
    ] {
        let t = bracket(a, b);
        let z = t.checked_hardy_z().unwrap();
        let d = t.checked_hardy_z_derivative().unwrap();
        for x in [t.lower(), &t.midpoint(), t.upper()] {
            assert!(z.contains(&x.checked_hardy_z(170, Nearest).unwrap()));
            assert!(d.contains(&x.checked_hardy_z_derivative(170, Nearest).unwrap()));
        }
    }
}

#[test]
fn short_ranges_resolve_the_sign_and_cover_interior_extrema() {
    use puremp::RoundingMode::{TowardNegative, TowardPositive};

    let t = bracket(282.47, 282.48);
    let z = t.checked_hardy_z().unwrap();
    assert!(z.lower() > &f(0.));
    assert_eq!(
        z.lower(),
        &t.lower().checked_hardy_z(128, TowardNegative).unwrap()
    );
    assert_eq!(
        z.upper(),
        &t.upper().checked_hardy_z(128, TowardPositive).unwrap()
    );
    let reflected = t.neg().checked_hardy_z().unwrap();
    assert_eq!(z.lower(), reflected.lower());
    assert_eq!(z.upper(), reflected.upper());

    // A local maximum occurs inside, so the endpoint hull alone misses it.
    let t = bracket(282.813, 282.815);
    let ymax = f(282.8140835157086).checked_hardy_z(160, Nearest).unwrap();
    for endpoint in [t.lower(), t.upper()] {
        assert!(endpoint.checked_hardy_z(160, TowardPositive).unwrap() < ymax);
    }
    let z = t.checked_hardy_z().unwrap();
    assert!(z.contains(&ymax));
    assert!(z.width() < f(0.00011));
}

#[test]
#[ignore = "release check over the full supported height range"]
fn all_supported_ordinates() {
    let f = |x| Float::from_f64(x, 96, Nearest);
    let t = Interval::new(f(-4096.), f(4096.), 96);
    let tol = f(1.).checked_ldexp(-72).unwrap();
    let roots = t.hardy_z_zeros(&tol, 300_000).unwrap();
    assert_eq!(roots.len(), 7146);
    assert!(roots.windows(2).all(|r| r[0].upper() < r[1].lower()));
    assert!(roots.iter().all(|r| r.width() <= tol && !r.contains_zero()));
    let positive = &roots[3573..];
    assert!(positive[0].lower() > &f(14.) && positive[0].upper() < &f(15.));
    assert!(positive[667].lower() > &f(1022.) && positive[667].upper() < &f(1023.));
    assert!(positive[3572].lower() > &f(4095.) && positive[3572].upper() < &f(4096.));
}

#[test]
fn invalid_brackets_and_budget() {
    let tol = f(1e-20);
    for (a, b) in [
        (15., 14.),
        (14., 14.),
        (13., 14.),
        (f64::NAN, 1.),
        (-1., f64::INFINITY),
    ] {
        assert!(matches!(
            bracket(a, b).hardy_z_zero(&tol, 96),
            Err(Error::Domain)
        ));
    }
    let start = bracket(14., 15.);
    assert!(matches!(start.hardy_z_zero(&f(0.), 96), Err(Error::Domain)));
    assert!(matches!(
        start.hardy_z_zero(&tol, 3),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        bracket(65536., 65537.).hardy_z_zero(&tol, 96),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        start.hardy_z_zero(&f(1e-100), 96),
        Err(Error::NoConvergence)
    ));
}
