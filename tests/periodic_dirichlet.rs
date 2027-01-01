//! Exact periodic Dirichlet data and independent Hurwitz comparisons.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::*,
    lfunctions::{DirichletCharacter as Chi, PeriodicDirichletSeries as Periodic},
};

type Q = Complex<Rational>;
fn period(a: &[i32]) -> Periodic {
    Periodic::new(a.iter().copied().map(Int::from).collect()).unwrap()
}

#[test]
fn period_residue_and_indices() {
    let p = period(&[1, -1, 3].repeat(12));
    assert_eq!(p.period(), 3);
    assert_eq!(p, period(&[1, -1, 3]));
    assert_eq!(p.coefficient(0), None);
    assert_eq!(p.coefficient(6), Some(&Q::from_real(Rational::from(3))));
    assert_eq!(p.coefficient(7), Some(&Q::from_real(Rational::ONE)));
    assert_eq!(
        p.coefficient(usize::MAX),
        Some(&p.coefficients()[(usize::MAX - 1) % 3])
    );
    assert!(p.is_real());
    assert_eq!(p.residue(), &Q::from_real(Rational::ONE));
    let zero = period(&[0; 125]);
    assert_eq!(zero.period(), 1);
    assert!(zero.residue().is_zero());
    assert_eq!(zero.value_at_nonpositive(512), Ok(Q::default()));
}

#[test]
fn gaussian_bernoulli_sums() {
    let p = Periodic::from_complex(vec![
        Q::new("1/3".parse().unwrap(), "1/8".parse().unwrap()),
        Q::from_real("-5/17".parse().unwrap()),
        Q::imaginary("1/2".parse().unwrap()),
        Q::default(),
        Q::new("2/7".parse().unwrap(), "-7/16".parse().unwrap()),
    ])
    .unwrap();
    assert!(!p.is_real());
    assert_eq!(
        p.residue(),
        &Q::new("116/1785".parse().unwrap(), "3/80".parse().unwrap())
    );
    for n in [0, 1, 2, 3, 4, 5, 16, 31, 50] {
        let mut total = Q::default();
        for j in 1..=5 {
            let ratio = Rational::new(Int::from(j), Int::from(5));
            let y = ratio
                .hurwitz_zeta_at_nonpositive(n)
                .unwrap()
                .mul(&Rational::from(Int::from(5).pow(n)));
            total = total.add(&p.coefficient(j).unwrap().mul(&Q::from_real(y)));
        }
        assert_eq!(p.value_at_nonpositive(n), Ok(total));
    }
}

#[test]
fn periodic_characters() {
    for d in [-4, -3, 5, 8, 12] {
        let chi = Chi::quadratic(d).unwrap();
        let p = Periodic::from_character(&chi).unwrap();
        for n in 0..=12 {
            assert_eq!(
                p.value_at_nonpositive(n),
                Ok(Q::from_real(chi.l_at_nonpositive(n).unwrap()))
            );
        }
    }
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    let p = Periodic::from_character(&chi).unwrap();
    assert_eq!(
        p.value_at_nonpositive(0),
        Ok(Q::new("3/5".parse().unwrap(), "1/5".parse().unwrap()))
    );
    let cubic = Chi::from_exponents(
        7,
        3,
        &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
    )
    .unwrap();
    assert_eq!(Periodic::from_character(&cubic), Err(Error::Domain));
}

#[test]
fn periodic_limits() {
    assert_eq!(Periodic::new(vec![]), Err(Error::Domain));
    assert_eq!(
        Periodic::new(vec![Int::ZERO; 65537]),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Periodic::new(vec![Int::ONE << 131_072u64]),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        period(&[1]).value_at_nonpositive(u64::MAX),
        Err(Error::ResourceLimit)
    );
}

type C = Complex<Float>;
fn z(x: f64, y: f64) -> C {
    C::new(
        Float::from_f64(x, 53, Nearest),
        Float::from_f64(y, 53, Nearest),
    )
}

#[test]
fn continuation_and_finite_parts() {
    // Full-period Hurwitz sums in mpmath 1.4.1 with 108 digits.
    // At 1 use digamma and the first generalized Stieltjes constant.
    let row = Periodic::from_complex(vec![
        Q::new("1/3".parse().unwrap(), "1/3".parse().unwrap()),
        Q::new("2/5".parse().unwrap(), "-1/5".parse().unwrap()),
        Q::default(),
        Q::from_real("-1/7".parse().unwrap()),
    ])
    .unwrap();
    let p = 139;
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
        TowardZero,
    ] {
        let point = |a: &str, b: &str| {
            let f = |v: &str| Float::from_rational(&v.parse::<Rational>().unwrap(), p, mode);
            C::new(f(a), f(b))
        };
        let s = z(-2.5, 1.25);
        let v = point(
            "-0.1754303856281626183483447431276458266511689478984739352059979036164280534053779",
            "0.20318032059466432026333998886231521091137168296569985603781946543809108962345701",
        );
        let d = point(
            "0.2997758935922373094148098069653477327478584467994618135036432813997740905366759",
            "0.0063481581635880981208264818762711142151184745885716381870366428443518488106698363",
        );
        assert_eq!(row.checked_complex_value(&s, p, mode), Ok(v.clone()));
        assert_eq!(row.checked_complex_derivative(&s, p, mode), Ok(d.clone()));
        assert_eq!(
            row.checked_complex_value_and_derivative(&s, p, mode),
            Ok((v, d))
        );
        for (s, a, b, c, d) in [
            (
                s.clone(),
                "-0.14104124535666940567866148520909379045207392527403954606572641040375837014745935",
                "0.2249859659297214200263221047856076047920008577125216616831545225378540717393803",
                "0.30651652231849286558785333694260142573218757698965135956223379034961229243769388",
                "0.01498570994726711097205120427480240281827292815558842053520041235494063009415434",
            ),
            (
                z(0., 0.),
                "127/420",
                "7/60",
                "0.048748986098877924938503354110145773029723886837340903959048899725112109521196038",
                "0.1101515184604718845689447598408214474829600215343420289528998267175056141181665",
            ),
            (
                z(1., 0.),
                "0.32338049856693539081623832544590887648326631440656239645443642748885517047203339",
                "0.20790248110962125607426322076090741521591238070198146701087159996677074298532209",
                "0.0024365036802199022737057294207282153507365405081195232983933129405906344906655866",
                "0.071922473656720614602318622043911804306653505440578027514437007383135684346174319",
            ),
        ] {
            let pair = (point(a, b), point(c, d));
            assert_eq!(
                row.checked_complex_regularized(&s, p, mode),
                Ok(pair.0.clone())
            );
            assert_eq!(
                row.checked_complex_regularized_derivative(&s, p, mode),
                Ok(pair.1.clone())
            );
            assert_eq!(
                row.checked_complex_regularized_and_derivative(&s, p, mode),
                Ok(pair)
            );
        }
        assert_eq!(
            row.checked_complex_value(&z(1., 0.), p, mode),
            Err(Error::Domain)
        );
        assert_eq!(row.checked_value(&s.re, p, mode), Err(Error::Domain));
    }
}

#[test]
fn real_series_and_zero_mean() {
    let p = 94;
    for m in [Nearest, TowardPositive, TowardNegative] {
        let beta = period(&[1, 0, -1, 0]);
        let chi = Chi::quadratic(-4).unwrap();
        let zeta = period(&[1]);
        for x in [-9., -2., 0., 0.5, 1., 3.5] {
            let t = z(x, 0.).re;
            let v = chi.checked_l(&t, p, m).unwrap();
            let d = chi.checked_l_derivative(&t, p, m).unwrap();
            assert_eq!(beta.checked_value(&t, p, m), Ok(v.clone()));
            assert_eq!(beta.checked_regularized(&t, p, m), Ok(v));
            assert_eq!(beta.checked_derivative(&t, p, m), Ok(d.clone()));
            assert_eq!(beta.checked_regularized_derivative(&t, p, m), Ok(d));
            assert_eq!(
                zeta.checked_regularized(&t, p, m),
                t.checked_zeta_regularized(p, m)
            );
            assert_eq!(
                zeta.checked_regularized_derivative(&t, p, m),
                t.checked_zeta_regularized_derivative(p, m)
            );
        }
    }
    let unit = z(1., 0.);
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    let row = Periodic::from_character(&chi).unwrap();
    for s in [unit, z(2., -1.25), z(0., 0.)] {
        let pair = row
            .checked_complex_value_and_derivative(&s, p, Nearest)
            .unwrap();
        assert_eq!(pair.0, chi.checked_complex_l(&s, p, Nearest).unwrap());
        assert_eq!(
            pair.1,
            chi.checked_complex_l_derivative(&s, p, Nearest).unwrap()
        );
    }
}

#[test]
fn exact_pole_cancellation() {
    let p = 101;
    let t = Float::from_f64(3., p, Nearest)
        .checked_ldexp(-12_000)
        .unwrap();
    let s = C::new(z(1., 0.).re, t);
    let a = period(&[3]);
    let b = period(&[9]);
    let pole = Float::from_f64(1., p, Nearest)
        .checked_ldexp(12_000)
        .unwrap();
    let first = pole.neg();
    let second = pole.checked_ldexp(12_000).unwrap();
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
        TowardZero,
    ] {
        // 3ζ(1+3it) has imaginary part −1/t + O(t), with a
        // strictly positive correction. 9ζ′ gives 1/t² + O(1).
        let v = a.checked_complex_value(&s, p, m).unwrap();
        let d = b.checked_complex_derivative(&s, p, m).unwrap();
        assert_eq!(
            v.im,
            if matches!(m, TowardZero | TowardPositive) {
                first.next_up()
            } else {
                first.clone()
            }
        );
        assert_eq!(
            d.re,
            if matches!(m, AwayFromZero | TowardPositive) {
                second.next_up()
            } else {
                second.clone()
            }
        );
    }
    let q = "1/3".parse::<Rational>().unwrap();
    let row = Periodic::from_complex(vec![Q::new(q.clone(), q)]).unwrap();
    let t = Float::from_f64(3., 210, Nearest)
        .checked_ldexp(-193)
        .unwrap();
    let s = C::new(z(1., 0.).re.add(&t, 210, Nearest), t);
    let v = row.checked_complex_value(&s, p, Nearest).unwrap();
    let d = row.checked_complex_regularized(&s, p, Nearest).unwrap();
    // R/(s−1) is real despite both R and s−1 being nonreal.
    assert_eq!(v.im, d.im);
}

#[test]
fn sparse_periods_and_work_limits() {
    let mut n = vec![Int::ZERO; 65_536];
    n[65_535] = Int::ONE;
    let row = Periodic::new(n).unwrap();
    let p = 93;
    let s = z(0.5, 0.).re;
    for m in [Nearest, TowardPositive, TowardNegative] {
        let value = s.checked_zeta(p, m).unwrap().checked_ldexp(-8).unwrap();
        assert_eq!(row.checked_value(&s, p, m), Ok(value));
    }
    let mut dense = vec![Int::ONE; 65_536];
    dense[0] = -Int::ONE;
    let row = Periodic::new(dense).unwrap();
    assert_eq!(row.checked_value(&s, p, Nearest), Err(Error::ResourceLimit));
    assert_eq!(row.value_at_nonpositive(40), Err(Error::ResourceLimit));
    assert_eq!(row.checked_value(&s, 0, Nearest), Err(Error::Domain));
    assert_eq!(
        row.checked_complex_derivative(&z(0., f64::INFINITY), p, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        row.checked_complex_value(&z(0., 65537.), p, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn divisor_polynomial_zeros() {
    // The Dirichlet polynomials multiplying ζ are respectively
    // 4−2^(-s), (1−2^(-s))², (1−2·2^(-s))³, (1−4·2^(-s))².
    let p = 67;
    for (coefficients, x) in [
        (&[4, 3][..], -2.),
        (&[1, -1, 1, 0], 0.),
        (&[1, -5, 1, 7, 1, -5, 1, -1], 1.),
        (&[1, -7, 1, 9], 2.),
    ] {
        let row = period(coefficients);
        let s = z(x, 0.);
        for mode in [Nearest, TowardPositive, TowardNegative] {
            let zero = z(0., 0.);
            assert_eq!(
                row.checked_complex_value_and_derivative(&s, p, mode),
                Ok((zero.clone(), zero))
            );
        }
    }
    let row = period(&[1, -7, 1, 9]);
    assert_eq!(
        row.checked_complex_regularized_and_derivative(&z(2., 0.), p, Nearest),
        Ok((z(-1., 0.), z(1., 0.)))
    );
    // The imaginary coordinate has a zero, the real one is ordinary ζ.
    let row = Periodic::from_complex(vec![
        Q::new(Rational::ONE, Rational::ONE),
        Q::new(Rational::ONE, Rational::from(-3)),
    ])
    .unwrap();
    let s = z(2., 0.);
    assert_eq!(
        row.checked_complex_value(&s, p, Nearest),
        s.checked_zeta(p, Nearest)
    );
}
