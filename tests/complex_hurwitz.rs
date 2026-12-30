//! Independent references from mpmath 1.4.1, 147 decimal digits.
#![cfg(all(feature = "float", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 67, Nearest)
}
fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(f(x), f(y))
}
fn reference(s: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&s.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn complex_offsets_and_regularization() {
    for (s, a, plain, regular) in [
        (
            z(-1.25, -1.75),
            "1/3",
            (
                "-0.1427380595379987974982720291769573037674643388101678174440476763143995418449530943",
                "0.01602012562317473140601801179444990385015293057941504866627697157178028701622898025",
            ),
            (
                "0.1341850173850781255786510477461196193094587381129091056328754006086773812319699827",
                "-0.1993644897614406532093666035901654807652316848052003359491076438128350975991556351",
            ),
        ),
        (
            z(2., 4.5),
            "7/2",
            (
                "0.07797028679652685823726339213303954003512168282580224425269371563670741445560700374",
                "-0.006183052193203730707938449375972651999324478348835846996950816015917502661569301344",
            ),
            (
                "0.03091146326711509353138103919186306944688638870815518542916430387200153210266582727",
                "0.2055816536891492104685321388593214656477343451805759177089315369252589679266659928",
            ),
        ),
        (
            z(0.5, 1.5),
            "13/7",
            (
                "-0.5488126158293908611339250059781158049608122742900430913793550351165484771234237662",
                "-0.5503482144503640195018989882082752598674701416185740004382700122841532546472056693",
            ),
            (
                "-0.3488126158293908611339250059781158049608122742900430913793550351165484771234237662",
                "0.04965178554963598049810101179172474013252985838142599956172998771584674535279433069",
            ),
        ),
    ] {
        let offset = a.parse().unwrap();
        for (p, m) in [(19, TowardPositive), (93, TowardNegative), (181, Nearest)] {
            let pair = |(x, y)| Complex::new(reference(x, p, m), reference(y, p, m));
            assert_eq!(
                s.checked_hurwitz_zeta_rational(&offset, p, m),
                Ok(pair(plain))
            );
            assert_eq!(
                s.checked_hurwitz_zeta_regularized_rational(&offset, p, m),
                Ok(pair(regular))
            );
            if a == "7/2" {
                assert_eq!(s.checked_hurwitz_zeta(&f(3.5), p, m), Ok(pair(plain)));
                assert_eq!(
                    s.checked_hurwitz_zeta_regularized(&f(3.5), p, m),
                    Ok(pair(regular))
                );
            }
        }
    }
}

#[test]
fn cancellation_at_the_pole() {
    let a = "2/3".parse().unwrap();
    let one = f(1.);
    let s = Complex::new(one.clone(), Float::from_int_exp(&Int::ONE, -80, 1, Nearest));
    for m in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let p = 189;
        let v = s
            .checked_hurwitz_zeta_regularized_rational(&a, p, m)
            .unwrap();
        assert_eq!(
            v.re,
            reference(
                "1.318234415786588472402340816645113121871362048627589424349017419175247126326136702",
                p,
                m
            )
        );
        assert_eq!(
            v.im,
            reference(
                "0.0000000000000000000000004954036670975423559162982899334766832810444408518415557611636959816478900995476486",
                p,
                m
            )
        );
        assert_eq!(
            one.checked_hurwitz_zeta_regularized_rational(&a, p, m),
            Ok(reference(
                "1.318234415786588472402340816645113121871362048627677488622866267647047576042401179",
                p,
                m
            ))
        );
        assert_eq!(
            one.checked_zeta_regularized(p, m),
            Ok(reference(
                "0.57721566490153286060651209008240243104215933593992359880576723488486772677766467094",
                p,
                m
            ))
        );
    }
    // Imaginary correction thousands of bits below the absolute precision
    // of the real part. Scaling it back recovers −γ₁.
    let s = Complex::new(one, Float::from_int_exp(&Int::ONE, -12000, 1, Nearest));
    let v = s.checked_zeta_regularized(97, Nearest).unwrap();
    assert_eq!(
        v.im.checked_ldexp(12000).unwrap(),
        reference(
            "0.072815845483676724860586375874901319137736338334337952599006559741401433571511484878",
            97,
            Nearest
        )
    );
}

#[test]
fn rational_polynomials_and_real_axis() {
    for m in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let p = 89;
        for (k, value) in [
            (0, "-1/6"),
            (1, "1/36"),
            (2, "1/81"),
            (3, "-13/3240"),
            (4, "-1/243"),
        ] {
            let a = "2/3".parse().unwrap();
            let s = f(-(k as f64));
            assert_eq!(
                s.checked_hurwitz_zeta_rational(&a, p, m),
                Ok(reference(value, p, m))
            );
            let regular = value
                .parse::<Rational>()
                .unwrap()
                .add(&Rational::new(Int::ONE, Int::from(k + 1)));
            assert_eq!(
                s.checked_hurwitz_zeta_regularized_rational(&a, p, m),
                Ok(Float::from_rational(&regular, p, m))
            );
        }
        let v = z(-2., -0.).checked_hurwitz_zeta(&f(0.5), p, m).unwrap();
        assert!(v.re.is_zero() && v.im.is_sign_negative());
        assert_eq!(
            f(0.).checked_hurwitz_zeta_regularized(&f(1.5), p, m),
            Ok(Float::zero(p))
        );
        assert_eq!(
            f(0.5).checked_hurwitz_zeta_rational(&"1/3".parse().unwrap(), p, m),
            Ok(reference(
                "-0.1180833279342217190944541707941027331458835377079914989157252902876372084062767102",
                p,
                m
            ))
        );
    }
}

#[test]
fn invalid_inputs_and_limits() {
    let s = z(2., 1.);
    for a in [0., -1., f64::INFINITY, f64::NAN] {
        assert_eq!(
            s.checked_hurwitz_zeta(&f(a), 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(
            s.checked_hurwitz_zeta_regularized(&f(a), 53, Nearest),
            Err(Error::Domain)
        );
    }
    for a in [Rational::ZERO, -Rational::ONE] {
        assert_eq!(
            s.checked_hurwitz_zeta_rational(&a, 53, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        z(1., 0.).checked_hurwitz_zeta_rational(&"1/3".parse().unwrap(), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(s.checked_zeta_regularized(0, Nearest), Err(Error::Domain));
    assert_eq!(
        s.checked_zeta_regularized(8193, Nearest),
        Err(Error::ResourceLimit)
    );
    let huge = Float::from_int_exp(&Int::ONE, 100000, 1, Nearest);
    assert_eq!(
        s.checked_hurwitz_zeta(&huge, 53, Nearest),
        Err(Error::ResourceLimit)
    );
}
