//! Directed checks against 100-digit mpmath references, stored as
//! decimal significands with a separate power of two for the largest results.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, Rational, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn directed_values() {
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
        TowardZero,
    ] {
        let p = 80;
        let expect = |s: &str, e| {
            let r = s.parse::<Rational>().unwrap();
            Ok(Float::from_rational(
                &r.mul(&Rational::power_of_two(e)),
                p,
                m,
            ))
        };
        assert_eq!(
            f(-0.25).checked_lambert_w(p, m),
            expect(
                "-0.3574029561813889030688111040559047533165905550760120436276204485",
                0
            )
        );
        assert_eq!(
            f(-0.25).checked_lambert_wm1(p, m),
            expect(
                "-2.15329236411034964916909915009298137553620648531947769588451150",
                0
            )
        );
        assert_eq!(
            f(50.).checked_lambert_w(p, m),
            expect(
                "2.8608901779822108667576269843388035369926337402433922750129044",
                0
            )
        );
        assert_eq!(
            f(-8.).checked_ei(p, m),
            expect(
                "-0.000037665622843924901772557995950752720890487846093725412141117419",
                0
            )
        );
        assert_eq!(
            f(0.5).checked_ei(p, m),
            expect(
                "0.45421990486317357992052381266280236528140555435264204516281778668",
                0
            )
        );
        assert_eq!(
            f(3.25).checked_e1(p, m),
            expect(
                "0.009516507415488778197975644280843255256116117277972316439725546196",
                0
            )
        );
        assert_eq!(
            f(4096.).checked_ei(p, m),
            expect(
                "0.606777641243395780769551449598846069250750775122341919333574",
                5898
            )
        );
        assert_eq!(
            f(4096.).checked_e1(p, m),
            expect(
                "0.824025236629432678205238126447591693982174797606952692180299",
                -5921
            )
        );
        assert_eq!(
            f(-8.).checked_fresnel_c(p, m),
            expect(
                "-0.49980218037719713555698386025998493803712083601851981361142766108",
                0
            )
        );
        assert_eq!(
            f(-8.).checked_fresnel_s(p, m),
            expect(
                "-0.46021421439301448386198863207105243391326053807603154529565065959",
                0
            )
        );
        assert_eq!(
            f(120.125).checked_fresnel_c(p, m),
            expect(
                "0.999870057087135844704390540685933952897651241473208879333839",
                -1
            )
        );
        assert_eq!(
            f(120.125).checked_fresnel_s(p, m),
            expect(
                "0.502649025507183187132995191704001478598406730017825453836193",
                0
            )
        );
    }
}

#[test]
fn domain_endpoints_and_branches() {
    assert_eq!(f(0.).checked_lambert_wm1(64, Nearest), Err(Error::Domain));
    assert_eq!(f(1.).checked_lambert_wm1(64, Nearest), Err(Error::Domain));
    assert_eq!(f(-1.).checked_lambert_w(64, Nearest), Err(Error::Domain));
    assert_eq!(f(0.).checked_ei(64, Nearest), Err(Error::Domain));
    assert_eq!(f(-1.).checked_e1(64, Nearest), Err(Error::Domain));
    assert_eq!(f(1.).checked_fresnel_s(0, Nearest), Err(Error::Domain));
    assert_eq!(
        Float::nan(3).checked_fresnel_c(64, Nearest),
        Err(Error::Domain)
    );
    assert!(
        f(-0.)
            .checked_lambert_w(64, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert!(
        f(-0.)
            .checked_fresnel_s(64, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    let tiny = Float::from_int_exp(&Int::ONE, -1000, 64, Nearest);
    assert_eq!(tiny.checked_lambert_w(64, TowardZero), Ok(tiny.next_down()));
    assert_eq!(
        tiny.neg().checked_lambert_w(64, AwayFromZero),
        Ok(tiny.next_up().neg())
    );
    let edge = -f(-1.).exp(96, TowardNegative);
    let l = edge.checked_lambert_wm1(96, Nearest).unwrap();
    let h = edge.checked_lambert_w(96, Nearest).unwrap();
    assert!(l < f(-1.) && h > f(-1.));
    assert_eq!(
        edge.next_down().checked_lambert_w(96, Nearest),
        Err(Error::Domain)
    );
}
