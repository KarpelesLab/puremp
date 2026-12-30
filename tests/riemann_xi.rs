//! mpmath 1.4.1 at 125 decimal digits. Xi uses the gamma-zeta
//! product in Re(s) ≥ 1/2. Phase and Z use siegeltheta and siegelz.
#![cfg(all(feature = "float", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 64, Nearest)
}
fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn entire_and_reflected() {
    for (x, y, real, imag) in [
        (
            0.5,
            0.,
            "0.49712077818831410991277373968539771980729360955770518593323423399849552904554349",
            "0",
        ),
        (
            0.5,
            3.,
            "0.40316520725707401057402238353594009206601977873873381191984836237590029950926128",
            "0",
        ),
        (
            -2.,
            0.,
            "0.57393989404675551337522971036129920553897559282570006062454490448931619183520514",
            "0",
        ),
        (
            -2.25,
            1.5,
            "0.55241966707792738061616686085461445941504084498365922718478746307863428710500403",
            "-0.10566546871303991198385335258304503560928786804314616607688695349330925354077114",
        ),
        (
            1.,
            1. / 1024.,
            "0.49999998886877808915459102919315667997589819654097841624669911709554184267833238",
            "0.000011277201411721987671323012261019121543531134797199320092756772278317512561094223",
        ),
        (
            0.5,
            14.125,
            "0.000013523111287256027996155964076330720422217204407910085204466032349748162886775546",
            "0",
        ),
        (
            0.5,
            14.25,
            "-0.00014902326977559850238624767215927344293879431279027118052771215995606723060833216",
            "0",
        ),
    ] {
        let s = Complex::new(f(x), f(y));
        let reflected = Complex::new(f(1. - x), f(-y));
        for (p, m) in [
            (23, TowardNegative),
            (57, TowardZero),
            (89, TowardPositive),
            (115, AwayFromZero),
            (151, Nearest),
        ] {
            let v = Complex::new(reference(real, p, m), reference(imag, p, m));
            assert_eq!(s.checked_riemann_xi(p, m), Ok(v.clone()));
            assert_eq!(reflected.checked_riemann_xi(p, m), Ok(v.clone()));
            if y == 0. {
                assert_eq!(f(x).checked_riemann_xi(p, m), Ok(v.re));
            }
        }
    }
    for x in [0., 1.] {
        for m in [Nearest, TowardNegative, TowardPositive] {
            assert_eq!(f(x).checked_riemann_xi(1, m), Ok(f(0.5)));
        }
    }
}

#[test]
fn theta_and_hardy_z() {
    for (x, angle, value) in [
        (
            0.,
            "0",
            "-1.4603545088095868128894991525152980124672293310125814905428860878255305294745006",
        ),
        (
            0.125,
            "-0.3306861674003324447546064632424574366962513639920109524865565020769176075891978",
            "-1.4195538851809395138485034651310474338561822462086200515707699409263161285205512",
        ),
        (
            14.125,
            "-1.7326099235014067107151592578171631576343433952246180293335554595045286829414893",
            "-0.0077074154540681914230935756490240956498286501304367943474489116639871259550860234",
        ),
        (
            14.25,
            "-1.6817178105802592085576412617281599717913447608191525728036864786799072241147942",
            "0.09226510324016547371736782825286021459978310255847749471291013296778656790647147",
        ),
        (
            64.,
            "41.87981898618132801903324623725090706604212248393265984627562471040056681600138",
            "-2.9522786028723628283065203439336577093091170050516684877961877442643464568660979",
        ),
    ] {
        let t = f(x);
        for (p, m) in [
            (19, TowardNegative),
            (61, TowardPositive),
            (97, TowardZero),
            (117, AwayFromZero),
            (151, Nearest),
        ] {
            assert_eq!(
                t.checked_riemann_siegel_theta(p, m),
                Ok(reference(angle, p, m))
            );
            assert_eq!(t.checked_hardy_z(p, m), Ok(reference(value, p, m)));
            assert_eq!(t.neg().checked_hardy_z(p, m), Ok(reference(value, p, m)));
        }
        assert_eq!(
            t.neg().checked_riemann_siegel_theta(107, Nearest),
            Ok(reference(angle, 107, Nearest).neg())
        );
    }
    assert!(
        f(-0.)
            .checked_riemann_siegel_theta(64, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert_eq!(
        f(1024.).checked_hardy_z(96, Nearest),
        Ok(reference(
            "-8.4601367422616006625211053255478032689940971246083044010510011429687201973773522",
            96,
            Nearest
        ))
    );
    assert_eq!(
        f(1073741824.).checked_riemann_siegel_theta(96, Nearest),
        Ok(reference(
            "9640343120.1436263113469340672287656764869278955501866299733861505399767593954256",
            96,
            Nearest
        ))
    );
}

#[test]
fn tiny_shifts() {
    let p = 103;
    let h = Float::from_int_exp(&Int::ONE, -12000, p, Nearest);
    let half = f(0.5).round(p, Nearest);
    assert_eq!(
        h.checked_riemann_xi(p, TowardNegative),
        Ok(half.next_down())
    );
    assert_eq!(
        h.neg().checked_riemann_xi(p, TowardPositive),
        Ok(half.next_up())
    );
    let xi = Complex::new(f(1.), h.clone())
        .checked_riemann_xi(p, TowardNegative)
        .unwrap();
    assert_eq!(xi.re, half.next_down());
    assert_eq!(
        xi.im.checked_ldexp(12000).unwrap(),
        reference(
            "0.01154785448306051690715512395324764581096606357602537976269603610648567823836229",
            p,
            TowardNegative
        )
    );
    let angle = h.checked_riemann_siegel_theta(p, Nearest).unwrap();
    assert_eq!(
        angle.checked_ldexp(12000).unwrap(),
        reference(
            "-2.6860917096128327911164787487248711445072696258117769215844513154955472828573397",
            p,
            Nearest
        )
    );
    assert_eq!(
        h.checked_hardy_z(p, Nearest),
        f(0.).checked_hardy_z(p, Nearest)
    );
    let v = Complex::new(f(2.), h)
        .checked_riemann_xi(p, Nearest)
        .unwrap();
    assert!(!v.im.is_zero());
}

#[test]
fn limits() {
    assert_eq!(f(1.).checked_riemann_xi(0, Nearest), Err(Error::Domain));
    assert_eq!(f(f64::NAN).checked_hardy_z(42, Nearest), Err(Error::Domain));
    assert_eq!(
        f(f64::INFINITY).checked_riemann_siegel_theta(42, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(257.).checked_riemann_xi(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        f(1025.).checked_hardy_z(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        f(1073741825.).checked_riemann_siegel_theta(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        f(1.).checked_hardy_z(8193, Nearest),
        Err(Error::ResourceLimit)
    );
}
