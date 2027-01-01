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
        f(65537.).checked_hardy_z(53, Nearest),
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

#[test]
fn derivative_of_hardy_z() {
    for (x, v) in [
        (
            0.125,
            "0.62319063825736558667275654948188129924076265102622900776790241721417322802377",
        ),
        (
            14.125,
            "0.791887100004178159443849074885161821706059417417913100795404131636669005085204",
        ),
        (
            14.25,
            "0.807339209912173025574516727510785682919846869774698246417792579730515009175014",
        ),
        (
            64.,
            "2.37535944547695330618982258096665929716527492649704930182736334128443981670514",
        ),
        (
            -1024.,
            "-0.384946273110290402817938825002550534718425716690833062363536183577593875828303",
        ),
    ] {
        for (p, m) in [
            (13, TowardNegative),
            (39, TowardZero),
            (83, TowardPositive),
            (97, AwayFromZero),
            (139, Nearest),
        ] {
            assert_eq!(
                f(x).checked_hardy_z_derivative(p, m),
                Ok(reference(v, p, m))
            );
        }
    }
    for x in [0., -0.] {
        let y = f(x).checked_hardy_z_derivative(53, Nearest).unwrap();
        assert!(y.is_zero());
        assert_eq!(y.is_sign_negative(), x.is_sign_negative());
    }
    let h = Float::from_int_exp(&Int::ONE, -12000, 64, Nearest);
    let v = h.checked_hardy_z_derivative(113, Nearest).unwrap();
    assert_eq!(
        v.checked_ldexp(12000).unwrap(),
        reference(
            "5.47176973965417296855317445351772305278128144169573309892241770831344391896529",
            113,
            Nearest
        )
    );
}

const XI_SLOPE_ONE: &str =
    "0.01154785448306051690715512395324764581096606357602537976269603610648567823836228999";

#[test]
fn derivative_and_reflection() {
    for (x, y, real, imag) in [
        (1., 0., XI_SLOPE_ONE, "0"),
        (0.5, 0., "0", "0"),
        (
            0.5,
            14.125,
            "0",
            "0.001398360536401611153899573378241990343689925308892342609367814597981151689557204211",
        ),
        (
            -2.,
            0.,
            "-0.06565338350577613051056776848576336697546994559255567505515985927371764765367421431",
            "0",
        ),
        (
            -2.25,
            1.5,
            "-0.06298291479739189081599607610128363694829527247519382242069960465407231531374473245",
            "0.05046463257754085606060631988675269837068382041678079424622634682633508691490550084",
        ),
        (
            1.,
            1. / 1024.,
            "0.01154785377068891690517396571843933957290169782206546298199047326944261303668556048",
            "0.00002279674223761753970530981566969324411364024786530060781804897458585068618506758024",
        ),
    ] {
        let s = Complex::new(f(x), f(y));
        let reflected = Complex::new(f(1. - x), f(-y));
        for (p, m) in [
            (1, TowardNegative),
            (57, TowardZero),
            (89, TowardPositive),
            (115, AwayFromZero),
            (151, Nearest),
        ] {
            let v = Complex::new(reference(real, p, m), reference(imag, p, m));
            assert_eq!(s.checked_riemann_xi_derivative(p, m), Ok(v.clone()));
            if y == 0. {
                assert_eq!(f(x).checked_riemann_xi_derivative(p, m), Ok(v.re.clone()));
            }
            let opposite = match m {
                TowardNegative => TowardPositive,
                TowardPositive => TowardNegative,
                _ => m,
            };
            assert_eq!(
                reflected.checked_riemann_xi_derivative(p, opposite),
                Ok(v.neg())
            );
        }
    }
    assert_eq!(
        f(0.5).checked_riemann_xi_derivative(0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(257.).checked_riemann_xi_derivative(53, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn derivative_at_tiny_displacements() {
    let p = 109;
    let t = f(1.).checked_ldexp(-12000).unwrap();
    // The changes in the real part and in Im ξ′(x+it)/t are O(t²).
    let endpoint =
        "0.02334386453422618313488235688581048104526888044078135299348696644526116274679696134";
    let center =
        "0.02297194431514543753524987649763217026459301383758906349914462216518363185889255381";
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let opposite = match mode {
            TowardNegative => TowardPositive,
            TowardPositive => TowardNegative,
            _ => mode,
        };
        for (x, re, im) in [
            (0., reference(XI_SLOPE_ONE, p, opposite).neg(), endpoint),
            (0.5, Float::zero(p), center),
            (1., reference(XI_SLOPE_ONE, p, mode), endpoint),
        ] {
            let y = Complex::new(f(x), t.clone())
                .checked_riemann_xi_derivative(p, mode)
                .unwrap();
            assert_eq!(y.re, re);
            assert_eq!(y.im.checked_ldexp(12000).unwrap(), reference(im, p, mode));
        }
    }
}

#[test]
fn joint_hardy_values() -> puremp::Result<()> {
    for t in [-123.25, -0., 0., 14.134725141734695, 700.] {
        let t = f(t);
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
            TowardZero,
        ] {
            let (z, d) = t.checked_hardy_z_and_derivative(80, mode)?;
            assert_eq!(z, t.checked_hardy_z(80, mode)?);
            assert_eq!(d, t.checked_hardy_z_derivative(80, mode)?);
            if t.is_zero() {
                assert_eq!(d.is_sign_negative(), t.is_sign_negative());
            }
        }
    }
    assert_eq!(
        f(65537.).checked_hardy_z_and_derivative(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        f(0.).checked_hardy_z_and_derivative(0, Nearest),
        Err(Error::Domain)
    );
    Ok(())
}

#[test]
fn upper_hardy_band() -> puremp::Result<()> {
    let p = 120;
    for mode in [
        Nearest,
        TowardPositive,
        TowardNegative,
        TowardZero,
        AwayFromZero,
    ] {
        let (z, d) = f(4096.).checked_hardy_z_and_derivative(p, mode)?;
        assert_eq!(
            z,
            reference(
                "4.13890964925169321951829347933196886812282378288756042511415",
                p,
                mode
            )
        );
        assert_eq!(
            d,
            reference(
                "-5.838101425543326827944464627654110866325383815794202673878275",
                p,
                mode
            )
        );
    }
    Ok(())
}
