//! Spherical Bessel and integer-order Struve regression vectors.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn rounded_values() {
    // mpmath 1.4.1 at 96 decimal digits. Reference spherical values use
    // √(π/(2x)) times cylindrical Bessel functions of order n+1/2.
    for (x, n, expected) in [
        (
            0.125,
            0,
            [
                "0.997397867081821519659541669696867740702679245133434063084117717",
                "-7.937581337834632425192775262306006956346618437892810107751277578",
                "1.002606201928923655856460338330972545373993227018123536570042867",
                "11.08978314390204933890616301250731117276094956353729206750474768",
                "0.07943940253295662487596845880332114494890330254042486006544107767",
                "0.07971571325311501494471876311872724102000347056725207874609044405",
            ],
        ),
        (
            0.375,
            7,
            [
                "0.0000000005123457324011187983299244453871786411306553822945756479647422493",
                "-347430394.5247695045265270582086018809961227809068396470426168607",
                "0.0000000005166014644899662298935431738643040803431579715663158554290615191",
                "539870734.5767655324814063881592795121528679599569252929659372333",
                "0.0000000001224824256021497020877598091356936857844519226802243598012304229",
                "0.0000000001231597459609628772818234959576442073815206690419437626539365764",
            ],
        ),
        (
            2.75,
            4,
            [
                "0.04250116083787304564457957353529082788313469764930672184689363262",
                "-1.242836455008759329003281326876606901399408097677645913133821852",
                "0.08461825131102170554508451159705181991547298346820996611850699527",
                "0.6379826309915380908424532972759573534739586098456406627840499612",
                "0.08430304326588686422080011546008202229741397024512128494193182025",
                "0.1332723298482709328926801726000207312555400903672302599641599736",
            ],
        ),
        (
            17.0,
            3,
            [
                "0.004441175990428991198984660313112893184266952857753734237080204636",
                "-0.05928084308480107937430674819282792865823262460449241233725228471",
                "494401.30903888980589198657374622537988562477051112280416015146",
                "0.000000005385620840143198890514822676754398155817757493409971956927909445",
                "12.34368829820147297836704170348575315224010994681867131288472148",
                "1793741.00320417875629731618253825333542883927413475133205667343",
            ],
        ),
        (
            60.0,
            6,
            [
                "0.0102490432527882102244058365803142983640103754134729630483367519",
                "-0.01320488080172597056061937287542250370114575627941710858957919967",
                "668884613523717054135002.5283160011394703639909168832124681155177",
                "3.242772127861987881918581668607721319965397813985499311927018592e-28",
                "47769.06300514404501440131439348379001033305442478858787325224467",
                "4356477655966133058483943.72325217498690047856402699368950850375",
            ],
        ),
    ] {
        for m in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            let x = f(x);
            let values = [
                x.checked_spherical_bessel_j(n, 109, m),
                x.checked_spherical_bessel_y(n, 109, m),
                x.checked_spherical_bessel_i(n, 109, m),
                x.checked_spherical_bessel_k(n, 109, m),
                x.checked_struve_h(n.into(), 109, m),
                x.checked_struve_l(n.into(), 109, m),
            ];
            for (i, v) in values.into_iter().enumerate() {
                assert_eq!(
                    v,
                    Float::eval(expected[i], 192, Nearest).map(|x| x.round(109, m)),
                    "x={x:?}, n={n}, m={m:?}, i={i}"
                );
            }
        }
    }
}

#[test]
fn signed_orders_and_parity() {
    for (n, h, l) in [
        (-7, 1819.8660825325487, 1655.405436857435),
        (-3, 1.4868614515046183, 1.092101665186809),
        (-2, 0.697618639334189, 0.15475817237928383),
        (-1, 0.3380815400495343, 1.0043121678883526),
        (0, -0.6659839931489991, -0.9428454783480155),
        (1, 0.29853823231804705, 0.3676923955207714),
        (2, -0.07693541704636836, -0.08927940702828903),
        (6, -2.16979352333936e-05, -2.3258255178642363e-05),
    ] {
        assert_eq!(f(-1.25).checked_struve_h(n, 53, Nearest), Ok(f(h)));
        assert_eq!(f(-1.25).checked_struve_l(n, 53, Nearest), Ok(f(l)));
    }
    for n in 0..=5 {
        let x = f(3.);
        for (a, b, odd) in [
            (
                x.checked_spherical_bessel_j(n, 70, Nearest),
                x.neg().checked_spherical_bessel_j(n, 70, Nearest),
                true,
            ),
            (
                x.checked_spherical_bessel_y(n, 70, Nearest),
                x.neg().checked_spherical_bessel_y(n, 70, Nearest),
                false,
            ),
            (
                x.checked_spherical_bessel_i(n, 70, Nearest),
                x.neg().checked_spherical_bessel_i(n, 70, Nearest),
                true,
            ),
        ] {
            let a = a.unwrap();
            assert_eq!(b.unwrap(), if (n % 2 != 0) == odd { a.neg() } else { a });
        }
    }
}
#[test]
fn endpoints_and_tiny_values() {
    let z = f(-0.);
    assert!(
        z.checked_spherical_bessel_j(3, 67, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert_eq!(z.checked_spherical_bessel_i(0, 67, Nearest), Ok(f(1.)));
    assert_eq!(
        z.checked_spherical_bessel_y(2, 67, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        z.checked_spherical_bessel_k(2, 67, Nearest),
        Err(Error::Domain)
    );
    assert!(
        z.checked_struve_h(0, 67, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert_eq!(
        z.checked_struve_l(-1, 53, Nearest),
        Ok(f(core::f64::consts::FRAC_2_PI))
    );
    assert_eq!(z.checked_struve_h(-3, 67, Nearest), Err(Error::Domain));
    assert_eq!(
        f(1.).checked_struve_l(i64::MIN, 67, Nearest),
        Err(Error::ResourceLimit)
    );
    let t = Float::from_int_exp(&Int::ONE, -20000, 53, Nearest);
    assert_eq!(
        t.checked_spherical_bessel_j(0, 53, TowardNegative),
        Ok(f(1.).next_down())
    );
    assert_eq!(
        t.checked_spherical_bessel_i(0, 53, TowardPositive),
        Ok(f(1.).next_up())
    );
    let lead = Float::from_int_exp(&Int::MINUS_ONE, 20000, 53, Nearest);
    assert_eq!(
        t.checked_spherical_bessel_y(0, 53, TowardPositive),
        Ok(lead.next_up())
    );
}
