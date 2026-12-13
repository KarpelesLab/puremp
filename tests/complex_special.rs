//! Conjugation, axes, and independent componentwise rounding checks.
#![cfg(all(feature = "float", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int,
    RoundingMode::{self, *},
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardPositive,
    TowardNegative,
    TowardZero,
    AwayFromZero,
];
fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}
fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(f(x), f(y))
}
fn rounded(s: &str, m: RoundingMode) -> Float {
    Float::eval(s, 195, Nearest).unwrap().round(113, m)
}

#[test]
fn independent_components() {
    // mpmath 1.4.1 at 115 decimal digits, rounded to 113 binary bits.
    for (x, y, n, expected) in [
        (
            1.0,
            1.0,
            -3,
            [
                (
                    "1.3161512816979476448802710802436703690277065292520163781473397626225",
                    "0.19045346923783468628410886196916244243777730975071473134589817002998",
                ),
                (
                    "-0.31615128169794764488027108024367036902770652925201637814733976262254",
                    "-0.19045346923783468628410886196916244243777730975071473134589817002998",
                ),
                (
                    "0.19045346923783468628410886196916244243777730975071473134589817002998",
                    "1.3161512816979476448802710802436703690277065292520163781473397626225",
                ),
                (
                    "0.99037309232236138893394711830657652341264609956353796141742454831163",
                    "-0.63887305156444329311770574651896777892909701829014881303629697332082",
                ),
                (
                    "0.036205278008366744982369004261917656763085580998897927300357207254783",
                    "-0.046607480311600588342165302171418018344507889141811910958161974914445",
                ),
                (
                    "-0.046607480311600588342165302171418018344507889141811910958161974914445",
                    "0.036205278008366744982369004261917656763085580998897927300357207254783",
                ),
            ],
        ),
        (
            -0.25,
            1.5,
            5,
            [
                (
                    "-2.3866583237288339144417741717933466549003533960761378103140763012582",
                    "3.6560874289131533555205798405428370539816769175703203686350243811514",
                ),
                (
                    "3.3866583237288339144417741717933466549003533960761378103140763012582",
                    "-3.6560874289131533555205798405428370539816769175703203686350243811514",
                ),
                (
                    "-0.027550350460733097561292844682484551927115211472517016635318351863638",
                    "0.97707589253715447627128958072109381534929479710675595863790118390559",
                ),
                (
                    "-5.419965632045762148917334919062122461860124021503105051336447496624",
                    "5.4986783760472952776980787300752411729036901962314953814121253220581",
                ),
                (
                    "-0.0017519993125733236939991531563532641574506543701720165339872737515141",
                    "0.0015187382658920713725290692679564005008553879027453859983004195490151",
                ),
                (
                    "-0.0013781002953351775915859968428234960920499946899247962277588987110557",
                    "0.0013543839340463401032430518505198419004067117338237429198308258654027",
                ),
            ],
        ),
        (
            6.0,
            -0.375,
            0,
            [
                (
                    "1.0000000000000000037335193436439080617852031432817976026618744838478",
                    "0.000000000000000024440907740272464952456886349597066694801706669140556491913684096552",
                ),
                (
                    "-0.0000000000000000037335193436439080617852031432817976026618744838478099373267070367818",
                    "-0.000000000000000024440907740272464952456886349597066694801706669140556491913684096552",
                ),
                (
                    "-97393334721057.230956593207849276060843323193986197333883923617449603",
                    "343001612654126.27558214671506023476749550035279202964143248836599103",
                ),
                (
                    "0.084188373059819847148568069608742331148467791823728949737063281046734",
                    "0.0054185418911053069405527334629701082244159878037479530246947632592109",
                ),
                (
                    "0.16466418836765995993160815508795197575112297608490150085360051308469",
                    "-0.10584400305505107409469202147088915072098069565268566113786410168918",
                ),
                (
                    "63.267424651774839928007619782149752902399796897774849653418368646382",
                    "-22.535597103646432659299730885429329877334384413048586527646294023796",
                ),
            ],
        ),
    ] {
        let input = z(x, y);
        for m in MODES {
            let result = [
                input.checked_erf(113, m),
                input.checked_erfc(113, m),
                input.checked_erfi(113, m),
                input.checked_dawson(113, m),
                input.checked_bessel_j(n, 113, m),
                input.checked_bessel_i(n, 113, m),
            ];
            for (i, (re, im)) in expected.iter().enumerate() {
                let want = Complex::new(rounded(re, m), rounded(im, m));
                assert_eq!(result[i], Ok(want), "z={input} i={i} mode={m:?}");
            }
        }
    }
}

#[test]
fn axes_and_orders() {
    for m in MODES {
        let a = z(-0., 1.);
        let b = z(1., -0.);
        assert!(a.checked_erf(113, m).unwrap().re.is_sign_negative());
        assert_eq!(
            a.checked_erfi(113, m).unwrap().im,
            f(1.).checked_erf(113, m).unwrap()
        );
        assert_eq!(
            a.checked_erf(113, m).unwrap().im,
            rounded(
                "1.650425758797542876025337729561362443895679874874022900679384900407",
                m
            )
        );
        assert_eq!(
            b.checked_erfi(113, m).unwrap().re,
            a.checked_erf(113, m).unwrap().im
        );
        assert_eq!(a.checked_erfc(113, m).unwrap().re, f(1.));
        assert!(b.checked_erf(113, m).unwrap().im.is_sign_negative());
        assert!(!b.checked_erfc(113, m).unwrap().im.is_sign_negative());
        assert_eq!(
            b.checked_dawson(113, m).unwrap().re,
            f(1.).checked_dawson(113, m).unwrap()
        );
        let flip = match m {
            TowardPositive => TowardNegative,
            TowardNegative => TowardPositive,
            _ => m,
        };
        for n in -5i64..=5 {
            let direction = if n.rem_euclid(4) >= 2 { flip } else { m };
            for (answer, axis) in [
                (
                    a.checked_bessel_i(n, 113, m),
                    f(1.).checked_bessel_j(n, 113, direction),
                ),
                (
                    a.checked_bessel_j(n, 113, m),
                    f(1.).checked_bessel_i(n, 113, direction),
                ),
            ] {
                let value = axis.unwrap();
                let value = if n.rem_euclid(4) >= 2 {
                    value.neg()
                } else {
                    value
                };
                let want = if n % 2 == 0 {
                    Complex::new(value, f(0.))
                } else {
                    Complex::new(f(0.), value)
                };
                assert_eq!(answer, Ok(want));
            }
        }
    }
}
#[test]
fn limits_and_tiny_corrections() {
    let t = Float::from_int_exp(&Int::ONE, -10000, 53, Nearest);
    let a = Complex::new(t.clone(), t.clone());
    // D(z) = z - 2 z³/3 + ... and (t+it)³ = 2t³(-1+i).
    assert_eq!(
        a.checked_dawson(53, TowardPositive),
        Ok(Complex::new(t.next_up(), t.clone()))
    );
    assert_eq!(
        a.checked_dawson(53, TowardNegative),
        Ok(Complex::new(t.clone(), t.next_down()))
    );
    assert_eq!(
        a.checked_erfc(53, TowardNegative).unwrap().re,
        f(1.).next_down()
    );
    assert_eq!(
        Complex::new(f(0.), t.clone())
            .checked_dawson(53, TowardPositive)
            .unwrap()
            .im,
        t.next_up()
    );
    assert_eq!(z(1., 1.).checked_erfc(0, Nearest), Err(Error::Domain));
    assert_eq!(
        z(32., 1.).checked_erf(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        z(1., 0.).checked_bessel_i(i64::MIN, 53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        z(0., f64::INFINITY).checked_erfi(53, Nearest),
        Err(Error::Domain)
    );
}
