//! mpmath 1.4.1 at 105 decimal places. At 1 the residue and constant
//! term use independent digamma and generalized Stieltjes sums over a/q.
//! Elsewhere use zeta(s) * dirichlet(s,chi) and numerical differentiation.
#![cfg(feature = "lfunctions")]

use RoundingMode::*;
use puremp::{Complex, Error, Float, Rational, RoundingMode, lfunctions::QuadraticZeta};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];
const P: u64 = 121;
fn value(s: &str, mode: RoundingMode) -> Float {
    Float::from_rational(&s.parse::<Rational>().unwrap(), P, mode)
}
fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(x, 64, Nearest),
        Float::from_f64(y, 64, Nearest),
    )
}

#[test]
fn pole_data() {
    let references = [
        (
            -4,
            "0.785398163397448309615660845819875721049292349843776455243736148076954102",
            "0.646245439894813304266473396845792790022012912963157729330386246992983011",
            "0.822825249678847032995328716261464949475693118894850218393815613037090956",
        ),
        (
            5,
            "0.430408940964004038889433232950605425424570682540289654757006103992561215",
            "0.604679430068863694048828557118297000888439213881410396935495608969518732",
            "1.40489514161703774859755907975977607779602328861489255345108251801462089",
        ),
        (
            8,
            "0.623225240140230513394020080250568002650695312346567252898714776096170005",
            "0.753685372877378771215387584204532774048938921378207835797349161486637617",
            "1.2093306309413811866402642409354709733470090905931545601157821058521739",
        ),
        (
            -3,
            "0.604599788078072616864692752547385244094688749364246858523294978462707727",
            "0.571647455643412055338547278782691115617387541579588473404797950535244693",
            "0.945497280871680703239749994158189073590923645932675197138163232639194868",
        ),
    ];
    for (d, r, f, g) in references {
        let k = QuadraticZeta::new(d).unwrap();
        for m in MODES {
            assert_eq!(k.checked_residue(P, m), Ok(value(r, m)));
            assert_eq!(k.checked_finite_part(P, m), Ok(value(f, m)));
            assert_eq!(k.checked_euler_kronecker(P, m), Ok(value(g, m)));
            assert_eq!(
                k.checked_residue(P, m),
                k.character().checked_l(&z(1., 0.).re, P, m)
            );
        }
    }
}

#[test]
fn positive_residues_from_independent_digamma_sums() {
    // mpmath at 92 decimal places, −∑ χ(a) ψ(a/q) / q. The
    // largest conductor exceeds the Euler–Maclaurin term budget.
    let one = Float::from_f64(1., 1, Nearest);
    for (d, reference) in [
        (
            12,
            "0.7603459963009463475310942548804058242016277309471764270205706702600551226549107530285",
        ),
        (
            24,
            "0.9358813101035701104869091592664068516533568855377713480466697048389909387585423200153",
        ),
        (
            40,
            "1.150086522848370894322182644228422131788393291649251768300476050160726100240987094757",
        ),
        (
            65,
            "1.377516009735442381231006952298113727422606219295197281097302701720028890948948998727",
        ),
        (
            401,
            "1.842450309225763264251009248897402932907935666933820017857975071849072357761546838227",
        ),
        (
            4093,
            "0.7598800076053195807822279282833372109299838719199382358243133567013175963942540530805",
        ),
        (
            16381,
            "1.330200268317190256174102764558896392684671846624850145808389430098391277585871413157",
        ),
        (
            65521,
            "4.45826732207731080194622758676643702107440232723016724390430276284561330444674519576",
        ),
    ] {
        let k = QuadraticZeta::new(d).unwrap();
        let r = reference.parse::<Rational>().unwrap();
        for mode in MODES {
            for p in [1, 193] {
                let expected = Float::from_rational(&r, p, mode);
                assert_eq!(
                    k.checked_residue(p, mode),
                    Ok(expected.clone()),
                    "D={d}, p={p}, {mode:?}"
                );
                assert_eq!(k.character().checked_l(&one, p, mode), Ok(expected));
            }
        }
    }
}

#[test]
fn induced_quadratic_values_at_one() {
    let one = Float::from_f64(1., 1, Nearest);
    let even = QuadraticZeta::new(5)
        .unwrap()
        .character()
        .induce(15)
        .unwrap();
    let odd = QuadraticZeta::new(-4)
        .unwrap()
        .character()
        .induce(20)
        .unwrap();
    // L(1, χ₅) times (1 + 1/3) and L(1, χ_{−4}) times (1 − 1/5).
    let l5 = "0.430408940964004038889433232950605425424570682540289654757006103992561215";
    let expected = l5.parse::<Rational>().unwrap().mul(&"4/3".parse().unwrap());
    for m in MODES {
        assert_eq!(
            even.checked_l(&one, P, m),
            Ok(Float::from_rational(&expected, P, m))
        );
        assert_eq!(
            odd.checked_l(&one, P, m),
            Ok(value(
                "0.62831853071795864769252867665590057683943387987502116419498891846156328",
                m
            ))
        );
    }
}

#[test]
fn complex_references() {
    let s = z(1.25, 0.75);
    let references = [
        (
            -4,
            [
                (
                    "0.991777130739338810722115154229647920691180849314412054850092602695800391",
                    "-0.88145298032991122573178788087612915148662462351295441473097741350078482",
                ),
                (
                    "1.08410311033857298356732898398006341192352596387228635575117795851449792",
                    "0.72812347142380413297326008713081621014069496489868641335365419439679402",
                ),
                (
                    "-0.0443312651699633321256383915478280047141292785230559508382321469246680176",
                    "-0.420973968379330943294439986776969470703735258627566533699417968105568699",
                ),
                (
                    "0.242339265359619072118827291505523827860117242793388169060701625424965895",
                    "0.0276854093893119935911334031014679311862691881592268443659216633680703274",
                ),
            ],
        ),
        (
            5,
            [
                (
                    "0.828536430088049500270669919294205238182123256312785563378897168859576732",
                    "-0.411990226560525370754952549786453535568741679094235941834174952486774291",
                ),
                (
                    "0.689896970486329018599895944717838863914209536078903182453256834135626191",
                    "0.371515560922311501464860863598889610290592315928363205040924516600455775",
                ),
                (
                    "-0.0849029834535100525384173067453750938088569081333885536197748398243701296",
                    "-0.810150321024551415023337580727081975288445511222251773858807909234159326",
                ),
                (
                    "0.466322428507998927517929552502155497825857713579190191998051303922260887",
                    "0.0535108619354695223250574625466117566435736780777504103212276412530617179",
                ),
            ],
        ),
    ];
    for (d, values) in references {
        let k = QuadraticZeta::new(d).unwrap();
        for m in MODES {
            let [a, b, c, x] = values.map(|(u, v)| Complex::new(value(u, m), value(v, m)));
            assert_eq!(k.checked_complex_zeta(&s, P, m), Ok(a));
            assert_eq!(k.checked_complex_zeta_derivative(&s, P, m), Ok(b));
            assert_eq!(k.checked_completed_zeta(&s, P, m), Ok(c.clone()));
            assert_eq!(k.checked_xi(&s, P, m), Ok(x.clone()));
            let reflected = z(-0.25, -0.75);
            assert_eq!(k.checked_completed_zeta(&reflected, P, m), Ok(c));
            assert_eq!(k.checked_xi(&reflected, P, m), Ok(x));
        }
    }
}

#[test]
fn real_arguments() {
    let s = z(2., 0.);
    for (d, a, b, c, x) in [
        (
            -4,
            "1.5067030099229850308865650481820713959854477018134310309947455997292163",
            "-0.724567011797487292071472570901387669989144139335232307971600060943184284",
            "0.305321864725739671684867838310794703591383124760557378088832706540587673",
            "0.305321864725739671684867838310794703591383124760557378088832706540587673",
        ),
        (
            5,
            "1.16167119561863854975858263633205891313267712990123200553919784430101843",
            "-0.328741451493611858587858111582621900675027672246056333664163247968692299",
            "0.588509502716450808275835979802136689716872059877455719951764501804731337",
            "0.588509502716450808275835979802136689716872059877455719951764501804731337",
        ),
    ] {
        let k = QuadraticZeta::new(d).unwrap();
        for m in MODES {
            assert_eq!(k.checked_zeta(&s.re, P, m), Ok(value(a, m)));
            assert_eq!(k.checked_zeta_derivative(&s.re, P, m), Ok(value(b, m)));
            assert_eq!(k.checked_completed_zeta(&s, P, m).unwrap().re, value(c, m));
            assert_eq!(k.checked_xi(&s, P, m).unwrap().re, value(x, m));
            for n in 0..=6 {
                let x = z(-(n as f64), 0.);
                assert_eq!(
                    k.checked_zeta(&x.re, P, m),
                    Ok(Float::from_rational(
                        &k.zeta_at_nonpositive(n).unwrap(),
                        P,
                        m
                    ))
                );
                if d > 0 && n > 0 && n % 2 == 0 {
                    assert!(k.checked_zeta_derivative(&x.re, P, m).unwrap().is_zero());
                }
            }
        }
        assert_eq!(
            k.checked_completed_zeta(&z(-2., 0.), P, Nearest),
            k.checked_completed_zeta(&z(3., 0.), P, Nearest)
        );
    }
}

#[test]
fn endpoints_and_symmetry() {
    for d in [-4, -3, 5, 8] {
        let k = QuadraticZeta::new(d).unwrap();
        let a = z(0., 0.);
        let b = z(1., 0.);
        let center = z(0.5, 3.);
        let v = k.checked_xi(&a, P, Nearest).unwrap();
        assert_eq!(k.checked_xi(&b, P, Nearest), Ok(v.clone()));
        if d < 0 {
            assert_eq!(v.re, k.checked_zeta(&a.re, P, Nearest).unwrap().neg());
        }
        assert!(
            k.checked_completed_zeta(&center, P, Nearest)
                .unwrap()
                .im
                .is_zero()
        );
        assert!(k.checked_xi(&center, P, Nearest).unwrap().im.is_zero());
        assert_eq!(k.checked_completed_zeta(&a, P, Nearest), Err(Error::Domain));
        assert_eq!(k.checked_completed_zeta(&b, P, Nearest), Err(Error::Domain));
        assert_eq!(k.checked_zeta(&b.re, P, Nearest), Err(Error::Domain));
        assert_eq!(
            k.checked_zeta_derivative(&b.re, P, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(k.checked_finite_part(0, Nearest), Err(Error::Domain));
        assert_eq!(k.checked_residue(8192, Nearest), Err(Error::ResourceLimit));
        assert_eq!(
            k.checked_complex_zeta(&z(1., 65537.), P, Nearest),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
fn tiny_vertical_displacements() {
    // Independent high-precision ζ(s) dirichlet(s,χ) evaluations
    // at t=2^−196 and 2^−236 agree on these scaled limits.
    let t = Float::from_f64(1., 53, Nearest)
        .checked_ldexp(-12000)
        .unwrap();
    let a = Complex::new(Float::zero(1), t.clone());
    let b = Complex::new(Float::from_f64(1., 1, Nearest), t);
    for (d, at_zero, derivative, completed, xi) in [
        (
            -4,
            (
                "-0.25",
                "-0.65526646295575475912613754165236433397580379470390503056124124991923000922",
            ),
            (
                "0.78539816339744830961566084581987572104929234984377645524373614807695410157",
                "-0.03686364671971938337326833475761350461981333691082329485377622213991687459",
            ),
            (
                "-0.44956015053604300087730536258699809660688051498019247596278734665995727011",
                "-0.5",
            ),
            (
                "0.25",
                "0.02521992473197849956134731870650095169655974250990376201860632667002136495",
            ),
        ),
        (
            5,
            (
                "0.43690482578357203240295287826282728416356946633118913536533347747484726589",
                "-0.24060591252980172374887945671218421156759216719283025983050908442008193380",
            ),
            (
                "0.43040894096400403888943323295060542542457068254028965475700610399256121546",
                "-0.05131166762472079170152071087799193574120456557929108555130949430173708524",
            ),
            (
                "-0.86485873603657881655531602555101189086689224540087207267516850846448192963",
                "-0.96242365011920689499551782684873684627036866877132103932203633768032773522",
            ),
            (
                "0.48121182505960344749775891342436842313518433438566051966101816884016386761",
                "0.04878245704131403922010090064886247770173821168522448332343391460792290279",
            ),
        ),
    ] {
        let k = QuadraticZeta::new(d).unwrap();
        for m in MODES {
            let plain = k.checked_complex_zeta(&a, P, m).unwrap();
            let slope = k.checked_complex_zeta_derivative(&b, P, m).unwrap();
            let lambda = k.checked_completed_zeta(&b, P, m).unwrap();
            let entire = k.checked_xi(&b, P, m).unwrap();
            assert_eq!(
                k.checked_completed_zeta(&a.conj(), P, m),
                Ok(lambda.clone())
            );
            assert_eq!(k.checked_xi(&a.conj(), P, m), Ok(entire.clone()));
            let scaled = |x: &str, e| value(x, m).checked_ldexp(e).unwrap();
            // At D=−4 all three dyadic leading components become
            // strictly smaller in magnitude for these nonzero heights.
            let above = |x: &str| {
                let v = value(x, m);
                if d == -4 && matches!(m, TowardPositive | TowardZero) {
                    v.next_up()
                } else {
                    v
                }
            };
            assert_eq!(
                plain
                    .re
                    .checked_ldexp(if d < 0 { 0 } else { 24000 })
                    .unwrap(),
                above(at_zero.0)
            );
            assert_eq!(plain.im, scaled(at_zero.1, -12000));
            assert_eq!(slope.re, scaled(derivative.0, 24000));
            assert_eq!(slope.im, scaled(derivative.1, -12000));
            assert_eq!(lambda.re, value(completed.0, m));
            assert_eq!(lambda.im.checked_ldexp(-12000).unwrap(), above(completed.1));
            let real = value(xi.0, m);
            assert_eq!(
                entire.re,
                if d == -4 && matches!(m, TowardNegative | TowardZero) {
                    real.next_down()
                } else {
                    real
                }
            );
            assert_eq!(entire.im, scaled(xi.1, -12000));
        }
    }
}
