//! Riemann–Siegel theta derivative and the increasing branch of theta.
//! References from mpmath 1.4.1 at 230 decimal digits.
#![cfg(all(feature = "float", feature = "complex"))]

use puremp::{
    Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn f(t: f64) -> Float {
    Float::from_f64(t, 53, Nearest)
}

fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn theta_slope_is_even() {
    // siegeltheta(t, derivative=1), including both signs of zero.
    for (t, value) in [
        (
            0.,
            "-2.68609170961283279111647874872487114450726962581177692158445131549554728285733969842608886361377552691685987",
        ),
        (
            0.125,
            "-2.5671506858751043759832611366278978063971302265797892148482401765850347531583305514363629805979269321245478",
        ),
        (
            6.25,
            "-0.00318356184183420117105967424506401370187124228328362403817234456072169839181430093401329452379836393944540739",
        ),
        (
            9.,
            "0.179415994467996177018943891522580651528278379697387825819927246543159070985863297814703443286510141737786031",
        ),
        (
            1024.125,
            "2.54685838116294815498782330850804308439567954806887580328167166238150176513957207652074925798997329446405688",
        ),
        (
            1073741824.,
            "9.47826917519450689946008204925893914070157084159962769961610428537426816143318127573461337774608924910900591",
        ),
    ] {
        for p in [1, 81, 257] {
            for m in MODES {
                let want = reference(value, p, m);
                for t in [f(t), f(-t)] {
                    assert_eq!(
                        t.checked_riemann_siegel_theta_derivative(p, m).unwrap(),
                        want,
                        "height {t}, precision {p}, mode {m:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn theta_slope_near_the_minimum() {
    // Adjacent multiples of 2^-224 bracketing the stationary point.
    // Values are scaled by 2^224 after rounding.
    let k: Int = "169573642804167605903082474073666848457697030963209431594450223927720"
        .parse()
        .unwrap();
    for (index, value) in [
        (
            k.clone(),
            "-0.0548287104163027762073457216291578323543456208579766062023274738958121010227353194792659928579338889218024038",
        ),
        (
            k.add_u64(1),
            "0.0248335878313085540558874002762938245886246421455451140320325872482511605351333605478744763373200488274332215",
        ),
    ] {
        let t = Float::from_int_exp(&index, -224, 227, Nearest);
        for m in MODES {
            let d = t.checked_riemann_siegel_theta_derivative(161, m).unwrap();
            assert_eq!(d.checked_ldexp(224).unwrap(), reference(value, 161, m));
        }
    }
}

#[test]
fn theta_slope_limits() {
    let slope = |x: f64, p| f(x).checked_riemann_siegel_theta_derivative(p, Nearest);
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(slope(x, 80), Err(Error::Domain));
    }
    assert_eq!(slope(1., 0), Err(Error::Domain));
    assert_eq!(slope(1., 8161), Err(Error::ResourceLimit));
    assert_eq!(slope(-1073741825., 80), Err(Error::ResourceLimit));
    let tiny = f(1.).checked_ldexp(-12000).unwrap();
    assert_eq!(
        tiny.checked_riemann_siegel_theta_derivative(113, Nearest),
        slope(0., 113)
    );
    let extreme = f(1.).checked_ldexp(-65536).unwrap();
    assert_eq!(
        extreme.checked_riemann_siegel_theta_derivative(80, Nearest),
        Err(Error::ResourceLimit)
    );
}

const LAST: i64 = 3_068_616_521;

fn phase_target(n: i64, p: u64) -> (Float, Float) {
    let pi = |m| Float::checked_pi(p, m).unwrap();
    if n == -1 {
        (pi(TowardPositive).neg(), pi(TowardNegative).neg())
    } else {
        let k = Float::from_int(&Int::from(n), p, Nearest);
        let product = |m| k.checked_mul(&pi(m), p, m).unwrap();
        (product(TowardNegative), product(TowardPositive))
    }
}

#[test]
fn increasing_branch_bounds() {
    // These directed inequalities establish the constants used by
    // the root enclosure, including the final admissible index.
    let p = 80;
    let left = f(9.);
    let right = f(1073741824.);
    let theta = |t: &Float, m| t.checked_riemann_siegel_theta(p, m).unwrap();
    assert!(theta(&left, TowardPositive) < phase_target(-1, p).0);
    assert!(
        left.checked_riemann_siegel_theta_derivative(p, TowardNegative)
            .unwrap()
            > f(0.125)
    );
    assert!(theta(&right, TowardNegative) > phase_target(LAST, p).1);
    assert!(theta(&right, TowardPositive) < phase_target(LAST + 1, p).0);
}

#[test]
fn gram_references() {
    // mpmath.grampoint(n), including both ends of the supported range.
    for (n, value) in [
        (
            -1,
            "9.66690805613019214126153552310223221303114248644214298690345304433459720723269014447023567545525849696313375",
        ),
        (
            0,
            "17.8455995404108608168263384125190970356932874336964523921181148594816870092016095211751340408488208676381496",
        ),
        (
            1,
            "23.1702827012463092789966435383015320517470983268416469708300885190229660319936093903310577483446391604267621",
        ),
        (
            667,
            "1023.96641740668954343247390603314063051805033068052331280517979409085878710900448029512011134474604821289263",
        ),
        (
            1_000_000,
            "600270.459834343689503774292343251800841753851576834358345868133602223675411660603501728253276285707967848332",
        ),
        (
            1 << 31,
            "765840209.60480722107340731447347746401237828369925192557025944042717966552369142692222451755384646278582903",
        ),
        (
            LAST,
            "1073741823.88544777503566224737598381935104592928235786187297644685511058552914363178297436251244190282732993",
        ),
    ] {
        for p in [1, 53, 257] {
            for m in MODES {
                let result = Float::checked_gram_point(n, p, m).unwrap();
                assert_eq!(result.precision(), p);
                assert_eq!(
                    result,
                    reference(value, p, m),
                    "index {n}, precision {p}, mode {m:?}"
                );
            }
        }
    }
}

#[test]
fn gram_points_bracket_the_phase() {
    for n in [-1, 0, 1, 100, 668, 1000, 123_456_789, LAST] {
        let lo = Float::checked_gram_point(n, 83, TowardNegative).unwrap();
        let hi = Float::checked_gram_point(n, 83, TowardPositive).unwrap();
        assert_eq!(lo.next_up(), hi);
        let (a, b) = phase_target(n, 145);
        assert!(
            lo.checked_riemann_siegel_theta(145, TowardPositive)
                .unwrap()
                < a
        );
        assert!(
            hi.checked_riemann_siegel_theta(145, TowardNegative)
                .unwrap()
                > b
        );
    }
}

#[test]
fn gram_limits() {
    for (n, p) in [(i64::MIN, 1), (-2, 64), (0, 0)] {
        assert_eq!(Float::checked_gram_point(n, p, Nearest), Err(Error::Domain));
    }
    for (n, p) in [(LAST + 1, 53), (i64::MAX, 1), (0, 8161), (0, u64::MAX)] {
        assert_eq!(
            Float::checked_gram_point(n, p, Nearest),
            Err(Error::ResourceLimit)
        );
    }
}
