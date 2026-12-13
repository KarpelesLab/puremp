//! Reference values computed independently with mpmath at 85 decimal digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, Rational, RoundingMode::Nearest};

const P: u64 = 128;
fn f(x: f64) -> Float {
    Float::from_f64(x, P, Nearest)
}
fn reference(s: &str) -> Float {
    Float::from_rational(&s.parse::<Rational>().unwrap(), P, Nearest)
}
#[test]
fn gamma_tails() {
    for (a, x, q) in [
        (
            2.5,
            1.25,
            "0.77649507112332270672517902742789106315228287074225376350322",
        ),
        (
            0.25,
            6.5,
            "0.00009239784482973722229334579444207363680570815551789684856975569",
        ),
        (
            13.5,
            100.,
            "0.0000000000000000000000000002481528535819892166563371942655029637736769250899106239065942",
        ),
    ] {
        assert_eq!(f(a).gamma_q(&f(x), P).unwrap(), reference(q));
    }
    let x = f(1000.);
    assert_eq!(f(1.).gamma_q(&x, P).unwrap(), x.neg().exp(P, Nearest));
    assert_eq!(f(1.).gamma_p(&x, P).unwrap(), f(1.));
    assert_eq!(f(4.).upper_incomplete_gamma(&f(0.), P).unwrap(), f(6.));
    let lower = f(4.).lower_incomplete_gamma(&f(3.), P).unwrap();
    let upper = f(4.).upper_incomplete_gamma(&f(3.), P).unwrap();
    assert_eq!(lower + upper, f(6.));
    assert_eq!(f(0.).gamma_p(&x, P), Err(Error::Domain));
    assert_eq!(x.gamma_p(&f(-1.), P), Err(Error::Domain));
}

#[test]
fn beta_tails() {
    for (a, b, x, i) in [
        (
            0.25,
            0.5,
            0.125,
            "0.4595274422765002857864695274398571832103589648286550688075873",
        ),
        (
            5.5,
            8.25,
            0.75,
            "0.99685425582709515836564225124669761073516239028200319763654719",
        ),
    ] {
        assert_eq!(
            f(a).regularized_beta(&f(b), &f(x), P).unwrap(),
            reference(i)
        );
    }
    assert_eq!(f(1.).incomplete_beta(&f(2.), &f(0.5), P).unwrap(), f(0.375));
    let tail = f(1.)
        .regularized_beta_complement(&f(1000.), &f(0.5), P)
        .unwrap();
    assert_eq!(tail, Float::from_int_exp(&Int::ONE, -1000, P, Nearest));
    assert_eq!(
        f(1.).regularized_beta(&f(1.), &f(2.), P),
        Err(Error::Domain)
    );
}

#[test]
fn inverse_error() {
    let y = reference("0.81341984759761854169028935989342108532472483595750154814751000");
    assert_eq!(f(0.75).erf_inv(P).unwrap(), y);
    assert_eq!(f(1.75).erfc_inv(P).unwrap(), y.neg());
    let t = Float::from_int_exp(&Int::ONE, -128, P, Nearest);
    assert_eq!(
        t.erfc_inv(P).unwrap(),
        reference("9.26919846001440589893280762588648911490348521")
    );
    assert!(f(-0.).erf_inv(P).unwrap().is_sign_negative());
    assert_eq!(f(2.).erfc_inv(P).unwrap(), Float::neg_infinity(P));
    assert_eq!(f(0.).erfc_inv(P).unwrap(), Float::infinity(P));
    assert_eq!(f(2.).erf_inv(P), Err(Error::Domain));
}

#[test]
fn directed_inverse_encloses_input() {
    use puremp::RoundingMode::{TowardNegative as Down, TowardPositive as Up};
    for p in [1, 12, 53, 127] {
        for x in [
            f(-0.875),
            f(0.5),
            f(0.75),
            f(1.).next_down(),
            Float::from_int_exp(&Int::ONE, -500, P, Nearest),
        ] {
            let lo = x.checked_erf_inv(p, Down).unwrap();
            let hi = x.checked_erf_inv(p, Up).unwrap();
            assert_eq!(lo.next_up(), hi);
            assert!(lo.checked_erf(256, Up).unwrap() <= x);
            assert!(hi.checked_erf(256, Down).unwrap() >= x);
        }
        for x in [
            f(1.).next_up(),
            f(1.).next_down(),
            Float::from_int_exp(&Int::ONE, -500, P, Nearest),
        ] {
            let lo = x.checked_erfc_inv(p, Down).unwrap();
            let hi = x.checked_erfc_inv(p, Up).unwrap();
            assert_eq!(lo.next_up(), hi);
            assert!(lo.checked_erfc(256, Down).unwrap() >= x);
            assert!(hi.checked_erfc(256, Up).unwrap() <= x);
        }
    }
}
