//! Independent mpmath 1.4.1 references at 120 decimal digits.
#![cfg(all(feature = "complex", feature = "float"))]
use puremp::{
    Complex, Float, Rational,
    RoundingMode::{self, *},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn long_vertical_shift() {
    let s = Complex::new(f(0.5), f(1000.));
    let p = 197;
    let r = reference(
        "0.356334367194396055074402476711029641875046210906552513734105516142251030554705076405984512207051374",
        p,
        Nearest,
    );
    let i = reference(
        "0.931997831232993665115060432737056074160354801664568016234414120084691846672834553772196834960239005",
        p,
        Nearest,
    );
    assert_eq!(s.checked_zeta(p, Nearest), Ok(Complex::new(r, i)));
}

#[cfg(feature = "lfunctions")]
#[test]
fn character_with_many_residues() {
    let c = puremp::lfunctions::DirichletCharacter::quadratic(101).unwrap();
    let s = Complex::new(f(0.5), f(3.));
    for (p, m) in [(59, TowardNegative), (257, TowardPositive)] {
        // Each component of this L-value is below 0.003 after summing 100 classes.
        let r = reference(
            "-0.002549589183577204709790188177887203081759827542367131890409688076789236152270523353407493240721444774861653872",
            p,
            m,
        );
        let i = reference(
            "0.002555333562928115992170606350035355213462453790363519316915275459081463329656289824075054896566985821302666648",
            p,
            m,
        );
        assert_eq!(c.checked_complex_l(&s, p, m), Ok(Complex::new(r, i)));
        for (x, value) in [
            (
                0.5,
                "0.5442777346413983489028909256172314263303202955735583496960029449409909692406088542526959907269164681922265505",
            ),
            (
                1.,
                "0.5966686680175191435023615918405905865049514689168923192723588322081567503156756528942708507168384110690576303",
            ),
            (
                2.,
                "0.7389776047649024265111900815384898997740044855387006400921073712119318385299107853646697690884639130320748169",
            ),
        ] {
            assert_eq!(c.checked_l(&f(x), p, m), Ok(reference(value, p, m)));
        }
    }
}
