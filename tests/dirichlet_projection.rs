//! Nonpositive L-values on exact rounding boundaries.
#![cfg(feature = "lfunctions")]
use puremp::{Complex, Float, Rational, RoundingMode::*, lfunctions::DirichletCharacter as Chi};

fn table(order: usize, entries: &[i32]) -> Chi {
    let v: Vec<_> = entries.iter().map(|&e| usize::try_from(e).ok()).collect();
    Chi::from_exponents(v.len(), order, &v).unwrap()
}
fn z(n: f64) -> Complex<Float> {
    Complex::new(Float::from_f64(n, 53, Nearest), Float::zero(53))
}

#[test]
fn exact_rational_coordinates() {
    // Grouping the Bernoulli sums gives L(0) = 1+√2+i and 1+√5.
    let octic = table(
        8,
        &[
            -1, 0, -1, 1, -1, 7, -1, 2, -1, 2, -1, 7, -1, 1, -1, 0, -1, 4, -1, 5, -1, 3, -1, 6, -1,
            6, -1, 3, -1, 5, -1, 4,
        ],
    );
    let decic = table(10, &[-1, 0, 1, 8, 2, 4, 9, 7, 3, 6, 5])
        .pow(2)
        .checked_mul(&Chi::quadratic(-4).unwrap())
        .unwrap();
    let twelfth = table(4, &[-1, 0, 3, 1, 2])
        .checked_mul(&table(6, &[-1, 0, 2, 1, 4, 5, 3]))
        .unwrap();
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let p = 89;
        let f = |v: &str| Float::from_rational(&v.parse::<Rational>().unwrap(), p, m);
        let s = z(0.);
        assert_eq!(
            octic.checked_complex_l(&s, p, m),
            Ok(Complex::new(
                f("2.414213562373095048801688724209698078569671875376948073176679738"),
                f("1")
            ))
        );
        let l = decic.checked_complex_l(&s, p, m).unwrap();
        assert_eq!(
            l,
            Complex::new(
                f("3.236067977499789696409173668731276235440618359611525724270897245"),
                Float::zero(p)
            )
        );
        assert!(!l.im.is_sign_negative());
        assert!(decic.checked_completed_l(&s, p, m).unwrap().im.is_zero());
        // Re L(−1) = −7 is also a midpoint at precision two.
        for bits in [2, p] {
            let value = twelfth.checked_complex_l(&z(-1.), bits, m).unwrap();
            assert_eq!(value.re, Float::from_f64(-7., bits, m));
        }
    }
}

#[test]
fn scaled_rational_at_zero() {
    // χ_{−3} induced to 9 has L(0) = 1/3 and Λ(0) = 3 L(0) = 1.
    let chi = Chi::quadratic(-3).unwrap().induce(9).unwrap();
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(chi.checked_completed_l(&z(0.), 113, m), Ok(z(1.)));
    }
}
