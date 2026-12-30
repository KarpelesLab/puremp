//! Finite character sums, exact components and analytic conventions.
#![cfg(feature = "lfunctions")]

use puremp::{
    Complex, Error, Float, Int, Rational, RoundingMode, RoundingMode::*,
    lfunctions::DirichletCharacter as Chi,
};

type C = Complex<Float>;
const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
];

fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

fn sextic() -> Chi {
    Chi::from_exponents(
        7,
        6,
        &[None, Some(0), Some(2), Some(1), Some(4), Some(5), Some(3)],
    )
    .unwrap()
}

fn cubic_nine() -> Chi {
    Chi::from_exponents(
        9,
        3,
        &[
            None,
            Some(0),
            Some(1),
            None,
            Some(2),
            Some(2),
            None,
            Some(1),
            Some(0),
        ],
    )
    .unwrap()
}

fn integer(x: i64, y: i64, p: u64, mode: RoundingMode) -> C {
    C::new(
        Float::from_int(&Int::from(x), p, mode),
        Float::from_int(&Int::from(y), p, mode),
    )
}

fn reference(a: &str, b: &str, p: u64, m: RoundingMode) -> C {
    let x = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), p, m);
    C::new(x(a), x(b))
}

#[test]
fn real_characters_and_ramanujan_sums() {
    let principal = Chi::principal(12).unwrap();
    let beta = Chi::quadratic(-4).unwrap().induce(36).unwrap();
    for m in MODES {
        for p in [1, 2, 53, 113] {
            for (n, x) in [
                (0, 4),
                (1, 0),
                (2, 2),
                (3, 0),
                (4, -2),
                (6, -4),
                (-4, -2),
                (12, 4),
                (i64::MIN, -2),
            ] {
                assert_eq!(
                    principal.checked_gauss_sum_at(n, p, m),
                    Ok(integer(x, 0, p, m))
                );
            }
            for (n, y) in [
                (0, 0),
                (1, 0),
                (3, 6),
                (9, 12),
                (18, 0),
                (-9, -12),
                (27, -12),
            ] {
                let g = beta.checked_gauss_sum_at(n, p, m).unwrap();
                assert_eq!(g, integer(0, y, p, m));
                assert!(!g.re.is_sign_negative());
                if y == 0 {
                    assert!(!g.im.is_sign_negative());
                }
            }
            for d in [1, -3, -4, 5, 8, -8, 12, -15, 17, -20] {
                let chi = Chi::quadratic(d).unwrap();
                let sqrt = Float::from_int(&Int::from(d.abs()), 16, Nearest)
                    .checked_sqrt(p, m)
                    .unwrap();
                let g = chi.checked_gauss_sum(p, m).unwrap();
                if d < 0 {
                    assert_eq!(g, C::new(Float::zero(p), sqrt));
                } else {
                    assert_eq!(g, C::new(sqrt, Float::zero(p)));
                }
                assert_eq!(chi.checked_root_number(p, m), Ok(integer(1, 0, p, m)));
            }
        }
    }
}

#[test]
fn complex_reference_values() {
    // Direct finite sums of mpmath roots of unity at 130 decimal digits.
    for (chi, re, im, wr, wi) in [
        (
            quartic(),
            "-1.1755705045849462583374119092781455371953048752862919821445449615146",
            "1.9021130325903071442328786667587642868113972682515004448946112888603",
            "0.85065080835203993218154049706301107224040140376481688183674024237788",
            "0.52573111211913360602566908484787660728549793224334178152893552324121",
        ),
        (
            sextic(),
            "-2.4401333583455376789879883710760503178316442957264591681933959574277",
            "1.0226187918717941308745257032025430378418739645848374967577376445347",
            "0.38651357275915528818691857699906971267070822932521086399551005895358",
            "0.92228371885930696567151377458672511248388364307843616327042867404662",
        ),
        (
            cubic_nine(),
            "2.2981333293569341056071779516662500218074973712411857375621358539265",
            "1.9283628290596179789679302297217902987226796526170453709749317640133",
            "0.76604444311897803520239265055541667393583245708039524585404528464216",
            "0.64278760968653932632264340990726343290755988420568179032497725467111",
        ),
    ] {
        for m in MODES {
            for p in [2, 99] {
                assert_eq!(chi.checked_gauss_sum(p, m), Ok(reference(re, im, p, m)));
                assert_eq!(chi.checked_root_number(p, m), Ok(reference(wr, wi, p, m)));
            }
        }
    }
}

#[test]
fn induced_complex_gauss_sums() {
    let x = quartic().induce(15).unwrap();
    // τ(χ induced to 15) = i τ(χ). At frequency 3 the sum is 2τ(χ).
    let a = "1.1755705045849462583374119092781455371953048752862919821445449615146";
    let b = "1.9021130325903071442328786667587642868113972682515004448946112888603";
    for m in MODES {
        let p = 80;
        assert_eq!(x.checked_gauss_sum_at(-1, p, m), Ok(reference(b, a, p, m)));
        assert_eq!(
            x.checked_gauss_sum(p, m),
            Ok(reference(&format!("-{b}"), &format!("-{a}"), p, m))
        );
        let raw = reference(&format!("-{a}"), b, p, m);
        assert_eq!(
            x.checked_gauss_sum_at(3, p, m),
            Ok(C::new(
                raw.re.checked_ldexp(1).unwrap(),
                raw.im.checked_ldexp(1).unwrap()
            ))
        );
        for k in [0, 5, -10] {
            assert_eq!(x.checked_gauss_sum_at(k, p, m), Ok(integer(0, 0, p, m)));
        }
        assert_eq!(
            quartic().induce(25).unwrap().checked_gauss_sum(p, m),
            Ok(integer(0, 0, p, m))
        );
    }
}

#[test]
fn jacobi_coefficients_and_rational_components() {
    let x = quartic();
    let y = sextic();
    let z = y.pow(2);
    let one = Chi::principal(1).unwrap();
    assert_eq!(x.jacobi_sum_coefficients(&x), Ok(vec![0, 0, 1, 2]));
    assert_eq!(one.jacobi_sum_coefficients(&one), Ok(vec![1]));
    assert_eq!(
        Chi::principal(8)
            .unwrap()
            .jacobi_sum_coefficients(&Chi::quadratic(8).unwrap()),
        Ok(vec![0, 0])
    );
    for m in MODES {
        for p in [2, 101] {
            assert_eq!(x.checked_jacobi_sum(&x, p, m), Ok(integer(-1, -2, p, m)));
            assert_eq!(
                y.checked_jacobi_sum(&y, p, m),
                Ok(reference(
                    "5/2",
                    "-0.86602540378443864676372317075293618347140262690519031402790348972597",
                    p,
                    m
                ))
            );
            assert_eq!(
                z.checked_jacobi_sum(&z, p, m),
                Ok(reference(
                    "1/2",
                    "-2.5980762113533159402911695122588085504142078807155709420837104691779",
                    p,
                    m
                ))
            );
            for c in [&x, &y, &z] {
                // The imaginary component cancels exactly, including for
                // sixth roots that are inexact in binary arithmetic.
                let j = c.checked_jacobi_sum(&c.conjugate(), p, m).unwrap();
                let expected = if c.parity() == 1 { 1 } else { -1 };
                assert_eq!(j, integer(expected, 0, p, m));
                assert!(!j.im.is_sign_negative());
                assert_eq!(
                    c.checked_jacobi_sum(&Chi::principal(c.modulus()).unwrap(), p, m),
                    Ok(integer(-1, 0, p, m))
                );
            }
        }
    }
}

#[test]
fn reject_invalid_requests() {
    let x = quartic();
    let y = sextic();
    assert_eq!(x.jacobi_sum_coefficients(&y), Err(Error::Domain));
    assert_eq!(x.checked_jacobi_sum(&y, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        x.induce(15).unwrap().checked_root_number(53, Nearest),
        Err(Error::Domain)
    );
    for (bits, e) in [
        (0, Error::Domain),
        (8161, Error::ResourceLimit),
        (u64::MAX, Error::ResourceLimit),
    ] {
        assert_eq!(x.checked_gauss_sum(bits, Nearest), Err(e));
        assert_eq!(x.checked_gauss_sum_at(0, bits, Nearest), Err(e));
        assert_eq!(x.checked_jacobi_sum(&x, bits, Nearest), Err(e));
        assert_eq!(x.checked_root_number(bits, Nearest), Err(e));
    }
}
