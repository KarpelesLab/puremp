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

// Direct mpmath sums at 110 decimal digits. The three local orders are
// 4, 6 and 3. The modulus 9 also tests a nontrivial prime power.
fn composite() -> Chi {
    quartic()
        .checked_mul(&sextic())
        .unwrap()
        .checked_mul(&cubic_nine())
        .unwrap()
}

#[test]
fn primitive_products_and_induction() {
    let x = composite();
    let y = x.induce(4 * 315).unwrap();
    let odd = x.checked_mul(&Chi::quadratic(-4).unwrap()).unwrap();
    let mixed = quartic()
        .checked_mul(&Chi::quadratic(-4099).unwrap())
        .unwrap();
    assert!(x.is_primitive() && odd.is_primitive() && mixed.is_primitive());
    for mode in MODES {
        for p in [2, 123] {
            let z = |a, b| Ok(reference(a, b, p, mode));
            assert_eq!(
                x.checked_gauss_sum(p, mode),
                z(
                    "5.7723265132319295670145738791329929150697810969654013707144484366370892",
                    "-16.78333240523584799005346621095236859410442882848820267987615160954625"
                )
            );
            assert_eq!(
                x.checked_root_number(p, mode),
                z(
                    "0.32523375415601254119189994079309568596210465992678992143146967363221449",
                    "-0.94563365272053764567731515326804648940951206038184440797311918535612513"
                )
            );
            assert_eq!(
                odd.checked_root_number(p, mode),
                z(
                    "0.65632588885145097325275319196396966507996374194900751590359408426550443",
                    "0.75447751962755843468945472772654412559000322351460891593258028394113526"
                )
            );
            assert_eq!(
                y.checked_gauss_sum_at(-2, p, mode),
                z(
                    "6.7853696064412427211346116682075050648159482552449478097123187479196279",
                    "34.8419109594175878185780635095199833138138112155558226468705582499639717"
                )
            );
            assert_eq!(
                mixed.checked_gauss_sum_at(-2, p, mode),
                z(
                    "-75.264059683983171498738990893793378330618824155219719140324312570557850",
                    "121.77980669998544131697411054483755883730518826801170194936075822388922"
                )
            );
            for (chi, frequency) in [(&x, -3), (&y, 1), (&y, 0), (&odd, 2)] {
                let v = chi.checked_gauss_sum_at(frequency, p, mode).unwrap();
                assert_eq!(v, integer(0, 0, p, mode));
                assert!(!v.re.is_sign_negative() && !v.im.is_sign_negative());
            }
        }
    }
}

#[test]
fn completed_l_reflection_uses_the_primitive_product() {
    // For s = -1/2 + 3i/4, mpmath.dirichlet(s, chi) times
    // (35/π)^(s/2) Γ(s/2) at 100 decimal digits.
    let chi = quartic().checked_mul(&sextic()).unwrap();
    let s = reference("-1/2", "3/4", 64, Nearest);
    assert_eq!(
        chi.checked_completed_l(&s, 96, Nearest),
        Ok(reference(
            "1.55644438466165659678409857195439669877178168644941052992414187060392382961465",
            "-4.68341608014740809055787807705870684255053726718408711225129589464660384051329",
            96,
            Nearest,
        ))
    );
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
fn prefix_counts_match_a_finite_series() {
    for chi in [
        Chi::principal(1).unwrap(),
        Chi::principal(30).unwrap(),
        Chi::quadratic(-4).unwrap().induce(36).unwrap(),
        Chi::quadratic(13).unwrap(),
        quartic(),
        cubic_nine(),
        sextic().induce(42).unwrap(),
        composite(),
    ] {
        let len = 2 * chi.modulus() + 1;
        let series = puremp::lfunctions::DirichletSeries::zeta(len).unwrap();
        for n in 0..=len {
            let end = Int::from(n);
            let counts = series.twisted_summatory(&chi, n).unwrap();
            assert_eq!(chi.summatory_coefficients(&end), Ok(counts.clone()));
            if chi.is_real() {
                let x = counts[0].sub(counts.get(1).unwrap_or(&Int::ZERO));
                assert_eq!(chi.summatory(&end), Ok(x.clone()));
                assert_eq!(
                    chi.checked_summatory(&end, 3, TowardNegative),
                    Ok(C::new(
                        Float::from_int(&x, 3, TowardNegative),
                        Float::zero(3)
                    ))
                );
            }
        }
    }
}

#[test]
fn arbitrary_endpoints_and_exact_cancellation() {
    let big = Int::ONE.mul_2k(4096);
    let x = quartic();
    let end = big.mul_u64(5).add_u64(2);
    assert_eq!(
        x.summatory_coefficients(&end),
        Ok(vec![
            big.add_u64(1),
            big.add_u64(1),
            big.clone(),
            big.clone()
        ])
    );
    let principal = Chi::principal(12).unwrap();
    let limit = big.mul_u64(12).add_u64(10);
    let units = big.mul_u64(4).add_u64(3);
    assert_eq!(principal.summatory(&limit), Ok(units.clone()));
    let cubic = cubic_nine();
    let n = big.mul_u64(9);
    let b = "0.86602540378443864676372317075293618347140262690519031402790348972597";
    for m in MODES {
        for p in [1, 92] {
            assert_eq!(x.checked_summatory(&end, p, m), Ok(integer(1, 1, p, m)));
            assert_eq!(
                principal.checked_summatory(&limit, p, m),
                Ok(C::new(Float::from_int(&units, p, m), Float::zero(p)))
            );
            for (k, real, imag) in [(2, "1/2", b), (5, "-1/2", &format!("-{b}")), (7, "-1", "0")] {
                let v = cubic.checked_summatory(&n.add_u64(k), p, m).unwrap();
                assert_eq!(v, reference(real, imag, p, m));
                if k == 7 {
                    assert!(!v.im.is_sign_negative());
                }
            }
            // At k = 4 the three cube roots cancel exactly.
            for k in [0, 4, 8, 9] {
                let v = cubic.checked_summatory(&n.add_u64(k), p, m).unwrap();
                assert_eq!(v, integer(0, 0, p, m));
                assert!(!v.re.is_sign_negative() && !v.im.is_sign_negative());
            }
        }
    }
}

#[test]
fn prefix_domain_and_storage_limits() {
    let x = composite();
    let negative = Int::from(-1);
    assert_eq!(x.summatory(&Int::ZERO), Err(Error::Domain));
    assert_eq!(
        Chi::principal(1).unwrap().summatory(&negative),
        Err(Error::Domain)
    );
    assert_eq!(x.summatory_coefficients(&negative), Err(Error::Domain));
    assert_eq!(
        x.checked_summatory(&negative, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_summatory(&Int::ZERO, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_summatory(&Int::ZERO, 8161, Nearest),
        Err(Error::ResourceLimit)
    );
    // Even the minimum count for each of the twelve roots exceeds
    // its share of the storage budget. Rounding needs only a remainder.
    let end = Int::ONE.mul_2k(1 << 25).mul_u64(x.modulus() as u64);
    assert_eq!(x.summatory_coefficients(&end), Err(Error::ResourceLimit));
    assert_eq!(
        x.checked_summatory(&end, 53, Nearest),
        Ok(integer(0, 0, 53, Nearest))
    );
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
