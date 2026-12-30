//! Check exact character arithmetic and real Dirichlet L-values.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Float, Int, Rational, RoundingMode, RoundingMode::*,
    lfunctions::DirichletCharacter as Chi,
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn quartic_character_and_group_law() {
    let x = quartic();
    assert_eq!(x.order(), 4);
    assert_eq!(x.modulus(), 5);
    assert_eq!(x.parity(), 1);
    assert!(x.is_primitive());
    assert_eq!(x.exponent(17), Some(1));
    assert_eq!(x.exponent(20), None);
    assert_eq!(x.real_value(1), Err(Error::Domain));
    let c = x.l_at_nonpositive_coefficients(0).unwrap();
    assert_eq!(c.len(), 4);
    assert_eq!(c[0].sub(&c[2]), "3/5".parse().unwrap());
    assert_eq!(c[1].sub(&c[3]), "1/5".parse().unwrap());
    let p = Chi::principal(5).unwrap();
    assert_eq!(x.pow(0), p);
    assert_eq!(x.pow(2), Chi::quadratic(5).unwrap());
    assert_eq!(x.pow(3), x.conjugate());
    assert_eq!(x.pow(u64::MAX), x.conjugate());
    assert_eq!(x.checked_mul(&x.conjugate()), Ok(p));
    assert_eq!(
        Chi::from_exponents(5, 8, &[None, Some(0), Some(2), Some(6), Some(4)]),
        Ok(x.clone())
    );
    let y = Chi::quadratic(-4).unwrap();
    let xy = x.checked_mul(&y).unwrap();
    assert_eq!(xy.conductor(), 20);
    assert_eq!(xy.parity(), 0);
    assert_eq!(xy.checked_mul(&y), x.induce(20));
    assert_eq!(x.induce(60).unwrap().primitive(), x);
    assert_eq!(x.induce(60).unwrap().conductor(), 5);
}

#[test]
fn validate_zeroes_roots_and_multiplicativity() {
    for (q, order, exponents) in [
        (0, 1, &[][..]),
        (1, 0, &[Some(0)]),
        (1, 1, &[None]),
        (4, 2, &[None, Some(0), None]),
        (4, 2, &[None, Some(0), Some(1), Some(1)]),
        (4, 2, &[None, Some(0), None, Some(2)]),
        (4, 2, &[None, Some(1), None, Some(0)]),
        (4, 3, &[None, Some(0), None, Some(1)]),
        (4, usize::MAX, &[None, Some(0), None, Some(1)]),
        (6, 2, &[None, Some(0), None, None, None, None]),
        (5, 4, &[None, Some(0), Some(1), Some(2), Some(3)]),
    ] {
        assert_eq!(Chi::from_exponents(q, order, exponents), Err(Error::Domain));
    }
    assert_eq!(Chi::principal(0), Err(Error::Domain));
    assert_eq!(Chi::principal(65_537), Err(Error::ResourceLimit));
    assert_eq!(Chi::principal(4).unwrap().induce(6), Err(Error::Domain));
    assert_eq!(Chi::quadratic(i64::MIN), Err(Error::ResourceLimit));
    for d in [-5, -2, 0, 2, 3] {
        assert_eq!(Chi::quadratic(d), Err(Error::Domain));
    }
    let c = Chi::principal(65_536).unwrap();
    assert_eq!(
        c.checked_mul(&Chi::principal(3).unwrap()),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn quadratic_periods_and_primitive_associates() {
    for (d, f) in [
        (1, 1),
        (4, 1),
        (-3, 3),
        (-4, 4),
        (5, 5),
        (8, 8),
        (-8, 8),
        (9, 1),
        (-12, 3),
        (12, 12),
        (20, 5),
        (-36, 4),
        (80, 5),
        (-84, 84),
        (256, 1),
    ] {
        let chi = Chi::quadratic(d).unwrap();
        assert_eq!(chi.conductor(), f);
        assert_eq!(chi.is_principal(), f == 1);
        assert_eq!(chi.is_primitive(), f == chi.modulus());
        assert_eq!(chi.parity(), usize::from(d < 0));
        assert!(chi.is_real());
        assert_eq!(chi.primitive().induce(chi.modulus()), Ok(chi.clone()));
        let period: Vec<_> = (0..chi.modulus()).map(|n| chi.exponent(n)).collect();
        assert_eq!(
            Chi::from_exponents(chi.modulus(), chi.order(), &period),
            Ok(chi.clone())
        );
        for a in 0..=2 * chi.modulus() {
            assert_eq!(
                chi.real_value(a).unwrap(),
                Int::from_i64(d).kronecker(&Int::from_u64(a as u64))
            );
        }
    }
}

#[test]
fn generalized_bernoulli_values_and_ties() {
    for (d, n, value) in [
        (1, 0, "-1/2"),
        (1, 1, "-1/12"),
        (1, 2, "0"),
        (1, 3, "1/120"),
        (1, 11, "691/32760"),
        (4, 0, "0"),
        (4, 1, "1/12"),
        (-4, 0, "1/2"),
        (-4, 1, "0"),
        (-4, 2, "-1/2"),
        (-4, 4, "5/2"),
        (-4, 6, "-61/2"),
        (-3, 0, "1/3"),
        (-3, 2, "-2/9"),
        (-12, 0, "2/3"),
        (5, 1, "-2/5"),
        (5, 3, "2"),
        (5, 5, "-134/5"),
        (8, 7, "24611"),
    ] {
        let chi = Chi::quadratic(d).unwrap();
        let r = value.parse::<Rational>().unwrap();
        assert_eq!(chi.l_at_nonpositive(n), Ok(r.clone()), "D={d}, n={n}");
        for m in MODES {
            for p in [2, 73] {
                assert_eq!(
                    chi.checked_l(&f(-(n as f64)), p, m),
                    Ok(Float::from_rational(&r, p, m))
                );
            }
        }
    }
}

#[test]
fn beta_constants_and_imprimitive_corrections() {
    let beta = Chi::quadratic(-4).unwrap();
    let zeta = Chi::principal(1).unwrap();
    let principal = Chi::principal(12).unwrap();
    let induced = beta.induce(60).unwrap();
    for m in MODES {
        let p = 77;
        let pi = Float::pi(p, m);
        assert_eq!(
            beta.checked_l(&f(1.), p, m),
            Ok(pi.checked_ldexp(-2).unwrap())
        );
        assert_eq!(beta.checked_l(&f(2.), p, m), Ok(Float::catalan(p, m)));
        assert_eq!(zeta.checked_l(&f(0.5), p, m), f(0.5).checked_zeta(p, m));
        // L(2,1 mod 12) = ζ(2)(1−1/4)(1−1/9) = π²/9.
        let nine = f(9.);
        let pi_hi = Float::pi(220, Nearest);
        let expected = pi_hi.mul(&pi_hi, 220, Nearest).div(&nine, p, m);
        assert_eq!(principal.checked_l(&f(2.), p, m), Ok(expected));
        // L(1,χ₋₄ induced to 60) = π/4 (1+1/3)(1−1/5).
        let expected = pi_hi.checked_ldexp(2).unwrap().div(&f(15.), p, m);
        assert_eq!(induced.checked_l(&f(1.), p, m), Ok(expected));
    }
}

#[test]
fn independent_real_values_and_cancellation_near_one() {
    // mpmath.dirichlet at 100 decimal digits, shortened to 65 digits.
    let near_one = f(1.).add(
        &Float::from_int_exp(&Int::ONE, -100, 1, Nearest),
        101,
        Nearest,
    );
    for (d, s, value) in [
        (
            5,
            f(0.5),
            "0.23175094750401575588338366176087722642788669640900589796611788734",
        ),
        (
            -3,
            f(2.25),
            "0.81278529148957705267625564334771831549416983876314560694398725428",
        ),
        (
            8,
            f(-1.75),
            "-0.79903858754011092317343338622325352800685521970477689234276659603",
        ),
        (
            -4,
            near_one,
            "0.78539816339744830961566084582002789335667908735230123511152043706",
        ),
    ] {
        let chi = Chi::quadratic(d).unwrap();
        let r = value.parse::<Rational>().unwrap();
        for mode in MODES {
            assert_eq!(
                chi.checked_l(&s, 99, mode),
                Ok(Float::from_rational(&r, 99, mode))
            );
        }
    }
}

#[test]
fn errors_are_explicit() {
    let p = Chi::principal(6).unwrap();
    assert_eq!(p.checked_l(&f(1.), 53, Nearest), Err(Error::Domain));
    assert_eq!(quartic().checked_l(&f(2.), 53, Nearest), Err(Error::Domain));
    assert_eq!(quartic().l_at_nonpositive(1), Err(Error::Domain));
    assert_eq!(p.l_at_nonpositive(u64::MAX), Err(Error::ResourceLimit));
    for (s, bits, expected) in [
        (Float::infinity(2), 53, Error::Domain),
        (Float::nan(2), 53, Error::Domain),
        (f(0.), 0, Error::Domain),
        (f(2.), u64::MAX, Error::ResourceLimit),
        (f(-513.), 53, Error::ResourceLimit),
        (f(257.), 53, Error::ResourceLimit),
        (
            Float::from_int_exp(&Int::ONE, -65537, 1, Nearest),
            53,
            Error::ResourceLimit,
        ),
    ] {
        assert_eq!(p.checked_l(&s, bits, Nearest), Err(expected));
    }
}

#[test]
fn euler_product_recovers_periodic_coefficients() {
    use puremp::lfunctions::dirichlet_coefficients;
    for d in [-4, -12, 1, 5, 9, 20] {
        let chi = Chi::quadratic(d).unwrap();
        let coefficients = dirichlet_coefficients(512, |p| chi.euler_factor(p)).unwrap();
        for (index, x) in coefficients.iter().enumerate() {
            assert_eq!(x, &Int::from(chi.real_value(index + 1).unwrap()));
        }
        assert_eq!(chi.euler_factor(9), Err(Error::Domain));
    }
    assert_eq!(quartic().euler_factor(2), Err(Error::Domain));
}

#[test]
fn character_values_on_exact_rounding_boundaries() {
    use puremp::Complex;
    // 2 generates the units modulo 13. Assign it the first twelfth root.
    let mut values = [None; 13];
    let mut a = 1;
    for j in 0..12 {
        values[a] = Some(j);
        a = a * 2 % 13;
    }
    let chi = Chi::from_exponents(13, 12, &values).unwrap();
    for mode in MODES {
        for p in [1, 24, 105] {
            let x = f(0.75).sqrt(p, mode);
            let y = f(0.75)
                .sqrt(
                    p,
                    match mode {
                        TowardPositive => TowardNegative,
                        TowardNegative => TowardPositive,
                        _ => mode,
                    },
                )
                .neg();
            let cos = [
                f(1.),
                x.clone(),
                f(0.5),
                f(0.),
                f(-0.5),
                y.clone(),
                f(-1.),
                y,
                f(-0.5),
                f(0.),
                f(0.5),
                x,
            ];
            for j in 0..12 {
                let v = chi.checked_value(2usize.pow(j as u32), p, mode).unwrap();
                assert_eq!(v, Complex::new(cos[j].clone(), cos[(j + 9) % 12].clone()));
                assert_eq!((v.re.precision(), v.im.precision()), (p, p));
            }
            assert_eq!(
                chi.checked_value(13, p, mode).unwrap(),
                Complex::new(f(0.), f(0.))
            );
            // A fifth root requires a non-dyadic angle in both components.
            let fifth = Chi::from_exponents(
                11,
                5,
                &[
                    None,
                    Some(0),
                    Some(1),
                    Some(3),
                    Some(2),
                    Some(4),
                    Some(4),
                    Some(2),
                    Some(3),
                    Some(1),
                    Some(0),
                ],
            )
            .unwrap();
            let v = fifth.checked_value(2, p, mode).unwrap();
            let cosine = f(5.)
                .sqrt(200, Nearest)
                .sub(&f(1.), 200, Nearest)
                .checked_ldexp(-2)
                .unwrap();
            let sine = f(1.)
                .sub(&cosine.mul(&cosine, 200, Nearest), 200, Nearest)
                .sqrt(200, Nearest);
            assert_eq!(v, Complex::new(cosine.round(p, mode), sine.round(p, mode)));
        }
    }
    assert_eq!(chi.checked_value(2, 0, Nearest), Err(Error::Domain));
    assert_eq!(
        chi.checked_value(2, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn verify_kronecker_table_construction_across_periods() {
    for d in (-96_i64..=96)
        .filter(|&d| d != 0 && d.rem_euclid(4) < 2)
        .chain([-65536, 65521, 65536])
    {
        let chi = Chi::quadratic(d).unwrap();
        let mut saw_minus_one = false;
        for n in (0..chi.modulus()).step_by((chi.modulus() / 1024).max(1)) {
            let expected = Int::from_i64(d).kronecker(&Int::from(n));
            assert_eq!(chi.real_value(n), Ok(expected), "D={d}, n={n}");
            saw_minus_one |= expected == -1;
        }
        if chi.modulus() <= 1024 {
            assert_eq!(chi.is_principal(), !saw_minus_one);
        }
    }
}

#[test]
fn normalize_large_roots_before_storage() {
    let k = usize::MAX / 4;
    let x = Chi::from_exponents(
        5,
        4 * k,
        &[None, Some(0), Some(k), Some(3 * k), Some(2 * k)],
    )
    .unwrap();
    assert_eq!(x, quartic());
    assert_eq!(x.pow(2).order(), 2);
    assert_eq!(x.pow(4), Chi::principal(5).unwrap());
    let y = x.induce(65535).unwrap();
    assert_eq!(y.primitive(), x);
    let z = x.checked_mul(&Chi::principal(65535).unwrap()).unwrap();
    assert_eq!(z, y);
    for n in 0..=65535 {
        let want = if n % 3 == 0 || n % 17 == 0 || n % 257 == 0 {
            None
        } else {
            x.exponent(n)
        };
        assert_eq!(y.exponent(n), want);
    }
}

#[test]
fn exact_coefficients_match_bernoulli_recurrence_by_residue() {
    // Each residue on its own. This checks the pairing of a and q−a
    // without using either that symmetry or the tangent number formula.
    for chi in [
        Chi::principal(1).unwrap(),
        Chi::principal(2).unwrap(),
        Chi::principal(15).unwrap(),
        Chi::quadratic(-3).unwrap(),
        Chi::quadratic(8).unwrap(),
        quartic(),
        quartic().induce(15).unwrap(),
        Chi::from_exponents(
            7,
            3,
            &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
        )
        .unwrap(),
    ] {
        let q = Int::from(chi.modulus());
        let mut want = vec![vec![Rational::ZERO; chi.order()]; 13];
        for a in 1..=chi.modulus() {
            let Some(e) = chi.exponent(a) else { continue };
            let x = Rational::new(Int::from(a), q.clone());
            let mut b = vec![Rational::ONE];
            for (n, row) in want.iter_mut().enumerate() {
                let m = n as u64 + 1;
                // ∑_{j=0}^m binomial(m+1,j) B_j(x) = (m+1) x^m.
                let mut sum = Rational::ZERO;
                for (j, bj) in b.iter().enumerate() {
                    sum += &bj.mul(&Rational::from(Int::binomial(m + 1, j as u64)));
                }
                let bm = x.pow(m as i32).sub(&sum.div(&Rational::from(m as i64 + 1)));
                row[e] -= &bm.mul(&Rational::new(q.pow(n as u64), Int::from(m)));
                b.push(bm);
            }
        }
        for (n, coefficients) in want.into_iter().enumerate() {
            assert_eq!(
                chi.l_at_nonpositive_coefficients(n as u64),
                Ok(coefficients)
            );
        }
    }
}

#[test]
fn small_bernoulli_degrees_at_large_moduli() {
    // Raising the modulus by powers of an existing prime preserves
    // every coefficient by the Bernoulli multiplication formula.
    for (chi, q) in [(Chi::quadratic(-4).unwrap(), 65536), (quartic(), 15625)] {
        let induced = chi.induce(q).unwrap();
        for n in 0..=5 {
            assert_eq!(
                induced.l_at_nonpositive_coefficients(n).unwrap(),
                chi.l_at_nonpositive_coefficients(n).unwrap()
            );
        }
    }
    // At a prime, summing over all units gives (1−p^n) ζ(−n).
    let chi = Chi::principal(65521).unwrap();
    for n in [1, 3, 5] {
        let factor = Int::ONE.sub(&Int::from(65521).pow(n));
        let zeta = Rational::riemann_zeta_at_nonpositive(n).unwrap();
        assert_eq!(
            chi.l_at_nonpositive(n).unwrap(),
            zeta.mul(&Rational::from(factor))
        );
    }
}

#[test]
fn tiny_real_euler_factors_on_both_sides_of_zero() {
    // Leading terms from ζ(0) = −1/2 and L(0, χ_{−4}) = 1/2.
    // Each removed factor contributes s ln p for χ*(p)=1 or
    // 2 for χ*(p)=−1. Constants computed by mpmath at 80 digits.
    let beta = Chi::quadratic(-4).unwrap();
    let p = 113;
    for (chi, r, coefficient) in [
        (
            Chi::principal(2).unwrap(),
            1,
            "-0.34657359027997265470861606072908828403775006718012762706034000474669",
        ),
        (
            Chi::principal(6).unwrap(),
            2,
            "-0.38075000520940449321456135841825194282115081167618143892548221443449",
        ),
        (
            beta.induce(20).unwrap(),
            1,
            "0.80471895621705018730037966661309381976280067713425886095632394573708",
        ),
        (
            beta.induce(60).unwrap(),
            1,
            "1.60943791243410037460075933322618763952560135426851772191264789147417",
        ),
        (
            beta.induce(260).unwrap(),
            2,
            "2.06406336968604139084562500087709889634688730533041697344203772310558",
        ),
    ] {
        for sign in [1, -1] {
            let s = Float::from_int_exp(&Int::from(sign), -12000, 1, Nearest);
            let mut c = coefficient.parse::<Rational>().unwrap();
            if r == 1 && sign < 0 {
                c = c.neg();
            }
            for m in MODES {
                let expected = Float::from_rational(&c, p, m)
                    .checked_ldexp(-12000 * r)
                    .unwrap();
                assert_eq!(
                    chi.checked_l(&s, p, m),
                    Ok(expected),
                    "q={}, sign={sign}, mode={m:?}",
                    chi.modulus()
                );
            }
        }
    }
}

#[test]
fn high_degree_and_exact_value_budget() {
    let zeta = Chi::principal(1).unwrap();
    assert_eq!(
        zeta.l_at_nonpositive(31),
        Ok("7709321041217/16320".parse().unwrap())
    );
    // A trivial zero above the work limit must still report the limit.
    let odd = Chi::quadratic(-4).unwrap().induce(65536).unwrap();
    for n in [23, 513, u64::MAX] {
        assert_eq!(odd.l_at_nonpositive(n), Err(Error::ResourceLimit));
        assert_eq!(
            odd.l_at_nonpositive_coefficients(n),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
#[ignore = "timing benchmark, run in release mode with --ignored --nocapture"]
fn character_benchmarks() {
    use std::{hint::black_box, time::Instant};

    // Calibrate each batch independently so both cheap operations and
    // millisecond-scale exact sums can be sampled on the same machine.
    fn measure<T>(name: &str, op: impl Fn() -> T) {
        let sample = |n| {
            let start = Instant::now();
            for _ in 0..n {
                black_box(op());
            }
            start.elapsed().as_nanos()
        };
        let mut n = 1u32;
        while n < 1 << 20 && sample(n) < 2_000_000 {
            n *= 2;
        }
        let mut times = [0u128; 11];
        for t in &mut times {
            *t = sample(n);
        }
        times.sort_unstable();
        println!("{name}: {:.1} ns/call", times[5] as f64 / f64::from(n));
    }

    let beta = Chi::quadratic(-4).unwrap();
    measure("principal(65536)", || {
        Chi::principal(black_box(65536)).unwrap()
    });
    measure("quadratic(65521)", || {
        Chi::quadratic(black_box(65521)).unwrap()
    });
    measure("induce(65532)", || beta.induce(black_box(65532)).unwrap());
    let chi = quartic()
        .checked_mul(&Chi::quadratic(-4099).unwrap())
        .unwrap();
    let end = Int::ONE.mul_2k(4096).mul_u64(20495).add_u64(10247);
    measure("summatory_coefficients(q=20495, 4111-bit endpoint)", || {
        chi.summatory_coefficients(black_box(&end)).unwrap()
    });
    measure(
        "checked_summatory(q=20495, 4111-bit endpoint, p=80)",
        || chi.checked_summatory(black_box(&end), 80, Nearest).unwrap(),
    );
    for p in [80, 192] {
        measure(&format!("Gauss(q=20495, p={p})"), || {
            chi.checked_gauss_sum(black_box(p), Nearest).unwrap()
        });
    }
    for (d, n) in [
        (-4095, 0),
        (65521, 1),
        (-65536, 2),
        (65521, 3),
        (-65536, 4),
        (65521, 5),
        (4093, 15),
        (1021, 63),
        (-127, 128),
        (5, 511),
    ] {
        let chi = Chi::quadratic(d).unwrap();
        measure(&format!("L({}, D={d})", -(n as i64)), || {
            chi.l_at_nonpositive(black_box(n)).unwrap()
        });
    }
}
