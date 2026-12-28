//! Gaussian quadrature against analytic moments and a discrete measure.
#![cfg(feature = "numerics")]

use puremp::{Error, Float, GaussRule, Int, RoundingMode::Nearest};

fn f(x: i32) -> Float {
    Float::from_int(&Int::from(x), 256, Nearest)
}

fn moments(rule: &GaussRule, mut exact: impl FnMut(usize) -> Float) {
    let n = rule.order();
    let p = rule.precision();
    assert_eq!(rule.weights().len(), n);
    assert!(rule.nodes().windows(2).all(|v| v[0] < v[1]));
    assert!(rule.weights().iter().all(|v| v > &f(0)));
    let mut powers = vec![f(1); n];
    for k in 0..2 * n {
        let value = rule.integrate_values(&powers).unwrap();
        let want = exact(k);
        assert_eq!(value.precision(), p);
        let error = (&value - &want).abs();
        assert!(
            error <= want.abs().ldexp(3 - p as i64),
            "order {n}, moment {k}: {value:e} vs {want:e}"
        );
        for (v, x) in powers.iter_mut().zip(rule.nodes()) {
            *v = &*v * x;
        }
    }
}

#[test]
fn classical_rules_integrate_through_degree_two_n_minus_one() {
    for (n, p) in [(1, 53), (2, 97), (5, 160), (12, 112), (32, 128)] {
        moments(&GaussRule::legendre(n, p).unwrap(), |k| {
            if k % 2 == 0 {
                f(2) / f((k + 1) as i32)
            } else {
                f(0)
            }
        });
        let mut factorial = f(1);
        moments(&GaussRule::laguerre(n, p).unwrap(), |k| {
            if k > 0 {
                factorial = &factorial * f(k as i32);
            }
            factorial.clone()
        });
        let mut normal = f(1);
        let c = Float::pi(256, Nearest).sqrt(256, Nearest);
        for (rule, gaussian) in [
            (GaussRule::hermite(n, p).unwrap(), false),
            (GaussRule::standard_normal(n, p).unwrap(), true),
        ] {
            moments(&rule, |k| {
                if k % 2 == 1 {
                    return f(0);
                }
                normal = if k == 0 {
                    f(1)
                } else {
                    &normal * f((k - 1) as i32)
                };
                if gaussian {
                    normal.clone()
                } else {
                    (&normal * &c).ldexp(-((k / 2) as i64))
                }
            });
        }
    }
}

#[test]
fn mapped_nodes_and_repeated_callback() {
    let rule = GaussRule::legendre_on(8, &f(-2), &f(3), 108).unwrap();
    moments(&rule, |k| {
        let j = (k + 1) as u64;
        let numerator = Int::from(3).pow(j).sub(&Int::from(-2).pow(j));
        Float::from_int(&numerator, 256, Nearest) / f(j as i32)
    });
    let a = f(1).ldexp(512);
    let b = a.next_up();
    let short = GaussRule::legendre_on(8, &a, &b, 112).unwrap();
    assert!(short.nodes().iter().all(|x| x > &a && x < &b));
    assert_eq!(short.integrate(|_| f(1)).unwrap(), &b - &a);
    let width = &b - &a;
    // Mapping must preserve relative differences at the output precision,
    // even when a and b are adjacent at the input precision.
    for rule in [
        short,
        GaussRule::radau_on(6, &a, &b, 112).unwrap(),
        GaussRule::lobatto_on(6, &a, &b, 112).unwrap(),
    ] {
        let result = rule
            .integrate(|x| {
                let t = (x - &a) / &width;
                &t * &t
            })
            .unwrap();
        assert_eq!(result, width.div(&f(3), 112, Nearest));
    }
    let mut calls = 0;
    let result = rule.integrate(|x| {
        assert_eq!(x, &rule.nodes()[calls]);
        calls += 1;
        if calls == 3 {
            Err(Error::DivisionByZero)
        } else {
            Ok(x.clone())
        }
    });
    assert_eq!(result, Err(Error::DivisionByZero));
    assert_eq!(calls, 3);
    assert_eq!(
        rule.integrate(|x| x * x).unwrap(),
        f(35).div(&f(3), 108, Nearest)
    );
}

#[test]
fn user_defined_measure_recovered_from_recurrence() {
    // This Jacobi matrix has eigenvalues 1 and 5 with weights 3 and 1.
    let rule =
        GaussRule::from_recurrence(&[f(2), f(4)], &[f(3).sqrt(256, Nearest)], &f(4), 160).unwrap();
    moments(&rule, |k| f(3 + 5i32.pow(k as u32)));
    let reconstructed = rule
        .integrate(|x| x.checked_exp(x.precision(), Nearest))
        .unwrap();
    let want = f(3) * f(1).exp(256, Nearest) + f(5).exp(256, Nearest);
    assert_eq!(reconstructed, want.round(160, Nearest));
}

#[test]
fn rejects_malformed_measures_and_invalid_evaluations() {
    assert_eq!(GaussRule::legendre(0, 50), Err(Error::Domain));
    assert_eq!(GaussRule::laguerre(1, 0), Err(Error::Domain));
    assert_eq!(
        GaussRule::standard_normal(usize::MAX, 64),
        Err(Error::ResourceLimit)
    );
    assert_eq!(GaussRule::hermite(2, u64::MAX), Err(Error::Overflow));
    assert_eq!(
        GaussRule::legendre_on(2, &f(2), &f(2), 96),
        Err(Error::Domain)
    );
    assert_eq!(
        GaussRule::from_recurrence(&[f(2)], &[], &f(0), 32),
        Err(Error::Domain)
    );
    assert_eq!(
        GaussRule::from_recurrence(&[f(2), f(0)], &[], &f(1), 32),
        Err(Error::Domain)
    );
    for bad in [f(-1), f(0), Float::nan(64), Float::infinity(64)] {
        assert_eq!(
            GaussRule::from_recurrence(&[f(2), f(0)], &[bad], &f(1), 32),
            Err(Error::Domain)
        );
    }
    let rule = GaussRule::legendre(4, 80).unwrap();
    assert_eq!(rule.integrate_values(&[]), Err(Error::Domain));
    assert_eq!(rule.integrate(|_| Float::infinity(96)), Err(Error::Domain));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_preserves_rounding_and_order_of_errors() {
    let rule = GaussRule::standard_normal(16, 96).unwrap();
    let exp = |x: &Float| x.checked_exp(x.precision(), Nearest);
    assert_eq!(rule.integrate_parallel(exp), rule.integrate(exp));
    assert_eq!(
        rule.integrate_parallel(|x| -> puremp::Result<Float> {
            Err(if x.is_sign_negative() {
                Error::Overflow
            } else {
                Error::NoConvergence
            })
        }),
        Err(Error::Overflow)
    );
}

#[test]
fn normalized_distributions_have_the_expected_moments() {
    for (a, b) in [
        (0.25, 0.75),
        (0.5, 0.5),
        (1., 1.),
        (1., 3.),
        (5., 2.5),
        (12., 0.125),
    ] {
        let (a, b) = (
            Float::from_f64(a, 128, Nearest),
            Float::from_f64(b, 128, Nearest),
        );
        let mut moment = f(1);
        moments(&GaussRule::beta(10, &a, &b, 108).unwrap(), |k| {
            if k != 0 {
                let shift = f((k - 1) as i32);
                moment = &moment * (&a + &shift) / (&a + &b + shift);
            }
            moment.clone()
        });
        moment = f(1);
        moments(&GaussRule::gamma(10, &a, 108).unwrap(), |k| {
            if k != 0 {
                moment = &moment * (&a + f((k - 1) as i32));
            }
            moment.clone()
        });
    }
    for bad in [f(-1), f(0), Float::nan(96)] {
        assert_eq!(GaussRule::beta(2, &f(1), &bad, 128), Err(Error::Domain));
        assert_eq!(GaussRule::gamma(2, &bad, 128), Err(Error::Domain));
    }
}

#[test]
fn chebyshev_integrates_weighted_monomials() {
    for n in [1, 2, 9, 16] {
        let first = GaussRule::chebyshev_first(n, 150).unwrap();
        let second = GaussRule::chebyshev_second(n, 150).unwrap();
        for (r, offset) in [(&first, 0), (&second, 2)] {
            let mut moment = Float::pi(256, Nearest).ldexp(-offset / 2);
            moments(r, |k| {
                if k % 2 == 1 {
                    return f(0);
                }
                if k != 0 {
                    moment = &moment * f(k as i32 - 1) / f(k as i32 + offset);
                }
                moment.clone()
            });
        }
    }
}

#[test]
fn prescribed_endpoints_and_degree_of_exactness() {
    assert_eq!(GaussRule::lobatto(1, 80), Err(Error::Domain));
    assert_eq!(GaussRule::radau(0, 80), Err(Error::Domain));
    assert_eq!(GaussRule::radau(1, 80).unwrap().nodes(), [f(-1)]);
    assert_eq!(GaussRule::lobatto(2, 80).unwrap().weights(), [f(1), f(1)]);
    for n in [2, 3, 4, 7, 16, 32] {
        for (ends, rule) in [
            (1, GaussRule::radau_on(n, &f(0), &f(1), 136).unwrap()),
            (2, GaussRule::lobatto_on(n, &f(0), &f(1), 136).unwrap()),
        ] {
            assert_eq!(rule.nodes()[0], f(0));
            assert_eq!(rule.nodes()[n - 1] == f(1), ends == 2);
            assert!(rule.nodes().windows(2).all(|w| w[0] < w[1]));
            let mut powers = vec![f(1); n];
            for k in 1..=2 * n - ends {
                let value = rule.integrate_values(&powers).unwrap();
                assert!((value - f(1) / f(k as i32)).abs() <= f(1).ldexp(-136));
                for (x, y) in rule.nodes().iter().zip(&mut powers) {
                    *y = &*y * x;
                }
            }
            // The next degree is outside the exactness guarantee.
            assert_ne!(
                rule.integrate_values(&powers).unwrap(),
                f(1).div(&f((2 * n - ends + 1) as i32), 136, Nearest)
            );
        }
    }
    // The left endpoint is far too small to recover by subtracting the
    // rounded half-length from the center.
    let tiny = f(1).ldexp(-1000);
    let rule = GaussRule::lobatto_on(8, &tiny, &f(10), 64).unwrap();
    assert_eq!(rule.nodes()[0], tiny);
    assert_eq!(rule.nodes()[7], f(10));
}

#[test]
fn compare_reduced_rules_to_full_jacobi_spectra() {
    for n in [1, 2, 3, 10, 15, 32, 41] {
        for (kind, rule) in [
            (0, GaussRule::legendre(n, 128).unwrap()),
            (1, GaussRule::standard_normal(n, 128).unwrap()),
            (2, GaussRule::hermite(n, 128).unwrap()),
        ] {
            let mass = match kind {
                0 => f(2),
                1 => f(1),
                _ => Float::pi(256, Nearest).sqrt(256, Nearest),
            };
            let off: Vec<_> = (1..n)
                .map(|k| {
                    let t = f(k as i32);
                    match kind {
                        0 => &t / ((&t * &t).ldexp(2) - f(1)).sqrt(256, Nearest),
                        1 => t.sqrt(256, Nearest),
                        _ => t.ldexp(-1).sqrt(256, Nearest),
                    }
                })
                .collect();
            let full = GaussRule::from_recurrence(&vec![f(0); n], &off, &mass, 224).unwrap();
            for i in 0..n {
                let j = n - 1 - i;
                let x = &rule.nodes()[i];
                let w = &rule.weights()[i];
                assert_eq!(x, &(-&rule.nodes()[j]));
                assert_eq!(w, &rule.weights()[j]);
                assert!((x - &full.nodes()[i]).abs() <= x.abs().ldexp(-144));
                assert!((w - &full.weights()[i]).abs() <= w.ldexp(-144));
            }
        }
    }
}

#[test]
fn cosine_recurrence_matches_direct_angles() {
    for n in [2usize, 3, 4, 5, 63, 128, 255, 1024, 4097] {
        for (second, rule) in [
            (false, GaussRule::chebyshev_first(n, 136).unwrap()),
            (true, GaussRule::chebyshev_second(n, 136).unwrap()),
        ] {
            let d = f((n + usize::from(second)) as i32);
            let scale = Float::pi(256, Nearest) / &d;
            for i in [0, 1, n / 3, n / 2 - 1, n / 2, n - 1] {
                let theta = f((2 * i + 1 + usize::from(second)) as i32).ldexp(-1) / &d;
                let (s, c) = theta.sin_cospi(256, Nearest);
                let w = if second {
                    &scale * &s * s
                } else {
                    scale.clone()
                };
                assert!((&rule.nodes()[i] + &c).abs() <= c.abs().ldexp(-155));
                assert!((&rule.weights()[i] - &w).abs() <= w.ldexp(-155));
            }
        }
    }
}

#[test]
fn jacobi_moments_for_asymmetric_and_singular_weights() {
    let real = |x| Float::from_f64(x, 256, Nearest);
    for (a, b) in [
        (-0.75, -0.25),
        (-0.5, -0.5),
        (0.5, 0.5),
        (0., 1.),
        (1.75, -0.875),
        (2., 3.),
    ] {
        let (a, b) = (real(a), real(b));
        let mass = (&a + &b + f(1)).exp2(256, Nearest)
            * Float::beta(&(&a + f(1)), &(&b + f(1)), 256, Nearest);
        for n in [1, 2, 7, 12] {
            let rule = GaussRule::jacobi(n, &a, &b, 128).unwrap();
            assert!(rule.nodes().iter().all(|x| x.abs() < f(1)));
            // Integrate the derivative of x^k (1-x²) times the weight.
            let (mut prev, mut curr) = (f(0), mass.clone());
            moments(&rule, |k| {
                let k = f(k as i32);
                let next = ((&b - &a) * &curr + &k * &prev) / (&a + &b + k + f(2));
                prev = core::mem::replace(&mut curr, next);
                prev.clone()
            });
        }
    }
    assert_eq!(
        GaussRule::jacobi(5, &f(0), &f(0), 96),
        GaussRule::legendre(5, 96)
    );
    // Both factors of the beta-function expression would be outside
    // the exponent range. Their product is asymptotic to sqrt(π/α).
    let large = f(1).ldexp(200);
    let rule = GaussRule::jacobi(5, &large, &large, 96).unwrap();
    let mass = rule.integrate(|_| f(1)).unwrap();
    assert_eq!(mass, Float::pi(256, Nearest).sqrt(96, Nearest).ldexp(-100));
    assert!(rule.integrate(|x| x.clone()).unwrap().is_zero());
}

#[test]
fn generalized_laguerre_moments_and_exponent_validation() {
    assert_eq!(
        GaussRule::generalized_laguerre(6, &f(0), 128),
        GaussRule::laguerre(6, 128)
    );
    for alpha in [f(-1).ldexp(-1), f(1).ldexp(-2), f(3)] {
        let mut moment = (&alpha + f(1)).gamma(256, Nearest);
        moments(
            &GaussRule::generalized_laguerre(10, &alpha, 144).unwrap(),
            |k| {
                if k > 0 {
                    moment = &moment * (&alpha + f(k as i32));
                }
                moment.clone()
            },
        );
    }
    for bad in [f(-1), f(-2), Float::infinity(128), Float::nan(128)] {
        assert_eq!(
            GaussRule::generalized_laguerre(1, &bad, 96),
            Err(Error::Domain)
        );
        assert_eq!(GaussRule::jacobi(1, &bad, &f(0), 96), Err(Error::Domain));
        assert_eq!(GaussRule::jacobi(1, &f(0), &bad, 96), Err(Error::Domain));
    }
    assert_eq!(GaussRule::jacobi(0, &f(0), &f(1), 96), Err(Error::Domain));
    assert_eq!(
        GaussRule::generalized_laguerre(3, &f(1), 0),
        Err(Error::Domain)
    );
}
