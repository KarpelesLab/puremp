//! Batch adapter for analytic_differential.py. Each row has one precision,
//! an exact dyadic argument and a short family-specific integer payload.
use puremp::{
    Complex, Error, Float, Int, Rational, Result,
    RoundingMode::{self, *},
    lfunctions::{
        DirichletCharacter, DirichletSeries, PeriodicDirichletSeries, QuadraticZeta,
        checked_completed_zeta_derivative, checked_gamma_c, checked_gamma_c_derivative,
        checked_gamma_r, checked_gamma_r_derivative,
    },
};
use std::io::{self, BufRead};

type C = Complex<Float>;

fn run(line: &str) -> Result<()> {
    let mut fields = line.split_ascii_whitespace();
    let family = fields.next().unwrap();
    let p: u64 = fields.next().unwrap().parse().unwrap();
    let shift: i64 = fields.next().unwrap().parse().unwrap();
    let mut next = || {
        let n = fields.next().unwrap().parse::<Int>().unwrap();
        let bits = u64::from(n.bit_len() - n.trailing_zeros()).max(1);
        Float::from_int_exp(&n, -shift, bits, Nearest)
    };
    let s = C::new(next(), next());
    let check = |name, f: &dyn Fn(RoundingMode) -> Result<C>| {
        print!(" {name}");
        // Same order as differential.BINARY. Fractions preserve every bit.
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            match f(mode) {
                Ok(x) => {
                    for y in [&x.re, &x.im] {
                        assert_eq!(y.precision(), p);
                        print!(" {}", y.to_rational().unwrap());
                    }
                }
                Err(e) => print!(" {e:?} {e:?}"),
            }
        }
    };
    let real = |x: Float| C::new(x, Float::zero(p));
    if family == "finite" {
        let series = DirichletSeries::new(fields.map(|x| x.parse().unwrap()).collect())?;
        if s.im.is_zero() {
            let k = s.re.trunc().unwrap();
            if s.re == Float::from_int(&k, s.re.precision(), Nearest) {
                let k = i32::try_from(k.to_i64().unwrap()).unwrap();
                print!(" exact {}", series.partial_sum_at_integer(k)?);
            }
            check("real_finite", &|m| {
                series.checked_partial_sum(&s.re, p, m).map(real)
            });
            check("real_finite_d", &|m| {
                series.checked_partial_sum_derivative(&s.re, p, m).map(real)
            });
        }
        check("finite", &|m| series.checked_complex_partial_sum(&s, p, m));
        check("finite_d", &|m| {
            series.checked_complex_partial_sum_derivative(&s, p, m)
        });
        println!();
        return Ok(());
    }
    let params: Vec<i64> = fields.map(|x| x.parse().unwrap()).collect();
    let one = s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest);
    match family {
        "periodic" => {
            let q = |a: i64, b: i64| Rational::new(Int::from(a), Int::from(b));
            let coefficients = params
                .chunks_exact(3)
                .map(|v| Complex::new(q(v[0], v[2]), q(v[1], v[2])))
                .collect();
            let period = PeriodicDirichletSeries::from_complex(coefficients)?;
            if !one || period.residue().is_zero() {
                check("periodic", &|m| period.checked_complex_value(&s, p, m));
                check("periodic_d", &|m| {
                    period.checked_complex_derivative(&s, p, m)
                });
            }
            check("regular", &|m| period.checked_complex_regularized(&s, p, m));
            check("regular_d", &|m| {
                period.checked_complex_regularized_derivative(&s, p, m)
            });
        }
        "zeta" => {
            if !one {
                check("zeta", &|m| s.checked_zeta(p, m));
                check("zeta_d", &|m| s.checked_zeta_derivative(p, m));
            }
            if one
                || (s.im.is_zero()
                    && s.re.is_sign_negative()
                    && s.checked_zeta(1, Nearest)?.re.is_zero())
            {
                assert_eq!(
                    s.checked_zeta_log_derivative(p, Nearest),
                    Err(Error::Domain)
                );
            } else {
                check("zeta_log_d", &|m| s.checked_zeta_log_derivative(p, m));
                if s.im.is_zero() {
                    check("real_zeta_log_d", &|m| {
                        s.re.checked_zeta_log_derivative(p, m).map(real)
                    });
                }
            }
            check("regular", &|m| s.checked_zeta_regularized(p, m));
            check("regular_d", &|m| {
                s.checked_zeta_regularized_derivative(p, m)
            });
            check("xi", &|m| s.checked_riemann_xi(p, m));
            check("xi_d", &|m| s.checked_riemann_xi_derivative(p, m));
        }
        "hurwitz" => {
            let a = Rational::new(Int::from(params[0]), Int::from(params[1]));
            if !one {
                check("hurwitz", &|m| s.checked_hurwitz_zeta_rational(&a, p, m));
                check("hurwitz_d", &|m| {
                    s.checked_hurwitz_zeta_derivative_rational(&a, p, m)
                });
            }
            check("regular", &|m| {
                s.checked_hurwitz_zeta_regularized_rational(&a, p, m)
            });
            check("regular_d", &|m| {
                s.checked_hurwitz_zeta_regularized_derivative_rational(&a, p, m)
            });
            let t = Float::from_rational(&a, 64, Nearest);
            if t.to_rational().unwrap() == a {
                if !one {
                    check("float_hurwitz", &|m| s.checked_hurwitz_zeta(&t, p, m));
                    check("float_hurwitz_d", &|m| {
                        s.checked_hurwitz_zeta_derivative(&t, p, m)
                    });
                }
                check("float_regular", &|m| {
                    s.checked_hurwitz_zeta_regularized(&t, p, m)
                });
                check("float_regular_d", &|m| {
                    s.checked_hurwitz_zeta_regularized_derivative(&t, p, m)
                });
            }
        }
        "stieltjes" => {
            let a = Rational::new(Int::from(params[0]), Int::from(params[1]));
            let n = params[2] as u64;
            let t = Float::from_rational(&a, 64, Nearest);
            check("stieltjes", &|m| {
                let single = Float::checked_generalized_stieltjes_rational(n, &a, p, m)?;
                let values = Float::checked_generalized_stieltjes_constants_rational(n, &a, p, m)?;
                assert_eq!(values.len(), n as usize + 1);
                assert!(values.iter().all(|x| x.precision() == p));
                assert_eq!(values.last(), Some(&single));
                if a == Rational::ONE {
                    assert_eq!(Float::checked_stieltjes(n, p, m)?, single);
                    assert_eq!(Float::checked_stieltjes_constants(n, p, m)?, values);
                } else if t.to_rational().unwrap() == a {
                    assert_eq!(t.checked_generalized_stieltjes(n, p, m)?, single);
                    assert_eq!(t.checked_generalized_stieltjes_constants(n, p, m)?, values);
                }
                Ok(real(single))
            });
        }
        "high_gamma" => {
            check("scaled_gamma", &|m| {
                let g = s.checked_gamma(p, m)?;
                Ok(C::new(
                    g.re.checked_ldexp(params[0])?,
                    g.im.checked_ldexp(params[0])?,
                ))
            });
            check("log_gamma", &|m| s.checked_ln_gamma(p, m));
            check("theta", &|m| {
                s.im.checked_riemann_siegel_theta(p, m).map(real)
            });
        }
        "gamma" => {
            check("gamma", &|m| s.checked_gamma(p, m));
            check("log_gamma", &|m| s.checked_ln_gamma(p, m));
            check("gamma_r", &|m| checked_gamma_r(&s, p, m));
            check("gamma_c", &|m| checked_gamma_c(&s, p, m));
            check("gamma_r_d", &|m| checked_gamma_r_derivative(&s, p, m));
            check("gamma_c_d", &|m| checked_gamma_c_derivative(&s, p, m));
        }
        "psi" => {
            check("gamma", &|m| s.checked_gamma(p, m));
            check("log_gamma", &|m| s.checked_ln_gamma(p, m));
            check("psi", &|m| s.checked_digamma(p, m));
            check("polygamma", &|m| {
                s.checked_polygamma(params[0] as u64, p, m)
            });
        }
        "gram" => {
            check("gram", &|m| {
                Float::checked_gram_point(params[0], p, m).map(real)
            });
            check("theta_d", &|m| {
                s.im.checked_riemann_siegel_theta_derivative(p, m).map(real)
            });
        }
        "critical" => {
            check("theta", &|m| {
                s.im.checked_riemann_siegel_theta(p, m).map(real)
            });
            check("hardy_z", &|m| s.im.checked_hardy_z(p, m).map(real));
            check("hardy_z_d", &|m| {
                s.im.checked_hardy_z_derivative(p, m).map(real)
            });
            check("xi", &|m| s.checked_riemann_xi(p, m));
            check("xi_d", &|m| s.checked_riemann_xi_derivative(p, m));
        }
        "alternating" => {
            check("eta", &|m| s.checked_dirichlet_eta(p, m));
            check("beta", &|m| s.checked_dirichlet_beta(p, m));
            check("eta_d", &|m| s.checked_dirichlet_eta_derivative(p, m));
            check("beta_d", &|m| s.checked_dirichlet_beta_derivative(p, m));
        }
        "quadratic" => {
            let field = QuadraticZeta::new(params[0])?;
            assert_eq!(field.discriminant(), params[0]);
            if one {
                check("residue", &|m| field.checked_residue(p, m).map(real));
                check("finite_part", &|m| {
                    field.checked_finite_part(p, m).map(real)
                });
                check("euler_kronecker", &|m| {
                    field.checked_euler_kronecker(p, m).map(real)
                });
            } else {
                check("quadratic", &|m| field.checked_complex_zeta(&s, p, m));
                check("quadratic_d", &|m| {
                    field.checked_complex_zeta_derivative(&s, p, m)
                });
                if s.im.is_zero() {
                    check("real_quadratic", &|m| {
                        field.checked_zeta(&s.re, p, m).map(real)
                    });
                    check("real_quadratic_d", &|m| {
                        field.checked_zeta_derivative(&s.re, p, m).map(real)
                    });
                }
                if !s.re.is_zero() || !s.im.is_zero() {
                    check("completed", &|m| field.checked_completed_zeta(&s, p, m));
                    check("completed_d", &|m| {
                        field.checked_completed_zeta_derivative(&s, p, m)
                    });
                }
            }
            check("xi", &|m| field.checked_xi(&s, p, m));
            check("xi_d", &|m| field.checked_xi_derivative(&s, p, m));
        }
        "sums" | "l" => {
            let [q, order, k, j, n, table @ ..] = params.as_slice() else {
                unreachable!()
            };
            let phases: Vec<_> = table.iter().map(|&e| usize::try_from(e).ok()).collect();
            let base = DirichletCharacter::from_exponents(table.len(), *order as usize, &phases)?;
            let chi = base.pow(*k as u64).induce(*q as usize)?;
            if family == "sums" {
                let other = base.pow(*j as u64).induce(*q as usize)?;
                let index = n.rem_euclid(*q) as usize;
                check("value", &|m| chi.checked_value(index, p, m));
                check("gauss", &|m| chi.checked_gauss_sum(p, m));
                check("frequency", &|m| chi.checked_gauss_sum_at(*n, p, m));
                check("jacobi", &|m| chi.checked_jacobi_sum(&other, p, m));
                let primitive = chi.primitive();
                check("root", &|m| primitive.checked_root_number(p, m));
            } else {
                check("l", &|m| chi.checked_complex_l(&s, p, m));
                check("l_d", &|m| chi.checked_complex_l_derivative(&s, p, m));
                if chi.is_real() && s.im.is_zero() {
                    check("real_l_d", &|m| {
                        chi.checked_l_derivative(&s.re, p, m).map(real)
                    });
                }
                let zero = if s.im.is_zero() && (s.re.is_zero() || s.re.is_sign_negative()) {
                    let value = chi.checked_complex_l(&s, 1, Nearest)?;
                    value.re.is_zero() && value.im.is_zero()
                } else {
                    false
                };
                if zero {
                    assert_eq!(
                        chi.checked_complex_l_log_derivative(&s, p, Nearest),
                        Err(Error::Domain)
                    );
                } else {
                    check("l_log_d", &|m| {
                        chi.checked_complex_l_log_derivative(&s, p, m)
                    });
                    if chi.is_real() && s.im.is_zero() {
                        check("real_l_log_d", &|m| {
                            chi.checked_l_log_derivative(&s.re, p, m).map(real)
                        });
                    }
                }
                if !(chi.modulus() == 1 && s.re.is_zero() && s.im.is_zero()) {
                    check("completed", &|m| chi.checked_completed_l(&s, p, m));
                    check("completed_d", &|m| {
                        let slope = chi.checked_completed_l_derivative(&s, p, m)?;
                        if chi.modulus() == 1 {
                            assert_eq!(slope, checked_completed_zeta_derivative(&s, p, m)?);
                        }
                        Ok(slope)
                    });
                }
            }
        }
        _ => unreachable!(),
    }
    println!();
    Ok(())
}

fn main() -> Result<()> {
    for line in io::stdin().lock().lines() {
        run(&line.unwrap())?;
    }
    Ok(())
}
