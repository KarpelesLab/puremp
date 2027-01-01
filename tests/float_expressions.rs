//! Real expression parser, checked arithmetic and per-operation rounding.
#![cfg(feature = "float")]
use puremp::{Error, Float, RoundingMode::*};
#[test]
fn precedence_and_functions() {
    for (s, want) in [
        ("-2^2", -4.),
        ("(-2)^2", 4.),
        ("2^3^2", 512.),
        ("2^-2", 0.25),
        ("4 - 2 - 3 ", -1.),
        ("12/2/3", 2.),
        ("  2 + 3*4", 14.),
        ("2*-3^2", -18.),
        ("sinpi(1 / 2) + sqrt(4)", 3.),
        ("exp2m1(3)", 7.),
        ("exp10m1(2)", 99.),
        ("log2p1(7)", 3.),
        ("log10p1(99)", 2.),
        ("sinc(0)", 1.),
        ("sincpi(3)", 0.),
        ("exprel(0)", 1.),
        ("expm1mx(-0)", 0.),
        ("log1pmx(-0)", 0.),
        ("cosm1(0)", 0.),
        ("cospi_m1(1 / 2)", -1.),
        ("si(1)", 0.946083070367183),
        ("ci(1)", 0.33740392290096816),
        ("cin(1)", 0.23981174200056474),
        ("shi(1)", 1.0572508753757286),
        ("chi(1)", 0.8378669409802082),
        ("ei(1)", 1.8951178163559368),
        ("e1(1)", 0.21938393439552029),
        ("fresnel_c(1)", 0.7798934003768229),
        ("fresnel_s(1)", 0.43825914739035476),
        ("coshm1(0)", 0.),
        ("sinhc(0)", 1.),
        ("tanhc(-0)", 1.),
        ("asinhc(0)", 1.),
        ("sigmoid(0)", 0.5),
        ("logit(1/2)", 0.),
        ("logit(sigmoid(-2))", -2.),
        ("log_sigmoid(1000) * exp(1000)", -1.),
        ("softplus(-1000) * exp(1000)", 1.),
        (" .25e+2 + 1.E-1 ", 25.1),
        ("fma(hypot(3,4),2,-1)", 9.),
        ("lerp(3, 7, 1.25)", 8.),
        ("midpoint(-8, 2)", -3.),
        ("atan2(1,0)*2/pi", 1.),
        ("pow(-2,3) + gamma(4)", -2.),
        ("zeta(-2)", 0.),
        ("ln(e)", 1.),
    ] {
        let x = Float::eval(s, 128, Nearest).unwrap();
        assert_eq!(x.to_f64(), want, "{s}");
        assert_eq!(x.precision(), 128);
    }
    assert!(Float::eval("-0", 64, Nearest).unwrap().is_sign_negative());
}
#[test]
fn precise_literals_and_constants() {
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(Float::eval("pi", 257, mode).unwrap(), Float::pi(257, mode));
        assert_eq!(
            Float::eval("ln2", 257, mode).unwrap(),
            Float::ln2(257, mode)
        );
        let x = Float::from_rational(&"1/10".parse().unwrap(), 19, mode);
        assert_eq!(Float::eval("0.1", 19, mode).unwrap(), x);
        assert_eq!(Float::eval("1e-1", 19, mode).unwrap(), x);
        assert_eq!(Float::eval("-1e-1", 19, mode).unwrap(), x.neg());
        assert_eq!(
            Float::eval("0.1 + .1", 19, mode).unwrap(),
            x.add(&x, 19, mode)
        );
    }
    assert_eq!(
        Float::eval("1.0000000000000000000000001e25 - 1e25", 128, Nearest)
            .unwrap()
            .to_f64(),
        1.
    );
    assert_eq!(Float::eval("1+0.125-1", 3, Nearest).unwrap().to_f64(), 0.);
}
#[test]
fn malformed_and_bounded() {
    let eval = |s: &str| Float::eval(s, 64, Nearest);
    for s in [
        "",
        ".",
        "1e",
        "1e-",
        "1.0.1",
        "(1+2",
        "x",
        "sin()",
        "exprel()",
        "coshm1()",
        "asinhc(0,0)",
        "cospi_m1(1,2)",
        "2pi",
        "1 2",
        "3π",
        "1,2",
        "2**2",
        "e()",
        "pow(1)",
        "fma(1,2)",
        "sqrt(1,2)",
        "e\0",
    ] {
        assert_eq!(eval(s), Err(Error::Parse), "{s}");
    }
    assert_eq!(eval("1/-0"), Err(Error::DivisionByZero));
    assert_eq!(eval("ci(0)"), Err(Error::Domain));
    assert_eq!(eval("chi(-1)"), Err(Error::Domain));
    assert_eq!(eval("sqrt(-1)"), Err(Error::Domain));
    assert_eq!(eval("logit(0)"), Err(Error::Domain));
    assert_eq!(eval("logit(1)"), Err(Error::Domain));
    assert_eq!(eval("log1pmx(-1)"), Err(Error::Domain));
    assert_eq!(eval("log2p1(-1)"), Err(Error::Domain));
    assert_eq!(eval("log10p1(-2)"), Err(Error::Domain));
    assert_eq!(eval("1e-9999999"), Err(Error::ResourceLimit));
    assert_eq!(Float::eval("1", 0, Nearest), Err(Error::Domain));
    assert_eq!(Float::eval("1", 65537, Nearest), Err(Error::ResourceLimit));
    assert_eq!(eval(&" ".repeat(16385)), Err(Error::ResourceLimit));
    for prefix in ["(", "-", "sin(", "1^"] {
        assert_eq!(eval(&prefix.repeat(65)), Err(Error::ResourceLimit));
    }
}

#[test]
fn small_differences_respect_the_expression_rounding_mode() {
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let eval = |s: &str| Float::eval(s, 53, mode).unwrap();
        let x = eval("2^-20000");
        assert_eq!(eval("cin(2^-20000)"), x.checked_cin(53, mode).unwrap());
        assert_eq!(eval("coshm1(2^-20000)"), x.coshm1(53, mode));
        assert_eq!(eval("sinhc(2^-20000)"), x.sinhc(53, mode));
        assert_eq!(eval("tanhc(2^-20000)"), x.tanhc(53, mode));
        assert_eq!(eval("asinhc(2^-20000)"), x.asinhc(53, mode));
        assert_eq!(eval("sigmoid(2^-20000)"), x.sigmoid(53, mode));
        assert_eq!(eval("softplus(2^-20000)"), x.softplus(53, mode));
        assert_eq!(eval("log_sigmoid(2^-20000)"), x.log_sigmoid(53, mode));
        assert_eq!(eval("logit(2^-20000)"), x.logit(53, mode));
        assert_eq!(eval("exprel(2^-20000)"), x.exprel(53, mode));
        assert_eq!(eval("expm1mx(2^-20000)"), x.expm1mx(53, mode));
        assert_eq!(eval("log1pmx(-2^-20000)"), x.neg().log1pmx(53, mode));
        assert_eq!(eval("cosm1(2^-20000)"), x.cosm1(53, mode));
        assert_eq!(eval("cospi_m1(2^-20000)"), x.cospi_m1(53, mode));
    }
}

#[test]
fn real_function_catalog_and_arity() {
    use puremp::RealFunction;
    let mut names = std::collections::BTreeSet::new();
    for &f in RealFunction::ALL {
        assert!(names.insert(f.name()), "duplicate {}", f.name());
        assert!(f.parameters().len() <= 4);
        assert_eq!(
            RealFunction::get(f.name()).unwrap().parameters(),
            f.parameters()
        );
        let wrong = vec![Float::zero(1); f.parameters().len() + 1];
        assert_eq!(f.evaluate(&wrong, 64, Nearest), Err(Error::Parse));
    }
    assert!(RealFunction::get("unknown").is_none());
    assert_eq!(
        RealFunction::get("hardy_z").is_some(),
        cfg!(feature = "complex")
    );
    assert_eq!(
        RealFunction::get("quadratic_l").is_some(),
        cfg!(feature = "lfunctions")
    );
    let f = RealFunction::get("polygamma").unwrap();
    assert_eq!(f.parameters(), &["n", "x"]);
    let n = Float::from_f64(1., 2, Nearest);
    let x = Float::from_f64(1.5, 100, Nearest).next_up();
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            f.evaluate(&[n.clone(), x.clone()], 57, mode),
            x.checked_polygamma(1, 57, mode)
        );
    }
    let pi = RealFunction::get("pi").unwrap();
    assert_eq!(pi.evaluate(&[], 0, Nearest), Err(Error::Domain));
    assert_eq!(
        pi.evaluate(&[], 80, Nearest),
        Float::checked_pi(80, Nearest)
    );
}

#[test]
fn checked_special_functions_and_integer_parameters() {
    let eval = |s| Float::eval(s, 90, Nearest);
    for (s, f) in [
        ("rootn(125,3)", "5"),
        ("powi(-2,-3)", "-1/8"),
        ("pow_ratio(-8,4,6)", "4"),
        ("chebyshev_t(4,0)", "1"),
        ("bessel_j(1,0)", "0"),
        ("spherical_bessel_j(0,0)", "1"),
        ("gamma_p(2,0)", "0"),
        ("regularized_beta(1,1,1/2)", "1/2"),
        ("hypergeometric_2f1(-1,2,2,1/4)", "3/4"),
        ("hurwitz_zeta(2,1)", "zeta(2)"),
        ("stieltjes(0)", "euler_gamma"),
        ("generalized_stieltjes(1,1)", "stieltjes(1)"),
        ("polygamma(1,1)", "zeta(2)"),
        ("jacobi_sn(0,1/2)", "0"),
    ] {
        assert_eq!(eval(s).unwrap(), eval(f).unwrap(), "{s}");
    }
    assert_eq!(eval("legendre(-1,1)"), Err(Error::Domain));
    assert_eq!(eval("polylog(1.5,0)"), Err(Error::Domain));
    assert_eq!(eval("stieltjes(1/2)"), Err(Error::Domain));
    assert_eq!(eval("polygamma(2^1000000,1)"), Err(Error::ResourceLimit));
    assert_eq!(eval("hypergeometric_2f1(1,1,2)"), Err(Error::Parse));
    assert_eq!(eval("gamma_p(1,2,3)"), Err(Error::Parse));
}

#[cfg(feature = "lfunctions")]
#[test]
fn analytic_expressions() {
    let eval = |s| Float::eval(s, 100, TowardPositive).unwrap();
    assert_eq!(eval("dirichlet_eta(1)"), eval("ln2"));
    assert_eq!(eval("dirichlet_beta(1)"), eval("quadratic_l(-4,1)"));
    assert_eq!(eval("riemann_xi(0)"), eval("1/2"));
    assert!(eval("riemann_xi_derivative(1/2)").is_zero());
    assert_eq!(
        eval("riemann_xi_derivative(0)"),
        Float::eval(
            "-riemann_xi_derivative(1)",
            100,
            puremp::RoundingMode::TowardNegative
        )
        .unwrap()
    );
    assert_eq!(eval("gamma_r(1)"), eval("1"));
    assert_eq!(eval("gamma_c(1)"), eval("gamma_r(2)"));
    assert!(eval("gamma_r_derivative(1)") < eval("0"));
    assert!(eval("gamma_c_derivative(1)") < eval("0"));
    assert_eq!(
        eval("completed_zeta(2)"),
        eval("quadratic_completed_l(1,2)")
    );
    assert_eq!(
        eval("completed_zeta_derivative(2)"),
        eval("quadratic_completed_l_derivative(1,2)")
    );
    assert!(eval("quadratic_completed_l_derivative(-4,1/2)").is_zero());
    assert!(eval("hardy_z_derivative(0)").is_zero());
    let delta = puremp::lfunctions::LevelOneCuspForm::discriminant();
    assert_eq!(
        eval("delta_l(6)"),
        delta.checked_l(6, 100, TowardPositive).unwrap()
    );
    assert_eq!(eval("delta_completed_l(4)"), eval("delta_completed_l(8)"));
    assert_eq!(eval("zeta_regularized(1)"), eval("euler_gamma"));
    assert_eq!(
        eval("hurwitz_zeta_derivative(0,1)"),
        eval("zeta_derivative(0)")
    );
    assert_eq!(
        eval("quadratic_l_derivative(1,2)"),
        eval("zeta_derivative(2)")
    );
    assert_eq!(
        eval("quadratic_l_log_derivative(1,2)"),
        eval("zeta_log_derivative(2)")
    );
    let beta = puremp::lfunctions::DirichletCharacter::quadratic(-4).unwrap();
    assert_eq!(
        eval("quadratic_l_log_derivative(-4,2)"),
        beta.checked_l_log_derivative(&eval("2"), 100, TowardPositive)
            .unwrap()
    );
}

#[cfg(feature = "lfunctions")]
#[test]
fn quadratic_zeta_expressions() {
    let eval = |s| Float::eval(s, 100, TowardPositive);
    assert_eq!(eval("quadratic_zeta(5,-1)"), eval("1/30"));
    assert_eq!(eval("quadratic_zeta_derivative(5,-2)"), eval("0"));
    assert_eq!(eval("quadratic_zeta_residue(-4)"), eval("pi/4"));
    assert_eq!(eval("quadratic_xi(-4,0)"), eval("1/4"));
    let v = eval("quadratic_completed_zeta(5,-2)").unwrap();
    assert_eq!(eval("quadratic_completed_zeta(5,3)"), Ok(v));
    assert_eq!(eval("quadratic_zeta(-4,1)"), Err(Error::Domain));
    assert_eq!(eval("quadratic_zeta(5/2,-1)"), Err(Error::Domain));
    assert_eq!(eval("quadratic_xi(1,0)"), Err(Error::Domain));
}

#[cfg(feature = "complex")]
#[test]
fn gram_point_and_theta_expression() {
    assert_eq!(
        Float::eval("gram_point(-1)", 80, Nearest),
        Float::checked_gram_point(-1, 80, Nearest)
    );
    assert_eq!(
        Float::eval("riemann_siegel_theta_derivative(0)", 80, Nearest),
        Float::zero(80).checked_riemann_siegel_theta_derivative(80, Nearest)
    );
    assert_eq!(
        Float::eval("gram_point(1/2)", 80, Nearest),
        Err(Error::Domain)
    );
}
