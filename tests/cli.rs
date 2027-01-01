//! End-to-end calculator checks using the built executable.
#![cfg(feature = "cli")]

use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

fn cli(args: &[&str], input: &str) -> Output {
    let mut process = Command::new(env!("CARGO_BIN_EXE_puremp"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    process
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    process.wait_with_output().unwrap()
}

fn run(args: &[&str], input: &str) -> String {
    let out = cli(args, input);
    assert!(out.status.success(), "{out:?}");
    assert!(out.stderr.is_empty(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
}

#[cfg(feature = "float")]
#[test]
fn binary_loss_and_curvature() {
    assert_eq!(
        run(
            &["--approx", "6"],
            "binary_cross_entropy_with_logits(2, 3/4)\nsigmoid_derivative(0)\n"
        ),
        "0.626928\n0.250000\n"
    );
}

#[test]
fn exact_arithmetic_and_precedence() {
    let input = "1/3+1/6\n-2**2\n2**-2\n2**3**2\n1.5e-3+2E-3\n.5\n0xff+0o10+0b11\n-7%3\n";
    assert_eq!(run(&[], input), "1/2\n-4\n1/4\n512\n7/2000\n1/2\n266\n-1\n");
    let input = "sqrt(81/16)\nround(5/2)\nround(-7/2)\nfrac(-7/3)\ntrunc(-7/3)\nrecip(-2/7)\napprox(355/113,10)\ncf(3,7,16)\nmin(3,4,1/2)\nmax(-2,-3)\n";
    assert_eq!(
        run(&[], input),
        "9/4\n2\n-4\n-1/3\n-2\n-7/2\n22/7\n355/113\n1/2\n-2\n"
    );
}

#[test]
fn modular_and_number_theory() {
    let input = "mod(-7,3)\nmodpow(2,100,17)\nmodpow(3,-1,11)\nmodinv(-3,11)\ncrt(1,2,2,3,3,5)\nmodpow(sqrtmod(4,7),2,7)\norder(2,7)\nprimitive_root(7)\njacobi(2,3)\nkronecker(3,2)\n";
    assert_eq!(run(&[], input), "2\n16\n4\n7\n23\n4\n3\n3\n-1\n-1\n");
    let input = "phi(20)\nmu(6)\nlambda(8)\ntau(12)\nsigma(6,2)\nisprime(97)\nisprime(91)\nprevprime(10)\nnextprime(10)\n";
    assert_eq!(run(&[], input), "8\n1\n2\n6\n50\n1\n0\n7\n11\n");
    let input = "fact(20)\nfib(100)\nlucas(10)\nbinom(8,3)\nbinom(-4,2)\niroot(-28,3)\n";
    assert_eq!(
        run(&[], input),
        "2432902008176640000\n354224848179261915075\n123\n56\n10\n-3\n"
    );
}

#[test]
fn commands_and_bindings() {
    let input = "x = 15**2\ny=x/2\n:base 16\n:vars\n:base 10\n:factor -360\n:cf 355/113\n:clear\n:vars\n:quit\n42\n";
    assert_eq!(
        run(&[], input),
        "x = e1\ny = 225/2\n-1 * 2^3 * 3^2 * 5\n[3, 7, 16]\n(no variables bound)\n"
    );
    let help = run(&["--help"], "");
    assert_eq!(run(&[], ":help\n"), help);
    for name in ["modpow", "isprime", "sqrt", ":factor", ":clear", ":exact"] {
        assert!(help.contains(name), "{name}");
    }
    assert!(run(&["-V"], "").contains(puremp::VERSION));
}

#[test]
fn failed_lines_recover_without_rebinding() {
    for text in [
        "x=1/0",
        "x=0**-1",
        "x=1 trailing",
        "1e-",
        "1.2.3",
        "x=foo(1)",
        "x=cf(1,0)",
        "recip(0)",
        "approx(2,0)",
        "fact(-2)",
        "sqrt(-1)",
        "iroot(-2,2)",
        "mod(1,0)",
        "crt(1,0)",
        "crt(1,2,2,4)",
        "crt(1,2,3)",
        "modinv(4,6)",
        "modpow(4,-1,6)",
        "gcd(1/2,3)",
        "jacobi(2,2)",
        "sqrtmod(1,9)",
        "prevprime(2)",
        "min()",
        ":factor 0",
        ":base 65",
        ":unknown",
        ":cf 2/0",
        "🦀",
        "2**2147483647",
        "fact(18446744073709551615)",
    ] {
        let result = run(&[], &format!("x=7\n{text}\nx\n"));
        assert!(
            result.starts_with("error: ") && result.ends_with("\n7\n"),
            "{text}: {result}"
        );
    }
    let input = format!("{}1\n2+3\n", "-".repeat(5000));
    assert_eq!(run(&[], &input), "error: expression nested too deeply\n5\n");
}

#[test]
fn one_shot_options_and_exit_status() {
    assert_eq!(run(&["--base", "16", "--eval", "2**8 - 1"], ""), "ff\n");
    assert_eq!(run(&["-e", "-2/3"], ""), "-2/3\n");
    for args in [
        &["--unknown"][..],
        &["-e", "1/0"],
        &["-e"],
        &["-e", "a=1"],
        &["--base", "1"],
        &["--approx", "-1"],
    ] {
        let out = cli(args, "");
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(
            String::from_utf8(out.stderr)
                .unwrap()
                .starts_with("error: ")
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn pi_digits_preserve_width_and_bypass_session_formatting() {
    let examples = [
        (&["--pi-digits", "0"][..], "3"),
        (&["--pi-digits", "6"], "3.141592"),
        (&["--pi-digits", "32"], "3.14159265358979323846264338327950"),
        (&["--pi-hex", "0"], "3"),
        (&["--pi-hex", "13"], "3.243f6a8885a30"),
        (&["--pi-hex-block", "0", "8"], "243f6a88"),
        (&["--pi-hex-block", "47", "12"], "0082efa98ec4"),
        (&["--pi-hex-block", "314", "12"], "5a59b59c30d5"),
        (&["--pi-hex-block", "18446744073709551615", "0"], ""),
    ];
    for (args, expected) in examples {
        assert_eq!(run(args, ""), format!("{expected}\n"));
        let line = format!(":{}\n", args.join(" ").trim_start_matches("--"));
        assert_eq!(run(&["--approx", "1"], &line), format!("{expected}\n"));
    }
    let digits = run(&["--pi-digits", "3141"], "");
    assert_eq!(digits.len(), 3144);
    assert!(digits.ends_with("47734549202605414665925201497442\n"));
    let session = ":base 16\n:pi-digits 5\n255\n:approx 3\n:pi-hex-block 12 7\n1/3\n:exact\n255\n";
    assert_eq!(run(&[], session), "3.14159\nff\n08d3131\n0.333\nff\n");
    let help = run(&["--help"], "");
    for name in [
        "--pi-digits",
        "--pi-hex ",
        "--pi-hex-block",
        ":pi-digits",
        ":pi-hex ",
        ":pi-hex-block",
        "verify_machin",
        "best_pi",
    ] {
        assert!(help.contains(name), "{name}");
    }
}

#[cfg(feature = "float")]
#[test]
fn invalid_pi_requests_fail_without_partial_output() {
    for args in [
        &["--pi-digits"][..],
        &["--pi-digits", "-1"],
        &["--pi-digits", "16777217"],
        &["--pi-digits", "8", "9"],
        &["--pi-hex", "2.5"],
        &["--pi-hex", "4294967296"],
        &["--pi-hex-block", "12"],
        &["--pi-hex-block", "1", "2", "3"],
        &["--pi-hex-block", "-1", "4"],
        &["--pi-hex-block", "18446744073709551616", "0"],
        &["--pi-hex-block", "67108865", "1"],
        &["--pi-hex-block", "0", "4097"],
        &["--pi-hex", "1", "--pi-digits", "1"],
        &["-e", "1", "--pi-digits", "1"],
        &["--pi-hex", "2", "-e", "1"],
    ] {
        let out = cli(args, "");
        assert!(!out.status.success(), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(out.stderr.starts_with(b"error: "), "{args:?}");
    }
    for cmd in [
        ":pi-digits",
        ":pi-digits 0 1",
        ":pi-hex bad",
        ":pi-hex-block 0",
        ":pi-hex-block 1 2 3",
        ":pi-hex-block 0 -1",
    ] {
        let out = run(&[], &format!("x = 7\n{cmd}\nx\n"));
        assert!(
            out.starts_with("error: ") && out.ends_with("\n7\n"),
            "{out}"
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn named_constant_fractions_and_exact_machin_checks() {
    let input = "best_pi(7)\nbest_pi(112)\nbest_pi(113)\nbest_pi_machin(314)\n\
                 best_tau(314)\nbest_golden_ratio(314)\nbest_e(314)\nbest_apery(314)\n\
                 tau(12)\n:approx 6\ntau()\ntau(12)\nx=best_pi(113)\n:exact\nx\n";
    assert_eq!(
        run(&[], input),
        "22/7\n333/106\n355/113\n355/113\n710/113\n377/233\n685/252\n351/292\n6\n6.283185\n6.000000\n355/113\n"
    );
    let input = "verify_machin(1,5,-4,239,1)\nverify_machin(9,5,-4,239,1)\n\
                 verify_machin(0,2,1,3,-1,7,-1)\nverify_machin(0)\nverify_machin(8)\n";
    assert_eq!(run(&[], input), "1\n0\n1\n1\n0\n");
    let names = run(&[], ":functions best_\n");
    for f in puremp::RealFunction::ALL {
        let signature = format!("best_{}(max_den)", f.name());
        assert_eq!(
            names.lines().any(|s| s == signature),
            f.parameters().is_empty(),
            "{signature}"
        );
    }
    assert_eq!(
        run(&[], ":functions verify_machin\n"),
        "verify_machin(a0, n1, a1, ...)\n"
    );
    for expr in [
        "best_pi()",
        "best_pi(0)",
        "best_pi(1/2)",
        "best_pi(2**4096)",
        "best_cos(10)",
        "best_nonexistent(1)",
        "verify_machin()",
        "verify_machin(1,2)",
        "verify_machin(1,1,1)",
        "verify_machin(1,-2,1)",
        "verify_machin(1,2**63,1)",
        "verify_machin(1/2,3,1)",
        "verify_machin(1,5/2,1)",
        "verify_machin(1,2,1/2)",
        "verify_machin(1,2,2**80)",
    ] {
        let out = cli(&["-e", expr], "");
        assert!(!out.status.success() && out.stdout.is_empty(), "{expr}");
        assert!(out.stderr.starts_with(b"error: "), "{expr}");
    }
}

#[cfg(feature = "float")]
#[test]
fn approximate_mode_is_opt_in_and_reversible() {
    let input = "x=1/3\nsin(0)\n:approx 12\nx\nsqrt(2)\nsin(pi()/6)\ntan(pi()/4)\nln(e())\nhypot(3,4)\natan2(1,1)\n:exact\nx\n";
    assert_eq!(
        run(&[], input),
        "error: sin requires approximate mode (use :approx)\n0.333333333333\n1.414213562373\n0.500000000000\n1.000000000000\n1.000000000000\n5.000000000000\n0.785398163397\n1/3\n"
    );
    assert_eq!(
        run(&["--approx", "40", "-e", "pi()"], ""),
        "3.1415926535897932384626433832795028841972\n"
    );
    for bad in ["ln(0)", "asin(2)", "sqrt(-1)", "exp(10**13)", ":approx -1"] {
        let result = run(&["--approx", "3"], &format!("{bad}\ncos(0)\n"));
        assert!(
            result.starts_with("error: ") && result.ends_with("1.000\n"),
            "{bad}: {result}"
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn stable_exponentials_and_cardinal_sines() {
    let input = "log2p1(exp2m1(1e-200))*1e200\nlog10p1(exp10m1(1e-200))*1e200\nlog1p(expm1(-1e-200))*1e200\nsinc(0)\nsincpi(3)\nsinpi(1/2)+cospi(1)\nexp2(3)+exp10(2)\n";
    assert_eq!(
        run(&["--approx", "4"], input),
        "1.0000\n1.0000\n-1.0000\n1.0000\n0.0000\n0.0000\n108.0000\n"
    );
    assert!(run(&["--approx", "4"], "log2p1(-1)\n").starts_with("error: "));
}

#[cfg(feature = "float")]
#[test]
fn relative_functions_and_small_cosine_differences() {
    let input = "exprel(0)\nexprel(1)\nexpm1mx(1e-200)*1e400\nlog1pmx(1e-200)*1e400\ncosm1(1e-200)*1e400\ncospi_m1(1e-200)*1e400\ncospi_m1(1/2)\n";
    assert_eq!(
        run(&["--approx", "6"], input),
        "1.000000\n1.718282\n0.500000\n-0.500000\n-0.500000\n-4.934802\n-1.000000\n"
    );
    let help = run(&["--help"], "");
    for name in ["exprel", "expm1mx", "log1pmx", "cosm1", "cospi_m1"] {
        assert!(help.contains(name));
        assert!(run(&[], &format!("{name}(0)\n")).contains("requires approximate mode"));
    }
    for bad in ["log1pmx(-1)", "cospi_m1(1,2)", "exprel()"] {
        assert!(run(&["--approx", "6"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "float")]
#[test]
fn logistic_probabilities_and_log_odds() {
    let input = "sigmoid(0)\nlogit(sigmoid(1))\nsoftplus(0)\nlog_sigmoid(1000)*exp(1000)\nlogit(1-1e-200)\nlogit(1/2+1e-200)*1e200\n";
    assert_eq!(
        run(&["--approx", "6"], input),
        "0.500000\n1.000000\n0.693147\n-1.000000\n460.517019\n4.000000\n"
    );
    let help = run(&["--help"], "");
    for name in ["sigmoid", "softplus", "log_sigmoid", "logit"] {
        assert!(help.contains(name));
        assert!(run(&[], &format!("{name}(0)\n")).contains("requires approximate mode"));
    }
    for bad in [
        "logit(0)",
        "logit(1)",
        "logit(1+1e-200)",
        "sigmoid(1,2)",
        "softplus()",
    ] {
        assert!(run(&["--approx", "6"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(not(feature = "float"))]
#[test]
fn exact_only_build_has_clear_diagnostic() {
    assert!(!run(&["--help"], "").contains("--approx"));
    assert_eq!(
        run(&[], "cospi_m1(0)\n"),
        "error: cospi_m1 requires the float feature\n"
    );
    assert!(run(&[], ":approx\npi()\n1/2\n").ends_with("requires the float feature\n1/2\n"));
    let help = run(&["--help"], "");
    let functions = run(&["--functions"], "");
    for option in ["--pi-digits", "--pi-hex", "--pi-hex-block"] {
        assert!(!help.contains(option));
        let out = cli(&[option, "1"], "");
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(
            String::from_utf8(out.stderr)
                .unwrap()
                .contains("requires the float feature")
        );
    }
    for name in ["best_pi", "verify_machin"] {
        assert!(!functions.contains(name));
        assert!(!help.contains(name));
    }
    let input =
        ":pi-digits 2\n:pi-hex 3\n:pi-hex-block 0 5\nbest_pi(7)\nverify_machin(1,2,-1,3,-1)\n";
    assert_eq!(
        run(&[], input)
            .matches("requires the float feature")
            .count(),
        5
    );
}

#[cfg(feature = "float")]
#[test]
fn hyperbolic_ratios_remainders_and_inverse_endpoints() {
    let input = concat!(
        "sinhc(0)\ntanhc(-1)\nasinhc(1)\ncoshm1(1e-200)*1e400\n",
        "sinh(asinh(2))\ncosh(acosh(3))\ntanh(atanh(1/4))\n",
        "acosh(1+1e-200)*1e100\natanh(1-1e-200)\natanh(-1+1e-200)\n",
    );
    assert_eq!(
        run(&["--approx", "6"], input),
        concat!(
            "1.000000\n0.761594\n0.881374\n0.500000\n",
            "2.000000\n3.000000\n0.250000\n",
            "1.414214\n230.605083\n-230.605083\n",
        )
    );
    let help = run(&["--help"], "");
    for name in [
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "coshm1", "sinhc", "tanhc", "asinhc",
    ] {
        assert!(help.split_whitespace().any(|word| word == name));
        assert!(run(&[], &format!("{name}(0)\n")).contains("requires approximate mode"));
    }
    for bad in [
        "atanh(1)",
        "atanh(-1-1e-200)",
        "acosh(1-1e-200)",
        "sinhc()",
        "coshm1(0,0)",
    ] {
        assert!(run(&["--approx", "6"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "float")]
#[test]
fn real_integrals() {
    let input = concat!(
        "si(1)\nci(1)\ncin(1)\nshi(1)\nchi(1)\n",
        "ei(1)\ne1(1)\nfresnel_c(1)\nfresnel_s(1)\ncin(-1e-200)*1e400\n",
    );
    assert_eq!(
        run(&["--approx", "6"], input),
        concat!(
            "0.946083\n0.337404\n0.239812\n1.057251\n0.837867\n",
            "1.895118\n0.219384\n0.779893\n0.438259\n0.250000\n",
        )
    );
    for bad in ["ci(0)", "chi(-1)", "ei(0)", "e1(-2)", "si()", "cin(0,1)"] {
        assert!(run(&["--approx", "6"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[test]
fn exact_special_values_and_function_discovery() {
    let input = "bernoulli(12)\neuler_number(6)\nbernoulli_polynomial(2,1/3)\neuler_polynomial(2,1/2)\npower_sum(100,3)\ngamma(7)\ndirichlet_beta(-2)\ndirichlet_eta(-1)\nhurwitz_zeta(-1,1/3)\nzeta(0)\nzeta(-5)\n";
    assert_eq!(
        run(&[], input),
        "-691/2730\n-61\n-1/18\n-1/4\n25502500\n720\n-1/2\n1/4\n1/36\n-1/2\n-1/252\n"
    );
    assert_eq!(
        run(&[], ":functions bern\n"),
        "bernoulli(n)\nbernoulli_polynomial(n, x)\n"
    );
    let functions = run(&["--functions"], "");
    let names: Vec<_> = functions
        .lines()
        .map(|x| x.split_once('(').unwrap().0)
        .collect();
    assert!(names.windows(2).all(|p| p[0] < p[1]));
    assert!(functions.contains("power_sum(end, k)"));
    assert_eq!(
        functions.contains("polygamma(n, x)"),
        cfg!(feature = "float")
    );
    assert_eq!(
        functions.contains("quadratic_l(d, s)"),
        cfg!(feature = "lfunctions")
    );
    for bad in [
        "euler_number(-1)",
        "power_sum(-1,2)",
        "hurwitz_zeta(-1,0)",
        "bernoulli(2049)",
        "zeta()",
        "dirichlet_eta(-18446744073709551615)",
    ] {
        assert!(
            run(&[], &format!("{bad}\n")).starts_with("error: "),
            "accepted {bad}"
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn special_function_arguments_and_constants() {
    assert_eq!(
        run(
            &["--approx", "10"],
            "stieltjes(1)\ngeneralized_stieltjes(2,1/3)\n"
        ),
        "-0.0728158455\n3.6191639096\n"
    );
    let input = "polygamma(1,1)\npolylog(2,1/2)\nbessel_j(1,0)\nhypergeometric_2f1(1,1,2,1/2)\neuler_gamma()\n";
    assert_eq!(
        run(&["--approx", "10"], input),
        "1.6449340668\n0.5822405265\n0.0000000000\n1.3862943611\n0.5772156649\n"
    );
    for bad in [
        "polygamma(1+1/10**80,1)",
        "polylog(1/2,1)",
        "legendre(-1,0)",
        "hypergeometric_2f1(1,2,3)",
        "generalized_stieltjes(1+1/10**80,1/3)",
    ] {
        assert!(
            run(&["--approx", "8"], &format!("{bad}\n")).starts_with("error: "),
            "accepted {bad}"
        );
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn modular_coefficients_and_l_values() {
    let critical = "delta_period_ratio(3,1)\ndelta_scaled_l_ratio(4,6)\n:approx 10\ndelta_l(6)\ndelta_completed_l(6)\nhardy_z_derivative(0)\n";
    assert_eq!(
        run(&[], critical),
        "691/1620\n25\n0.7921228386\n0.0015448794\n0.0000000000\n"
    );
    for bad in [
        "delta_period_ratio(2,1)",
        "delta_scaled_l_ratio(4/3,6)",
        "delta_period_ratio(13,3)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
    let input = "quadratic_l(-4,0)\nramanujan_tau(4)\nj_coefficient(-1)\nj_coefficient(1)\nsums_of_squares(2,5)\npartitions(100)\neisenstein_coefficient(4,2)\n:approx 10\ndirichlet_eta(1)\ndirichlet_beta(1)\nquadratic_l(-4,1)\nriemann_xi(0)\nriemann_siegel_theta(0)\nhardy_z(0)\nzeta_regularized(1)\nzeta_derivative(0)\nhurwitz_zeta(2,1/3)\n";
    assert_eq!(
        run(&[], input),
        "1/2\n-1472\n1\n196884\n8\n190569292\n2160\n0.6931471806\n0.7853981634\n0.7853981634\n0.5000000000\n0.0000000000\n-1.4603545088\n0.5772156649\n-0.9189385332\n10.0955971254\n"
    );
}

#[cfg(feature = "lfunctions")]
#[test]
fn quadratic_fields() {
    let exact = "quadratic_character_sum(-4,4*2**1000+1)\nquadratic_ideal_count(-4,10)\nquadratic_zeta(-4,0)\nquadratic_zeta(5,-1)\n";
    assert_eq!(run(&[], exact), "1\n9\n-1/4\n1/30\n");
    let input = ":approx 10\nquadratic_zeta(-4,2)\nquadratic_zeta_derivative(-4,2)\nquadratic_zeta_residue(-4)\nquadratic_zeta_finite_part(-4)\nquadratic_euler_kronecker(-4)\nquadratic_completed_zeta(-4,2)\nquadratic_xi(-4,1)\n";
    assert_eq!(
        run(&[], input),
        "1.5067030099\n-0.7245670118\n0.7853981634\n0.6462454399\n0.8228252497\n0.3053218647\n0.2500000000\n"
    );
    for bad in [
        "quadratic_character_sum(-4,-1)",
        "quadratic_ideal_count(-4,2**49)",
        "quadratic_zeta(-12,0)",
        "quadratic_zeta(1,0)",
        "quadratic_zeta(5,-1/2)",
        "quadratic_zeta(-4)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn large_arithmetic_sums_and_cusp_traces() {
    let expressions = "mertens(10**6)\neuler_phi_summatory(10**6)\ndivisor_count_summatory(10**12)\ndivisor_sigma_summatory(1,12)\ncusp_hecke_trace(12,2)\ncusp_hecke_trace(24,1)\n";
    assert_eq!(
        run(&[], expressions),
        "212\n303963552392\n27785452449086\n127\n-24\n2\n"
    );
    for bad in [
        "mertens(-1)",
        "divisor_count_summatory(1/2)",
        "divisor_sigma_summatory(513,10)",
        "euler_phi_summatory(2**40+1)",
        "cusp_hecke_trace(12,0)",
        "cusp_hecke_trace(514,2)",
    ] {
        assert!(
            run(&[], &format!("{bad}\n")).starts_with("error: "),
            "{bad}"
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn signed_and_rational_expression_powers() {
    assert_eq!(
        run(&["--approx", "4"], "powi(-2,-3)\npow_ratio(-8,4,6)\n"),
        "-0.1250\n4.0000\n"
    );
    #[cfg(feature = "complex")]
    assert_eq!(
        run(&["--approx", "10", "-e", "gram_point(-1)"], ""),
        "9.6669080561\n"
    );
}

#[cfg(feature = "lfunctions")]
#[test]
fn completed_functions_and_slopes() {
    let input = ":approx 10\nriemann_xi_derivative(1/2)\ngamma_r(1)\ngamma_c(1)\ncompleted_zeta(2)\nquadratic_completed_l(-4,1)\nquadratic_completed_l_derivative(-4,1/2)\n";
    assert_eq!(
        run(&[], input),
        "0.0000000000\n1.0000000000\n0.3183098862\n0.5235987756\n1.0000000000\n0.0000000000\n"
    );
    for bad in [
        "gamma_c_derivative(-1)",
        "gamma_r(0)",
        "completed_zeta_derivative(1)",
    ] {
        assert!(run(&["--approx", "10"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "poly")]
#[test]
fn exact_root_queries() {
    let input = "real_root_count(1,-7/2,2,2)\ncount_real_roots_in(-2,1/2,1,-7/2,2,2)\nhas_all_roots_in(-2,1/2,1,-7/2,2,2)\nhas_all_roots_in(-2,2,1,0,1)\nreal_root_count(0)\n";
    assert_eq!(run(&[], input), "2\n1\n1\n0\n0\n");
    for bad in [
        "real_root_count()",
        "count_real_roots_in(0,1)",
        "real_root_count(2**16384)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(all(feature = "poly", feature = "float"))]
#[test]
fn indexed_real_roots() {
    let input = ":approx 12\nreal_root(0,-2,0,1)\nreal_root(1,-2,0,1)\nreal_root(1,1,-7/2,2,2)\n";
    assert_eq!(
        run(&[], input),
        "-1.414213562373\n1.414213562373\n0.500000000000\n"
    );
    for bad in [
        "real_root(0,1,0,1)",
        "real_root(-1,-1,1)",
        "real_root(0,0)",
        "real_root(1/2,-1,1)",
    ] {
        assert!(run(&["--approx", "10"], &format!("{bad}\n")).starts_with("error: "));
    }
    assert!(run(&[], "real_root(0,-2,0,1)\n").contains("approximate mode"));
}

#[cfg(feature = "lfunctions")]
#[test]
fn characters_local_factors_and_traces() {
    let input = "squarefree_count(100)\npower_free_count(3,100)\ncharacter_count(15)\ncharacter_count(15,5)\nprimitive_character_count(15)\ncharacter_orthogonality(5,1,2)\nprimitive_character_orthogonality(5,1,2)\ncharacter_orthogonality(15,1,2,5)\n";
    assert_eq!(run(&[], input), "61\n85\n8\n3\n3\n0\n-1\n-1\n");
    let input = "euler_coefficient(3,1,-5,6)\neuler_power_sum(3,1,-5,6)\neuler_is_pure(6,1,-5,6)\neuler_is_pure(6,1,-4,6)\ncusp_hecke_product_trace(12,2,3)\ncusp_hecke_power_trace(12,2,3)\n";
    assert_eq!(run(&[], input), "65\n35\n0\n1\n-6048\n-13824\n");
    for bad in [
        "squarefree_count(2**64)",
        "power_free_count(1,100)",
        "character_count(0)",
        "primitive_character_count(10,1)",
        "character_orthogonality(4,2)",
        "character_count(3,2)",
        "euler_is_pure(0,1)",
        "euler_coefficient(1,2,-2)",
        "euler_power_sum(-1,1,2)",
        "euler_power_sum(0)",
        "cusp_hecke_product_trace(12,1,0)",
        "cusp_hecke_power_trace(24,2,65537)",
    ] {
        assert!(
            run(&[], &format!("{bad}\n")).starts_with("error: "),
            "{bad}"
        );
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn periodic_series() {
    let input = "periodic_l(-1,1)\nperiodic_l(0,1,-1)\nperiodic_l_residue(1/3,2,0)\n:approx 10\nperiodic_l(1,1,-1)\nperiodic_l_derivative(0,1)\nperiodic_l_regularized(1,1)\nperiodic_l_regularized_derivative(1,1)\nquadratic_completed_zeta_derivative(-4,1/2)\nquadratic_xi_derivative(5,1/2)\n";
    assert_eq!(
        run(&[], input),
        "-1/12\n1/2\n7/9\n0.6931471806\n-0.9189385332\n0.5772156649\n0.0728158455\n0.0000000000\n0.0000000000\n"
    );
    for bad in [
        "periodic_l()",
        "periodic_l(-2)",
        "periodic_l_residue()",
        "periodic_l(3,1)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
    assert!(run(&["--approx", "10"], "periodic_l(1,1)\n").starts_with("error: "));
}

#[cfg(feature = "lfunctions")]
#[test]
fn character_weighted_sums() {
    let input = "quadratic_power_sum(-4,10,2)\nquadratic_power_sum(5,10,0)\nquadratic_power_sum(-4,4*10**100,1)+2*10**100\n";
    assert_eq!(run(&[], input), "49\n0\n0\n");
    for bad in [
        "quadratic_power_sum(-4,10,513)",
        "quadratic_power_sum(5,-1,1)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn character_eisenstein_coefficients_and_alternating_slopes() {
    let input = "character_eisenstein_coefficient(1,1,-4,0)\n4*character_eisenstein_coefficient(1,-4,1,65)\ncharacter_eisenstein_coefficient(4,1,1,2)\n:approx 10\ndirichlet_eta_derivative(0)\ndirichlet_beta_derivative(1)-periodic_l_derivative(1,1,0,-1,0)\n";
    assert_eq!(run(&[], input), "1/4\n16\n9\n0.2257913526\n0.0000000000\n");
    for bad in [
        "character_eisenstein_coefficient(2,1,-4,1)",
        "character_eisenstein_coefficient(1,1,-16,1)",
        "character_eisenstein_coefficient(1,1,-4,-1)",
        "character_eisenstein_coefficient(1,1,1)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "poly")]
#[test]
fn half_lines_and_polynomial_signs() {
    let input = "count_real_roots_at_most(1,0,-1,1)\ncount_real_roots_greater_than(1,0,-1,1)\nreal_root_sign(1,3,-2,0,1,-7/5,1)\nreal_root_sign(0,3,-2,0,1,-7/5,1)\ntarski_query(-2,2,3,-2,0,1,-7/5,1)\nreal_root_sign(1,3,-2,0,1,-2,0,1)\n";
    assert_eq!(run(&[], input), "2\n0\n1\n-1\n0\n0\n");
    for bad in [
        "real_root_sign(2,3,-2,0,1,0)",
        "real_root_sign(0,0,1,1)",
        "tarski_query(0,2,3,-2,0,1)",
        "tarski_query(0,2,1)",
        "count_real_roots_at_most(5)",
    ] {
        assert!(run(&[], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(all(feature = "poly", feature = "float"))]
#[test]
fn root_with_large_integer_part() {
    assert_eq!(
        run(&["--approx", "3"], "real_root(0,-(2**120+1/8),1)\n"),
        "1329227995784915872903807060280344576.125\n"
    );
}

#[cfg(feature = "lfunctions")]
#[test]
fn hecke_embeddings_and_logarithmic_derivatives() {
    let input = ":approx 10\ncusp_eigenvalue(24,0)\ncusp_eigenform_coefficient(24,1,2)\ncusp_eigenform_coefficient(24,0,3)\ncusp_eigenform_coefficient(24,1,3)\nzeta_log_derivative(2)\nquadratic_l_log_derivative(-4,2)\n";
    assert_eq!(
        run(&[], input),
        "-4016.3511717162\n5096.3511717162\n388444.8562423798\n-48964.8562423798\n-0.5699609931\n0.0890652844\n"
    );
    for bad in [
        "cusp_eigenvalue(24,2)",
        "cusp_eigenvalue(10,0)",
        "cusp_eigenform_coefficient(12,0,-1)",
        "zeta_log_derivative(1)",
        "quadratic_l_log_derivative(-4,-1)",
    ] {
        assert!(run(&["--approx", "10"], &format!("{bad}\n")).starts_with("error: "));
    }
}

#[cfg(feature = "float")]
#[test]
fn smooth_activations() {
    assert_eq!(
        run(
            &["--approx", "6"],
            "silu(-1)\ngelu(1)\nsilu_derivative(0)\ngelu_derivative(1)\n"
        ),
        "-0.268941\n0.841345\n0.500000\n1.083315\n"
    );
}
