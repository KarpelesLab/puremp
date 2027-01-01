//! Optional test with independent GMP/MPFR reference values. See docs/differential.md.
#![cfg(feature = "float")]

use puremp::{Float, RoundingMode::*};
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires the MPFR reference program, see docs/differential.md"]
fn compare_with_mpfr() {
    let exe = std::env::var_os("PUREMP_MPFR_REFERENCE").expect("set PUREMP_MPFR_REFERENCE");
    let seed = std::env::var("MPFR_SEED").unwrap_or_else(|_| "1729".into());
    let count = std::env::var("MPFR_CASES").unwrap_or_else(|_| "64".into());
    let mut reference = Command::new(exe)
        .args([&seed, &count])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // Read one exact record at a time. The seeded corpus can be hundreds
    // of megabytes, and the two programs can make progress concurrently.
    let data = BufReader::new(reference.stdout.take().unwrap());
    let modes = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ];
    let mut failures = 0;
    let mut checks = 0;
    for line in data.lines() {
        let line = line.expect("reading an MPFR record");
        let mut fields = line.split_whitespace();
        let op = fields.next().unwrap();
        let mode = modes[fields.next().unwrap().parse::<usize>().unwrap()];
        let x = Float::from_exact_string(fields.next().unwrap()).unwrap();
        let mut operand = || Float::from_exact_string(fields.next().unwrap()).unwrap();
        let second = matches!(
            op,
            "add"
                | "sub"
                | "mul"
                | "div"
                | "fma"
                | "midpoint"
                | "lerp"
                | "sum"
                | "dot"
                | "agm"
                | "hypot"
                | "atan2"
                | "pow"
                | "fmod"
                | "remainder"
                | "atan2pi"
        )
        .then(&mut operand);
        let third = matches!(op, "lerp" | "fma" | "sum" | "dot").then(operand);
        let expected = fields.next().unwrap();
        assert!(fields.next().is_none());
        let (_, precision) = expected.rsplit_once('@').unwrap();
        let p: u64 = precision.parse().unwrap();
        let (got, checked) = match op {
            "pi" => (Float::pi(p, mode), Some(Float::checked_pi(p, mode))),
            "ln2" => (Float::ln2(p, mode), Some(Float::checked_ln2(p, mode))),
            "e" => (Float::e(p, mode), Some(Float::checked_e(p, mode))),
            "euler_gamma" => (
                Float::euler_gamma(p, mode),
                Some(Float::checked_euler_gamma(p, mode)),
            ),
            "catalan" => (
                Float::catalan(p, mode),
                Some(Float::checked_catalan(p, mode)),
            ),
            "agm" => {
                let y = second.unwrap();
                (x.agm(&y, p, mode), Some(x.checked_agm(&y, p, mode)))
            }
            "sum" | "dot" => {
                let a = [x.clone(), second.unwrap(), third.unwrap()];
                if op == "sum" {
                    (
                        Float::sum(&a, p, mode),
                        Some(Float::checked_sum(&a, p, mode)),
                    )
                } else {
                    let mut b = a.clone();
                    b.rotate_left(1);
                    (
                        Float::dot(&a, &b, p, mode),
                        Some(Float::checked_dot(&a, &b, p, mode)),
                    )
                }
            }
            "midpoint" => (x.checked_midpoint(&second.unwrap(), p, mode).unwrap(), None),
            "lerp" => (
                x.checked_lerp(&second.unwrap(), &third.unwrap(), p, mode)
                    .unwrap(),
                None,
            ),
            "fma" => {
                let y = second.unwrap();
                let z = third.unwrap();
                (x.fma(&y, &z, p, mode), Some(x.checked_fma(&y, &z, p, mode)))
            }
            "atan2" => {
                let y = second.unwrap();
                (x.atan2(&y, p, mode), Some(x.checked_atan2(&y, p, mode)))
            }
            "atan2pi" => {
                let y = second.unwrap();
                (x.atan2pi(&y, p, mode), Some(x.checked_atan2pi(&y, p, mode)))
            }
            "fmod" => {
                let y = second.unwrap();
                (x.fmod(&y, p, mode), Some(x.checked_fmod(&y, p, mode)))
            }
            "remainder" => {
                let y = second.unwrap();
                (
                    x.remainder(&y, p, mode),
                    Some(x.checked_remainder(&y, p, mode)),
                )
            }
            "add" | "sub" => {
                let y = second.unwrap();
                let (sum, diff) = x.checked_add_sub(&y, p, mode).unwrap();
                let component = if op == "add" { sum } else { diff };
                assert_eq!(component.to_exact_string(), expected, "paired {line}");
                if op == "add" {
                    (x.add(&y, p, mode), Some(x.checked_add(&y, p, mode)))
                } else {
                    (x.sub(&y, p, mode), Some(x.checked_sub(&y, p, mode)))
                }
            }
            "mul" => {
                let y = second.unwrap();
                (x.mul(&y, p, mode), Some(x.checked_mul(&y, p, mode)))
            }
            "div" => {
                let y = second.unwrap();
                (x.div(&y, p, mode), Some(x.checked_div(&y, p, mode)))
            }
            "pow" => {
                let y = second.unwrap();
                (x.pow(&y, p, mode), Some(x.checked_pow(&y, p, mode)))
            }
            "hypot" => {
                let y = second.unwrap();
                (x.hypot(&y, p, mode), Some(x.checked_hypot(&y, p, mode)))
            }
            "next_up" => (x.next_up(), None),
            "next_down" => (x.next_down(), None),
            "ulp" => (x.ulp(), None),
            _ => {
                type Unary = fn(&Float, u64, puremp::RoundingMode) -> Float;
                type Checked = fn(&Float, u64, puremp::RoundingMode) -> puremp::Result<Float>;
                let (ordinary, checked): (Unary, Option<Checked>) = match op {
                    "exp" => (Float::exp, Some(Float::checked_exp)),
                    "exp2" => (Float::exp2, Some(Float::checked_exp2)),
                    "sigmoid" => (Float::sigmoid, Some(Float::checked_sigmoid)),
                    "softplus" => (Float::softplus, Some(Float::checked_softplus)),
                    "log_sigmoid" => (Float::log_sigmoid, Some(Float::checked_log_sigmoid)),
                    "logit" => (Float::logit, Some(Float::checked_logit)),
                    "expm1mx" => (Float::expm1mx, Some(Float::checked_expm1mx)),
                    "exprel" => (Float::exprel, Some(Float::checked_exprel)),
                    "log1pmx" => (Float::log1pmx, Some(Float::checked_log1pmx)),
                    "expm1" => (Float::expm1, Some(Float::checked_expm1)),
                    "exp2m1" => (Float::exp2m1, Some(Float::checked_exp2m1)),
                    "exp10m1" => (Float::exp10m1, Some(Float::checked_exp10m1)),
                    "log1p" => (Float::log1p, Some(Float::checked_log1p)),
                    "log2p1" => (Float::log2p1, Some(Float::checked_log2p1)),
                    "log10p1" => (Float::log10p1, Some(Float::checked_log10p1)),
                    "log2" => (Float::log2, Some(Float::checked_log2)),
                    "ln" => (Float::ln, Some(Float::checked_ln)),
                    "log10" => (Float::log10, Some(Float::checked_log10)),
                    "exp10" => (Float::exp10, Some(Float::checked_exp10)),
                    "cbrt" => (Float::cbrt, Some(Float::checked_cbrt)),
                    "recip_sqrt" => (Float::recip_sqrt, Some(Float::checked_recip_sqrt)),
                    "sqrt" => (Float::sqrt, Some(Float::checked_sqrt)),
                    "sin" => (Float::sin, Some(Float::checked_sin)),
                    "sinpi" => (Float::sinpi, Some(Float::checked_sinpi)),
                    "sinc" => (Float::sinc, Some(Float::checked_sinc)),
                    "sincpi" => (Float::sincpi, Some(Float::checked_sincpi)),
                    "cosm1" => (Float::cosm1, Some(Float::checked_cosm1)),
                    "cospi_m1" => (Float::cospi_m1, Some(Float::checked_cospi_m1)),
                    "cospi" => (Float::cospi, Some(Float::checked_cospi)),
                    "asinpi" => (Float::asinpi, Some(Float::checked_asinpi)),
                    "acospi" => (Float::acospi, Some(Float::checked_acospi)),
                    "atanpi" => (Float::atanpi, Some(Float::checked_atanpi)),
                    "tanpi" => (Float::tanpi, Some(Float::checked_tanpi)),
                    "cos" => (Float::cos, Some(Float::checked_cos)),
                    "tan" => (Float::tan, Some(Float::checked_tan)),
                    "atan" => (Float::atan, Some(Float::checked_atan)),
                    "asin" => (Float::asin, Some(Float::checked_asin)),
                    "acos" => (Float::acos, Some(Float::checked_acos)),
                    "coshm1" => (Float::coshm1, Some(Float::checked_coshm1)),
                    "sinhc" => (Float::sinhc, Some(Float::checked_sinhc)),
                    "tanhc" => (Float::tanhc, Some(Float::checked_tanhc)),
                    "asinhc" => (Float::asinhc, Some(Float::checked_asinhc)),
                    "sinh" => (Float::sinh, Some(Float::checked_sinh)),
                    "cosh" => (Float::cosh, Some(Float::checked_cosh)),
                    "tanh" => (Float::tanh, Some(Float::checked_tanh)),
                    "asinh" => (Float::asinh, Some(Float::checked_asinh)),
                    "acosh" => (Float::acosh, Some(Float::checked_acosh)),
                    "atanh" => (Float::atanh, Some(Float::checked_atanh)),
                    "erf" => (Float::erf, Some(Float::checked_erf)),
                    "erfc" => (Float::erfc, Some(Float::checked_erfc)),
                    "gamma" => (Float::gamma, Some(Float::checked_gamma)),
                    "ln_gamma" => (Float::ln_gamma, Some(Float::checked_ln_gamma)),
                    "digamma" => (Float::digamma, None),
                    "zeta" => (Float::zeta, Some(Float::checked_zeta)),
                    _ => panic!("unexpected operation {op}"),
                };
                (ordinary(&x, p, mode), checked.map(|f| f(&x, p, mode)))
            }
        };
        let got = got.to_exact_string();
        let matches_checked =
            checked.is_none_or(|r| r.map(|v| v.to_exact_string()).as_deref() == Ok(expected));
        let matches_pair = if op == "sinpi" || op == "cospi" {
            let (s, c) = x.sin_cospi(p, mode);
            (if op == "sinpi" { s } else { c }).to_exact_string() == expected
        } else if op == "sinh" || op == "cosh" {
            let component = |(s, c): (Float, Float)| if op == "sinh" { s } else { c };
            component(x.sinh_cosh(p, mode)).to_exact_string() == expected
                && x.checked_sinh_cosh(p, mode)
                    .map(component)
                    .map(|v| v.to_exact_string())
                    .as_deref()
                    == Ok(expected)
        } else if op == "sin" || op == "cos" {
            let component = |(s, c): (Float, Float)| if op == "sin" { s } else { c };
            component(x.sin_cos(p, mode)).to_exact_string() == expected
                && x.checked_sin_cos(p, mode)
                    .map(component)
                    .map(|v| v.to_exact_string())
                    .as_deref()
                    == Ok(expected)
        } else {
            true
        };
        if got != expected || !matches_checked || !matches_pair {
            if failures < 10 {
                eprintln!(
                    "MPFR {line}, puremp {got}, checked match {matches_checked}, pair match {matches_pair}"
                );
            }
            failures += 1;
        }
        checks += 1;
    }
    assert!(reference.wait().unwrap().success());
    eprintln!("{checks} MPFR comparisons, seed {seed}");
    assert!(checks >= 250);
    assert_eq!(failures, 0);
}
