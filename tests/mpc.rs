//! Optional complex differential test against MPC. See docs/differential.md.
#![cfg(all(feature = "float", feature = "complex"))]

use puremp::{Complex, Float, RoundingMode::*};
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires a compiled MPC reference executable, see docs/differential.md"]
fn compare_with_mpc() {
    let exe = std::env::var_os("PUREMP_MPC_REFERENCE").expect("set PUREMP_MPC_REFERENCE");
    let seed = std::env::var("MPC_SEED").unwrap_or_else(|_| "3187".into());
    let count = std::env::var("MPC_CASES").unwrap_or_else(|_| "128".into());
    let mut child = Command::new(exe)
        .args([&seed, &count])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let modes = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ];
    let mut checks = 0;
    let mut failures = 0;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let op = fields.next().unwrap();
        let mode = modes[fields.next().unwrap().parse::<usize>().unwrap()];
        let mut value = || Float::from_exact_string(fields.next().unwrap()).unwrap();
        let z = Complex::new(value(), value());
        let exponent = (op == "pow").then(|| Complex::new(value(), value()));
        let re = fields.next().unwrap();
        let im = fields.next().unwrap();
        assert!(fields.next().is_none());
        let p = re.rsplit_once('@').unwrap().1.parse().unwrap();
        let got = match op {
            "exp" => z.checked_exp(p, mode),
            "ln" => z.checked_ln(p, mode),
            "sqrt" => z.checked_sqrt(p, mode),
            "sin" => z.checked_sin(p, mode),
            "cos" => z.checked_cos(p, mode),
            "tan" => z.checked_tan(p, mode),
            "sinh" => z.checked_sinh(p, mode),
            "cosh" => z.checked_cosh(p, mode),
            "tanh" => z.checked_tanh(p, mode),
            "asin" => z.checked_asin(p, mode),
            "acos" => z.checked_acos(p, mode),
            "atan" => z.checked_atan(p, mode),
            "asinh" => z.checked_asinh(p, mode),
            "acosh" => z.checked_acosh(p, mode),
            "atanh" => z.checked_atanh(p, mode),
            "pow" => z.checked_pow(&exponent.unwrap(), p, mode),
            _ => panic!("unknown operation {op}"),
        }
        .map(|z| (z.re.to_exact_string(), z.im.to_exact_string()));
        checks += 1;
        if !matches!(&got, Ok((x,y)) if x == re && y == im) {
            failures += 1;
            if failures <= 10 {
                eprintln!("{line} got {got:?}");
            }
        }
    }
    assert!(child.wait().unwrap().success());
    assert!(checks > 0);
    println!("{checks} MPC comparisons, seed {seed}");
    assert_eq!(failures, 0);
}
