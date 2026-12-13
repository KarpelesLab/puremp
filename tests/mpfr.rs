//! Optional test with independent GMP/MPFR reference values. See docs/differential.md.
#![cfg(feature = "float")]

use puremp::{Float, RoundingMode::*};
use std::process::Command;

#[test]
#[ignore = "requires the MPFR reference program, see docs/differential.md"]
fn correctly_rounded_elementary_functions() {
    let exe = std::env::var_os("PUREMP_MPFR_REFERENCE").expect("set PUREMP_MPFR_REFERENCE");
    let seed = std::env::var("MPFR_SEED").unwrap_or_else(|_| "1729".into());
    let count = std::env::var("MPFR_CASES").unwrap_or_else(|_| "64".into());
    let data = Command::new(exe).args([&seed, &count]).output().unwrap();
    assert!(data.status.success());
    let data = String::from_utf8(data.stdout).unwrap();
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
        let mut fields = line.split_whitespace();
        let op = fields.next().unwrap();
        let mode = modes[fields.next().unwrap().parse::<usize>().unwrap()];
        let x = Float::from_exact_string(fields.next().unwrap()).unwrap();
        let expected = fields.next().unwrap();
        let (_, precision) = expected.rsplit_once('@').unwrap();
        let p: u64 = precision.parse().unwrap();
        let result = match op {
            "exp" => x.checked_exp(p, mode),
            "ln" => x.checked_ln(p, mode),
            "sqrt" => x.checked_sqrt(p, mode),
            "sin" => x.checked_sin(p, mode),
            "cos" => x.checked_cos(p, mode),
            "tan" => x.checked_tan(p, mode),
            _ => panic!("unexpected operation {op}"),
        };
        let got = result.map(|value| value.to_exact_string());
        if got.as_deref() != Ok(expected) {
            if failures < 10 {
                eprintln!("MPFR {line}, puremp {got:?}");
            }
            failures += 1;
        }
        let ordinary = match op {
            "exp" => x.exp(p, mode),
            "ln" => x.ln(p, mode),
            "sqrt" => x.sqrt(p, mode),
            "sin" => x.sin(p, mode),
            "cos" => x.cos(p, mode),
            "tan" => x.tan(p, mode),
            _ => unreachable!(),
        };
        assert_eq!(ordinary.to_exact_string(), expected, "MPFR {line}");
        checks += 1;
    }
    eprintln!("{checks} MPFR comparisons, seed {seed}");
    assert!(checks >= 250);
    assert_eq!(failures, 0);
}
