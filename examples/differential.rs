//! Batch adapter for `tools/differential.py`. Accepts only the generated test
//! protocol. A parse failure or unexpected non-finite result fails the run.

use std::cmp::Ordering;
use std::io::{self, BufRead};

use puremp::{Decimal, DecimalContext, Float, Int, Rational, Rounding, RoundingMode};

fn binary_mode(name: &str) -> RoundingMode {
    match name {
        "nearest" => RoundingMode::Nearest,
        "zero" => RoundingMode::TowardZero,
        "positive" => RoundingMode::TowardPositive,
        "negative" => RoundingMode::TowardNegative,
        "away" => RoundingMode::AwayFromZero,
        _ => panic!("unexpected binary rounding mode {name}"),
    }
}

fn decimal_mode(name: &str) -> Rounding {
    match name {
        "ROUND_DOWN" => Rounding::Down,
        "ROUND_UP" => Rounding::Up,
        "ROUND_FLOOR" => Rounding::Floor,
        "ROUND_CEILING" => Rounding::Ceiling,
        "ROUND_HALF_UP" => Rounding::HalfUp,
        "ROUND_HALF_DOWN" => Rounding::HalfDown,
        "ROUND_HALF_EVEN" => Rounding::HalfEven,
        _ => panic!("unexpected decimal rounding mode {name}"),
    }
}

// All source bits are significant. Only the operation under test rounds.
fn dyadic(mantissa: &str, exponent: &str) -> Float {
    let n: Int = mantissa.parse().unwrap();
    Float::from_int_exp(
        &n,
        exponent.parse().unwrap(),
        u64::from(n.bit_len().max(1)),
        RoundingMode::Nearest,
    )
}

fn ternary((x, ordering): (Float, Ordering)) -> String {
    format!("{} {}", x.to_rational().unwrap(), ordering as i8)
}

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        match fields.as_slice() {
            ["int", a, b] => {
                let a: Int = a.parse().unwrap();
                let b: Int = b.parse().unwrap();
                let (q, r) = a.div_rem_trunc(&b);
                assert_eq!(a.div_trunc(&b), q, "quotient-only division disagreed");
                println!(
                    "{} {} {} {q} {r} {}",
                    a.add(&b),
                    a.sub(&b),
                    a.mul(&b),
                    a.gcd(&b)
                );
            }
            ["rational", a, b, p, mode] => {
                let a: Rational = a.parse().unwrap();
                let b: Rational = b.parse().unwrap();
                let rounded = Float::from_rational(&a, p.parse().unwrap(), binary_mode(mode));
                println!(
                    "{} {} {} {} {} {} {}",
                    a.add(&b),
                    a.sub(&b),
                    a.mul(&b),
                    a.div(&b),
                    a.to_f64().to_bits(),
                    a.to_f32().to_bits(),
                    rounded.to_rational().unwrap()
                );
            }
            ["native", bits] => {
                let x = f64::from_bits(bits.parse().unwrap());
                let f = Float::from_f64(x, 53, RoundingMode::Nearest);
                println!(
                    "{} {} {} {}",
                    Int::from_f64(x).unwrap(),
                    Rational::from_f64(x).unwrap(),
                    Decimal::from_f64(x).unwrap().to_exact_string(),
                    f.to_f64().to_bits()
                );
            }
            ["binary", a, e, b, f, p, mode] => {
                let a = dyadic(a, e);
                let b = dyadic(b, f);
                let p = p.parse().unwrap();
                let m = binary_mode(mode);
                let root = a.abs().checked_sqrt_ratio(&b.abs(), p, m).unwrap();
                let ratio = a.abs().to_rational().unwrap() / b.abs().to_rational().unwrap();
                assert_eq!(root, Float::checked_sqrt_rational(&ratio, p, m).unwrap());
                println!(
                    "{} {} {} {} {} {} {} {}",
                    ternary(a.add_ternary(&b, p, m)),
                    ternary(a.sub_ternary(&b, p, m)),
                    ternary(a.mul_ternary(&b, p, m)),
                    ternary(a.div_ternary(&b, p, m)),
                    ternary(a.abs().sqrt_ternary(p, m)),
                    root.to_rational().unwrap(),
                    a.to_f64_round(m).to_bits(),
                    a.to_f32_round(m).to_bits()
                );
            }
            ["decimal", a, b, p, mode, target] => {
                let a: Decimal = a.parse().unwrap();
                let b: Decimal = b.parse().unwrap();
                let mut ctx = DecimalContext::new(p.parse().unwrap(), decimal_mode(mode));
                let target = target.parse().unwrap();
                let sum = ctx.add(&a, &b).unwrap();
                let product = ctx.mul(&a, &b).unwrap();
                ctx.clear_status();
                let quotient = ctx.div(&a, &b).unwrap();
                let inexact = ctx.status().inexact;
                let fixed = ctx.div_quantized(&a, &b, target).unwrap();
                let root = ctx.sqrt(&a.abs()).unwrap();
                println!(
                    "{} {} {} {} {} {} {} {}",
                    sum.to_exact_string(),
                    product.to_exact_string(),
                    quotient.to_exact_string(),
                    u8::from(inexact),
                    fixed.to_exact_string(),
                    fixed.exponent(),
                    root.to_exact_string(),
                    a.to_f64().to_bits()
                );
            }
            ["trans", a, e, p, mode] => {
                let a = dyadic(a, e);
                let p = p.parse().unwrap();
                let m = binary_mode(mode);
                println!(
                    "{} {}",
                    a.exp(p, m).to_rational().unwrap(),
                    a.abs().ln(p, m).to_rational().unwrap()
                );
            }
            _ => panic!("unexpected test row {line:?}"),
        }
    }
}
