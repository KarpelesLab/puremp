//! Shared by both revisions in tools/benchmarks.py.

use puremp::{
    Ball, Decimal, Float, Int, Interval, Matrix, Nat, Poly, Rational, Rounding, RoundingMode,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn operand(n: usize, mut s: u64) -> Nat {
    let mut words = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        words.push(s);
    }
    words[n - 1] |= 1 << 63;
    Nat::from_limb_vec(words)
}

fn measure<T>(name: &str, f: impl Fn() -> T) {
    black_box(f());
    let mut runs = 1u64;
    loop {
        let start = Instant::now();
        for _ in 0..runs {
            black_box(f());
        }
        let elapsed = start.elapsed();
        if elapsed >= Duration::from_millis(10) {
            let ns = elapsed.as_secs_f64() * 1e9 / runs as f64;
            println!("{name}\t{ns:.4}");
            return;
        }
        runs *= 2;
    }
}

fn main() {
    for (label, limbs) in [("mul 32 limbs", 32), ("mul 4096 limbs", 4096)] {
        let (a, b) = (operand(limbs, 23), operand(limbs, 47));
        measure(label, || black_box(&a).mul(black_box(&b)));
    }
    let a = operand(320, 71);
    let b = operand(160, 11);
    measure("div 320 by 160 limbs", || black_box(&a).div_rem(&b));
    measure("format 320 limbs", || black_box(&a).to_string());
    let a = operand(1536, 7);
    let b = operand(1536, 19);
    measure("gcd 1536 limbs", || black_box(&a).gcd(&b));
    let m = operand(16, 3).shl(1).add(&Nat::one());
    let x = operand(16, 51);
    let e = Nat::from_u64(65537);
    measure("modpow exponent 65537", || black_box(&x).modpow(&e, &m));
    let n = Nat::from_u64(1_000_003 * 1_000_033);
    measure("factor 40-bit semiprime", || black_box(&n).factorize());

    let r = Rational::new(Int::from(355), Int::from(113));
    measure("rational add and multiply", || {
        black_box(&r).add(&r).mul(&r)
    });
    measure("rational format 1000 digits", || {
        let mut out = String::new();
        black_box(&r).write_decimal(&mut out, 1000, false).unwrap();
        out
    });
    let d = Decimal::new(Int::from(31415926535i64), -10);
    let other = Decimal::new(Int::from(27182818284i64), -10);
    measure("decimal comparison", || {
        black_box(&d).cmp(black_box(&other))
    });
    measure("decimal division 50 digits", || {
        black_box(&d).div(&other, 50, Rounding::HalfEven)
    });

    let nearest = RoundingMode::Nearest;
    let root = Float::from_int(&Int::from(2), 1024, nearest).sqrt(1024, nearest);
    let tiny = Float::from_rational(&Rational::power_of_two(-100_000), 53, nearest);
    measure("float to f64", || black_box(&root).to_f64());
    measure("float to integer", || black_box(&root).round_to_int());
    measure("float square root", || black_box(&root).sqrt(53, nearest));
    measure("float add exponent gap", || {
        black_box(&root).add(&tiny, 53, nearest)
    });
    let x = Interval::from_rational(&r, 1024);
    let y = Interval::from_rational(&r.neg(), 1024);
    measure("interval multiplication", || black_box(&x).mul(&y));
    measure("rational to ball", || {
        Ball::from_rational(black_box(&r), 1024)
    });

    let p = Poly::new((1..=32).map(|i| Rational::from(i as i64)).collect());
    measure("rational polynomial product", || black_box(&p).mul(&p));
    let m = Matrix::new(
        8,
        8,
        (0..64)
            .map(|i| Rational::from(((i * 7 + 3) % 11) as i64 + 1))
            .collect(),
    );
    measure("rational determinant", || black_box(&m).determinant());
}
