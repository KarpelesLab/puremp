//! Shared by both revisions in tools/benchmarks.py.

use puremp::{
    Ball, Decimal, Float, Int, Interval, Matrix, Nat, Poly, Rational, Rounding, RoundingMode,
};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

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

fn aligned_arithmetic() {
    use RoundingMode::Nearest;
    for p in [53u64, 1024, 4096] {
        let n = p.div_ceil(64) as usize;
        let x = Float::from_int(&Int::from(operand(n, 23)), p, Nearest);
        let y = Float::from_int(&Int::from(operand(n, 47)), p, Nearest);
        let a = x.to_rational().unwrap();
        let b = y.to_rational().unwrap();
        if p == 1024 {
            assert_eq!(
                x.mul(&y, p, Nearest),
                Float::from_rational(&a.mul(&b), p, Nearest)
            );
            measure("1024-bit float product", || {
                black_box(&x).mul(black_box(&y), p, Nearest)
            });
        } else {
            assert_eq!(
                x.add(&y, p, Nearest),
                Float::from_rational(&a.add(&b), p, Nearest)
            );
            measure(&format!("{p}-bit aligned sum"), || {
                black_box(&x).add(black_box(&y), p, Nearest)
            });
        }
    }
    let x = Int::from(operand(16, 23));
    let y = Int::from(operand(16, 47));
    assert_eq!(x.mul(&y).div_rem_trunc(&x), (y.clone(), Int::ZERO));
    measure("1024-bit integer product", || {
        black_box(&x).mul(black_box(&y))
    });
    let x = Int::from(operand(8, 47));
    let y = Int::from(operand(4, 23));
    assert_eq!(x.div_trunc(&y), x.div_rem_trunc(&y).0);
    measure("quotient by 256-bit divisor", || {
        black_box(&x).div_trunc(black_box(&y))
    });
}

fn main() {
    aligned_arithmetic();
    rounding_boundaries();
    workloads();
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

    let n = 32;
    let dense = Matrix::from_fn(n, n, |i, j| Int::from(((i * 17 + j * 7) % 31) as i64 - 15));
    let fraction = Matrix::from_fn(n, n, |i, j| {
        Rational::new(dense.get(i, j).clone(), Int::from(1 + (i * 5 + j) % 29))
    });
    let check = fraction.mul(&fraction);
    for (i, j) in [(0, 0), (5, 20), (31, 31)] {
        let mut sum = Rational::ZERO;
        for k in 0..n {
            sum.addmul(fraction.get(i, k), fraction.get(k, j));
        }
        assert_eq!(&sum, check.get(i, j));
    }
    measure("integer matrix product 32x32", || {
        black_box(&dense).mul(&dense)
    });
    measure("rational matrix product 32x32", || {
        black_box(&fraction).mul(&fraction)
    });
}

// Keep setup and checks outside the timed region. Each case is also
// executable against the baseline via tools/benchmarks.py.
fn rounding_boundaries() {
    use RoundingMode::Nearest;
    let p = 4096;
    let unit = Int::ONE.mul_2k(p);
    let high = unit.sub(&Int::ONE);
    let low = Int::ONE.mul_2k(p - 1).add(&Int::ONE);
    let a = Float::from_int(&high, p, Nearest);
    let b = Float::from_int(&low, p, Nearest);
    // The exact low part is 2^(p-1) - 1, one unit below the midpoint.
    assert_eq!(
        a.mul(&b, p, Nearest),
        Float::from_int(&high.mul(&low), p, Nearest)
    );
    measure("4096-bit product just below halfway", || {
        black_box(&a).mul(&b, p, Nearest)
    });
    // The exact root is just over the midpoint 2^p + 1.
    let square = unit.add(&Int::ONE).square().add(&Int::ONE);
    let x = Float::from_int(&square, 2 * p + 1, Nearest);
    assert_eq!(
        x.sqrt(p, Nearest),
        Float::from_int(&unit.add(&Int::from(2)), p, Nearest)
    );
    measure("4096-bit root just above halfway", || {
        black_box(&x).sqrt(p, Nearest)
    });
    let d = Int::from(operand(256, 23));
    let q = Int::from(operand(256, 47));
    let multiple = d.mul(&q);
    let dividend = multiple.sub(&Int::ONE);
    assert_eq!(dividend.div_trunc(&d), q.sub(&Int::ONE));
    measure("quotient just below 16384-bit multiple", || {
        black_box(&dividend).div_trunc(&d)
    });
    let above = multiple.add(&Int::ONE);
    for (label, x) in [
        ("exact 16384-bit multiple", multiple),
        ("just above 16384-bit multiple", above),
    ] {
        assert_eq!(x.div_trunc(&d), q);
        measure(label, || black_box(&x).div_trunc(&d));
    }
}

fn workloads() {
    use RoundingMode::Nearest;
    let f = |i: i64| Float::from_int(&Int::from(i), 128, Nearest);
    let xs: Vec<_> = (0..64)
        .map(|i| Float::from_int_exp(&Int::ONE, i * 500, 128, Nearest))
        .collect();
    let mut v = xs.clone();
    v.push(f(1));
    v.extend(xs.iter().rev().map(Float::neg));
    let weights = vec![f(3); v.len()];
    assert_eq!(Float::dot(&v, &weights, 128, Nearest), f(3));
    measure("129-term dot with cancellation", || {
        Float::dot(black_box(&v), &weights, 128, Nearest)
    });

    // Dirichlet second differences on a uniform grid, with constant
    // solution one for a right-hand side supported at the endpoints.
    let n = 16;
    let a = Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|k| {
                f(match (k / n).abs_diff(k % n) {
                    0 => 2,
                    1 => -1,
                    _ => 0,
                })
            })
            .collect(),
    );
    let rhs: Vec<_> = (0..n).map(|i| f(i64::from(i == 0 || i == n - 1))).collect();
    let factor = puremp::lu(&a, 160).unwrap();
    let solution = factor.solve(&rhs, 128).unwrap();
    assert!(solution.iter().all(|x| x.round(80, Nearest) == f(1)));
    measure("16 by 16 solve with cached LU", || {
        factor.solve(black_box(&rhs), 128).unwrap()
    });

    let normal = puremp::Normal::standard(128).unwrap();
    let q = Float::from_int_exp(&Int::ONE, -200, 128, Nearest);
    let cutoff = normal.checked_isf(&q, 128, Nearest).unwrap();
    assert!(cutoff > f(16) && cutoff < f(17));
    measure("normal inverse survival at 2^-200", || {
        normal.checked_isf(black_box(&q), 128, Nearest).unwrap()
    });
}
