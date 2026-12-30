//! Mixed-width arithmetic on the nonconstant terms of two Eisenstein series.
#![cfg(feature = "rational")]

use puremp::{Int, Rational};

type Pair = (Rational, Rational);

// Pair positive exponents n and 257 − n, as in a coefficient of E₁₂ · E₁₆.
// The denominators are small, but some numerators span three limbs.
fn coefficients() -> Vec<Pair> {
    let term = |n: u32, power, scale, denominator: u32| {
        let sigma = Int::from(n).divisor_sigma(power);
        Rational::new(sigma.mul_u64(scale), Int::from(denominator))
    };
    (1..=256)
        .map(|n| (term(n, 11, 65520, 691), term(257 - n, 15, 16320, 3617)))
        .collect()
}

fn direct_mul(x: &Rational, y: &Rational) -> Rational {
    Rational::new(
        x.numerator().mul(y.numerator()),
        x.denominator().mul(y.denominator()),
    )
}

fn direct_div(x: &Rational, y: &Rational) -> Rational {
    Rational::new(
        x.numerator().mul(y.denominator()),
        x.denominator().mul(y.numerator()),
    )
}

#[test]
fn mixed_coefficients_and_accumulation() {
    let mut sum = Rational::ZERO;
    let mut numerator = Int::ZERO;
    let denominator = Int::from(691 * 3617);
    for (x, y) in coefficients() {
        let product = direct_mul(&x, &y);
        assert_eq!(product.denominator(), &denominator);
        assert_eq!(x.mul(&y), product);
        assert_eq!(x.div(&y), direct_div(&x, &y));
        assert_eq!(y.div(&x), direct_div(&y, &x));
        numerator += product.numerator();
        sum.addmul(&x, &y);
        assert_eq!(sum, Rational::new(numerator.clone(), denominator.clone()));
    }
}

// Run with cargo test --release --test rational_coefficients -- --ignored --nocapture.
// Compare each operation with forming the unreduced result and calling Rational::new.
// Alternate the order within each pair of samples to limit drift. No timing threshold.
#[test]
#[ignore = "manual paired release timings for E12 and E16 coefficients"]
fn mixed_coefficient_timings() {
    use std::{hint::black_box, time::Instant};

    type Op = fn(&Rational, &Rational) -> Rational;
    fn measure(label: &str, pairs: &[Pair], ops: [Op; 2]) {
        for (x, y) in pairs {
            assert_eq!(ops[0](x, y), ops[1](x, y));
        }
        let mut samples = [Vec::new(), Vec::new()];
        for i in 0..15 {
            for j in [i % 2, 1 - i % 2] {
                let op = ops[j];
                let start = Instant::now();
                for _ in 0..64 {
                    for (x, y) in pairs {
                        black_box(op(black_box(x), black_box(y)));
                    }
                }
                samples[j].push(start.elapsed().as_nanos() as f64 / (64 * pairs.len()) as f64);
            }
        }
        let [actual, direct] = samples.map(|mut times| {
            times.sort_unstable_by(f64::total_cmp);
            times[times.len() / 2]
        });
        println!("{label} median ns/op   Rational {actual:.1}   direct {direct:.1}");
    }

    let pairs = coefficients();
    measure("E12 × E16", &pairs, [Rational::mul, direct_mul]);
    measure("E12 / E16", &pairs, [Rational::div, direct_div]);
    let products: Vec<_> = pairs.iter().map(|(x, y)| direct_mul(x, y)).collect();
    let sums: Vec<_> = products
        .iter()
        .cloned()
        .zip(products.iter().rev().cloned())
        .collect();
    measure(
        "product sums",
        &sums,
        [Rational::add, |x, y| {
            Rational::new(x.numerator().add(y.numerator()), x.denominator().clone())
        }],
    );
}
