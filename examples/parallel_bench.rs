//! Verify identical results and measure the wall time of complete operations.
//! Run with `cargo run --release --example parallel_bench --features parallel`.
use puremp::{
    Complex, FftPlan, Float, Int, Matrix, Poly,
    RoundingMode::Nearest,
    SeedRng,
    parallel::{threads, with_threads},
    stats::{
        anderson_darling_test, anderson_darling_test_parallel, bootstrap_interval,
        bootstrap_interval_parallel, variance,
    },
};
use std::{hint::black_box, time::Instant};

fn compare<T: PartialEq>(label: &str, serial: impl Fn() -> T, parallel: impl Fn() -> T) {
    let expected = serial();
    let limits = [0, 1, 2, 4, 8];
    let mut runs = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for round in 0..7 {
        for j in 0..limits.len() {
            let i = (j + round) % limits.len();
            let n = limits[i];
            if n > threads() {
                continue;
            }
            let start = Instant::now();
            let result = black_box(if n == 0 {
                serial()
            } else {
                with_threads(n, &parallel)
            });
            runs[i].push(start.elapsed().as_secs_f64() * 1e3);
            assert!(result == expected, "{label} differs with {n} workers");
        }
    }
    print!("{label:28}");
    for sample in &mut runs {
        if sample.is_empty() {
            print!("{:>11}", "-");
            continue;
        }
        sample.sort_unstable_by(f64::total_cmp);
        print!("{:11.3}", sample[sample.len() / 2]);
    }
    println!();
}

fn main() {
    println!(
        "Median milliseconds over seven runs, {} available threads",
        threads()
    );
    println!(
        "{:28}{:>11}{:>11}{:>11}{:>11}{:>11}",
        "Operation", "Serial", "1", "2", "4", "8"
    );
    compare(
        "Factorial (131072)",
        || Int::factorial(131072),
        || Int::factorial_parallel(131072),
    );
    compare(
        "Binomial (131072, 65536)",
        || Int::binomial(131072, 65536),
        || Int::binomial_parallel(131072, 65536),
    );
    let f = |i: usize| Float::from_f64((i % 101) as f64 / 17. - 2., 128, Nearest);
    let x: Vec<_> = (0..65536).map(f).collect();
    let y: Vec<_> = (0..65536).map(|i| f(7 * i)).collect();
    compare(
        "Float sum (65536)",
        || Float::sum(&x, 128, Nearest),
        || Float::sum_parallel(&x, 128, Nearest),
    );
    compare(
        "Float dot (65536)",
        || Float::dot(&x, &y, 128, Nearest),
        || Float::dot_parallel(&x, &y, 128, Nearest),
    );
    compare(
        "Float norm (65536)",
        || Float::norm(&x, 128, Nearest),
        || Float::norm_parallel(&x, 128, Nearest),
    );
    compare(
        "LogSumExp (512)",
        || Float::logsumexp(&x[..512], 128, Nearest),
        || Float::logsumexp_parallel(&x[..512], 128, Nearest),
    );
    let a = Matrix::new(64, 64, x[..4096].to_vec());
    compare(
        "Float matrix (64 x 64)",
        || a.checked_mul(&a, 128, Nearest).unwrap(),
        || a.checked_mul_parallel(&a, 128, Nearest).unwrap(),
    );
    let z: Vec<_> = (0..2048).map(|i| Complex::new(f(i), f(i * 7))).collect();
    let plan = FftPlan::new(z.len(), 128).unwrap();
    compare(
        "Planned FFT (2048)",
        || plan.fft(&z).unwrap(),
        || plan.fft_parallel(&z).unwrap(),
    );
    let poly = Poly::new(
        (0..2048)
            .map(|i| Int::from(i - 890).mul_2k((i % 128) as u64))
            .collect(),
    );
    compare(
        "Integer polynomial (2048)",
        || poly.mul_fft(&poly).unwrap(),
        || poly.mul_fft_parallel(&poly).unwrap(),
    );
    let points: Vec<_> = (0..512).map(|i| Int::from(i % 31 - 15)).collect();
    let small = Poly::new(poly.coeffs()[..128].to_vec());
    compare(
        "Horner (128 x 512)",
        || small.eval_many(&points),
        || small.eval_many_parallel(&points),
    );
    let confidence = Float::from_f64(0.95, 128, Nearest);
    let bootstrap = |par| {
        let mut rng = SeedRng::new(42);
        let sample = &x[..64];
        let ci = if par {
            bootstrap_interval_parallel(sample, &confidence, 512, 128, &mut rng, variance)
        } else {
            bootstrap_interval(sample, &confidence, 512, 128, &mut rng, variance)
        }
        .unwrap();
        (ci.lower, ci.upper)
    };
    compare(
        "Bootstrap variance (512)",
        || bootstrap(false),
        || bootstrap(true),
    );
    let uniform: Vec<_> = (1..=32)
        .map(|i| Float::from_f64(i as f64 / 33.0, 128, Nearest))
        .collect();
    let cdf = |x: &Float, _: u64| Ok(x.clone());
    compare(
        "Anderson-Darling (512)",
        || anderson_darling_test(&uniform, cdf, 512, 128, &mut SeedRng::new(42)).unwrap(),
        || anderson_darling_test_parallel(&uniform, cdf, 512, 128, &mut SeedRng::new(42)).unwrap(),
    );
}
