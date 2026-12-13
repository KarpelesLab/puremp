//! Serial and threaded reductions of identical integer bases.
use super::{Rng, knapsack, square, time};
use puremp::lattice::{
    BkzParams, bkz_reduce_with, bkz_reduce_with_parallel, lll_reduce_fp, lll_reduce_fp_parallel,
    lll_reduce_fp_transform, lll_reduce_fp_transform_parallel,
};
use puremp::parallel;

fn compare<T: PartialEq>(name: &str, serial: impl Fn() -> T, threaded: impl Fn() -> T) {
    let expected = serial();
    let limits = [0, 1, 2, 4, 8];
    let mut samples = limits.map(|_| Vec::new());
    // Rotate the first configuration in each round.
    for round in 0..limits.len() {
        for step in 0..limits.len() {
            let i = (step + round) % limits.len();
            let threads = limits[i];
            if threads > parallel::threads() {
                continue;
            }
            let (got, seconds) = if threads == 0 {
                time(&serial)
            } else {
                time(|| parallel::with_threads(threads, &threaded))
            };
            assert!(got == expected, "{name} differs at limit {threads}");
            samples[i].push(seconds * 1000.0);
        }
    }
    print!("{name:34}");
    for sample in &mut samples {
        sample.sort_unstable_by(f64::total_cmp);
        if let Some(median) = sample.get(sample.len() / 2) {
            print!("{median:11.3}");
        } else {
            print!("{:>11}", "-");
        }
    }
    println!();
}

pub(super) fn run() {
    let mode = if parallel::pooled() {
        "pooled"
    } else {
        "scoped"
    };
    println!("Median milliseconds over five runs ({mode}, including caller)");
    println!(
        "{:34}{:>11}{:>11}{:>11}{:>11}{:>11}",
        "Operation", "Serial", 1, 2, 4, 8
    );
    for (n, bits) in [(24, 64), (64, 128), (64, 1024), (40, 2048)] {
        let mut rng = Rng(0x5eed ^ (n as u64) << 20 ^ u64::from(bits));
        let b = square(&mut rng, n, bits);
        compare(
            &format!("LLL {n}x{n}, {bits} bits"),
            || lll_reduce_fp(&b),
            || lll_reduce_fp_parallel(&b),
        );
    }
    let mut rng = Rng(0x5eed);
    let k = knapsack(&mut rng, 48, 100);
    compare(
        "Knapsack 48, 100 bits",
        || lll_reduce_fp(&k),
        || lll_reduce_fp_parallel(&k),
    );
    let t = square(&mut rng, 48, 512);
    compare(
        "Transform 48x48, 512 bits",
        || lll_reduce_fp_transform(&t),
        || lll_reduce_fp_transform_parallel(&t),
    );
    let b = square(&mut rng, 32, 32);
    let params = BkzParams::new(6).with_max_tours(1);
    compare(
        "BKZ-6 32x32, 32 bits, one tour",
        || bkz_reduce_with(&b, &params),
        || bkz_reduce_with_parallel(&b, &params),
    );
    let batch: Vec<_> = (0..16).map(|_| square(&mut rng, 32, 128)).collect();
    compare(
        "16 bases 32x32, 128 bits",
        || batch.iter().map(|b| lll_reduce_fp(b)).collect::<Vec<_>>(),
        || parallel::map(&batch, |b| lll_reduce_fp(b)),
    );
}
