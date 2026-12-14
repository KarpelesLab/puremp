//! Serial and threaded lattice reductions and vector searches.
use super::{Rng, knapsack, square, time};
use puremp::lattice::{
    BkzParams, CvpPlan, bkz_reduce_with, bkz_reduce_with_batch_parallel, bkz_reduce_with_parallel,
    closest_vector, closest_vector_parallel, lll_reduce, lll_reduce_fp,
    lll_reduce_fp_batch_parallel, lll_reduce_fp_parallel, lll_reduce_fp_transform,
    lll_reduce_fp_transform_parallel, lll_reduce_parallel, shortest_vector,
    shortest_vector_parallel,
};
use puremp::{Int, parallel};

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
    for block in [6, 12, 20] {
        let params = BkzParams::new(block).with_max_tours(1);
        compare(
            &format!("BKZ-{block} 32x32, 32 bits, one tour"),
            || bkz_reduce_with(&b, &params),
            || bkz_reduce_with_parallel(&b, &params),
        );
    }
    // Large Gram determinants make parallel exact swap updates worthwhile.
    let wide = square(&mut Rng(0x5eed), 32, 128);
    compare(
        "Exact LLL 32x32, 128 bits",
        || lll_reduce(&wide),
        || lll_reduce_parallel(&wide),
    );
    let params = BkzParams::new(12).with_max_tours(1);
    compare(
        "BKZ-12 32x32, 128 bits, one tour",
        || bkz_reduce_with(&wide, &params),
        || bkz_reduce_with_parallel(&wide, &params),
    );
    let batch: Vec<_> = (0..16).map(|_| square(&mut rng, 32, 128)).collect();
    compare(
        "LLL 16 bases 32x32, 128 bits",
        || batch.iter().map(|b| lll_reduce_fp(b)).collect::<Vec<_>>(),
        || lll_reduce_fp_batch_parallel(&batch),
    );
    let batch: Vec<_> = (0..8).map(|_| square(&mut rng, 20, 16)).collect();
    compare(
        "BKZ-12 8 bases 20x20, one tour",
        || {
            batch
                .iter()
                .map(|b| bkz_reduce_with(b, &params))
                .collect::<Vec<_>>()
        },
        || bkz_reduce_with_batch_parallel(&batch, &params),
    );
    vector_search();
}

fn vector_search() {
    let mut rng = Rng(0xdada);
    let basis = square(&mut rng, 24, 32);
    compare(
        "SVP 24x24, 32 bits",
        || shortest_vector(&basis),
        || shortest_vector_parallel(&basis),
    );

    // Compare rebuilding the reduction for every target with sharing a
    // single plan. Keep the one-time plan construction outside the timer.
    let targets: Vec<Vec<_>> = (0..16)
        .map(|_| (0..24).map(|_| rng.big(48)).collect())
        .collect();
    let direct = || {
        targets
            .iter()
            .map(|t| closest_vector(&basis, t))
            .collect::<Vec<_>>()
    };
    let plan = CvpPlan::new(&basis);
    assert_eq!(plan.closest_vectors(&targets), direct());
    compare("CVP 16 targets, 24x24, one-shot", direct, || {
        parallel::map(&targets, |t| closest_vector(&basis, t))
    });
    compare(
        "CVP 16 targets, 24x24, planned",
        || plan.closest_vectors(&targets),
        || plan.closest_vectors_parallel(&targets),
    );

    // A nearly orthogonal basis with a target close to half a step along
    // every axis gives many plausible branches for a single search.
    let mut rng = Rng(0xdada);
    let basis: Vec<Vec<_>> = (0..24)
        .map(|i| {
            (0..24)
                .map(|j| if i == j { Int::from(100) } else { rng.big(1) })
                .collect()
        })
        .collect();
    let target = vec![Int::from(44); 24];
    let plan = CvpPlan::new(&basis);
    compare(
        "CVP near diagonal 24x24, one-shot",
        || closest_vector(&basis, &target),
        || closest_vector_parallel(&basis, &target),
    );
    compare(
        "CVP near diagonal 24x24, planned",
        || plan.closest_vector(&target),
        || plan.closest_vector_parallel(&target),
    );

    // Long trailing directions leave almost all the work in the zero suffix.
    // The first off-diagonal row gives a much smaller radius once discovered.
    let mut basis = vec![vec![Int::ZERO; 36]; 36];
    for (i, row) in basis.iter_mut().enumerate() {
        row[i] = Int::from(if i <= 21 { 16 } else { 28 });
    }
    basis[21][..21].fill(Int::from(7));
    let mut target = vec![Int::ZERO; 36];
    target[..21].fill(Int::from(7));
    let plan = CvpPlan::new(&basis);
    assert_eq!(plan.closest_vector(&target), basis[21]);
    compare(
        "CVP skewed 36x36, planned",
        || plan.closest_vector(&target),
        || plan.closest_vector_parallel(&target),
    );
}
