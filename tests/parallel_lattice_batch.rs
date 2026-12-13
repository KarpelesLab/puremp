//! Independent bases retain their order, shapes and reduction parameters.
#![cfg(all(feature = "lattice", feature = "parallel"))]

use puremp::lattice::{
    BkzParams, bkz_reduce, bkz_reduce_batch_parallel, bkz_reduce_with,
    bkz_reduce_with_batch_parallel, lll_reduce_fp, lll_reduce_fp_batch_parallel,
    lll_reduce_fp_with, lll_reduce_fp_with_batch_parallel,
};
use puremp::{Int, parallel};

fn check_batches() {
    let rows = |v: &[[i32; 2]]| {
        v.iter()
            .map(|r| r.iter().copied().map(Int::from).collect())
            .collect()
    };
    let bases = [
        rows(&[[8, 1], [4, 7]]),
        vec![],
        rows(&[[12, 6], [9, 0], [0, 0], [8, 2]]),
        vec![vec![Int::ZERO; 3]],
        vec![vec![Int::from(7)]],
    ];
    let params = BkzParams::new(4).with_max_tours(1);
    for inputs in [&bases[..0], &bases[..1], &bases[..]] {
        assert_eq!(
            lll_reduce_fp_batch_parallel(inputs),
            inputs.iter().map(|b| lll_reduce_fp(b)).collect::<Vec<_>>()
        );
        assert_eq!(
            lll_reduce_fp_with_batch_parallel(inputs, 0.75, 0.5),
            inputs
                .iter()
                .map(|b| lll_reduce_fp_with(b, 0.75, 0.5))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            bkz_reduce_batch_parallel(inputs, 3),
            inputs.iter().map(|b| bkz_reduce(b, 3)).collect::<Vec<_>>()
        );
        assert_eq!(
            bkz_reduce_with_batch_parallel(inputs, &params),
            inputs
                .iter()
                .map(|b| bkz_reduce_with(b, &params))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn ordered_reductions() {
    for threads in [1, 2, 4] {
        parallel::with_threads(threads, check_batches);
    }
}

#[cfg(feature = "parallel-pool")]
#[test]
fn pooled_reductions() {
    parallel::ThreadPool::new(3).unwrap().install(check_batches);
}

#[test]
#[should_panic(expected = "same dimension")]
fn ragged_row_panics_propagate() {
    lll_reduce_fp_batch_parallel(&[vec![], vec![vec![Int::ONE], vec![]]]);
}

#[test]
#[should_panic(expected = "delta must lie")]
fn custom_parameters_are_checked() {
    lll_reduce_fp_with_batch_parallel(&[vec![], vec![]], 1.0, 0.5);
}
