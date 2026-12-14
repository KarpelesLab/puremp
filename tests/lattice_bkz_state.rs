//! A stopped reduction must keep the same path as one uninterrupted run.
#![cfg(feature = "lattice")]

use puremp::lattice::{BkzParams, BkzState, bkz_reduce_with_stats, shortest_vector};
use puremp::{Int, Rational, SeedRng};

fn dense(n: usize) -> Vec<Vec<Int>> {
    let mut rng = SeedRng::new(0x5eed);
    (0..n)
        .map(|_| (0..n).map(|_| Int::random_bits(48, &mut rng)).collect())
        .collect()
}

#[test]
fn tour_limits_pause_without_consuming_a_tour() {
    let basis = dense(16);
    let params = BkzParams::new(10);
    let full = bkz_reduce_with_stats(&basis, &params);
    assert!(full.1.insertions > 0);
    let mut state = BkzState::new(&basis, &params.clone().with_max_tours(0));
    assert_eq!(state.advance(), None);
    assert!(!state.is_converged());
    assert_eq!(state.stats().tours, 0);
    for limit in 1..=full.1.tours {
        state.set_max_tours(Some(limit));
        let stats = state.advance().unwrap();
        assert_eq!(stats.tours, limit);
        assert_eq!(state.stats(), stats);
        let snapshot = state.basis().to_vec();
        assert_eq!(state.advance(), None);
        assert_eq!(state.basis(), snapshot);
        assert_eq!(state.stats(), stats);
        assert_eq!(state.is_converged(), limit == full.1.tours);
    }
    state.set_max_tours(None);
    assert_eq!(state.advance(), None);
    assert_eq!(state.finish(), full);
}

#[test]
fn progressive_blocks_restart_convergence_only_when_size_changes() {
    let mut basis = dense(7);
    basis.push(basis[0].clone());
    basis.push(vec![Int::ZERO; 7]);
    let params = BkzParams::new(1).with_delta(Rational::ONE);
    let mut state = BkzState::new(&basis, &params);
    assert_eq!(state.basis().len(), 7);
    assert!(state.is_converged());
    for size in [4, 2, 5, usize::MAX] {
        let tours = state.stats().tours;
        state.set_block_size(size);
        assert!(!state.is_converged());
        while state.advance().is_some() {}
        assert!(state.stats().tours > tours);
        assert!(state.is_converged());
    }
    state.set_block_size(7);
    assert_eq!(state.advance(), None);
    let (rows, _) = state.finish();
    let norm = |row: &[Int]| row.iter().fold(Int::ZERO, |s, x| s + x.square());
    assert_eq!(norm(&rows[0]), norm(&shortest_vector(&basis).unwrap()));
}

#[test]
fn finishing_early_including_zero_rank_and_extreme_scales() {
    for basis in [
        vec![],
        vec![vec![], vec![]],
        vec![vec![Int::ZERO; 6]; 3],
        vec![vec![Int::ONE]],
        vec![
            vec![Int::ONE, Int::ZERO],
            vec![Int::ZERO, Int::ONE.mul_2k(1050)],
        ],
        dense(9),
    ] {
        for limit in [0, 1] {
            let params = BkzParams::new(5);
            let mut state = BkzState::new(&basis, &params);
            for _ in 0..limit {
                state.advance();
            }
            assert_eq!(
                state.finish(),
                bkz_reduce_with_stats(&basis, &params.with_max_tours(limit))
            );
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn changing_worker_limits_between_tours_preserves_decisions() {
    use puremp::parallel;
    let basis = dense(20);
    let params = BkzParams::new(10).with_max_tours(3);
    let (rows, stats) = bkz_reduce_with_stats(&basis, &params);
    let mut state = parallel::with_threads(2, || BkzState::new_parallel(&basis, &params));
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(4)
        .unwrap()
        .install(|| state.advance());
    for workers in [1, 4, 2] {
        parallel::with_threads(workers, || state.advance());
    }
    let (got, work) = state.finish();
    assert_eq!(got, rows);
    assert_eq!(work.tours, stats.tours);
    assert_eq!(work.swaps, stats.swaps);
    assert_eq!(work.insertions, stats.insertions);
}
