//! Serial and parallel BKZ must make the same choices, including ties.
#![cfg(all(feature = "parallel", feature = "lattice"))]

use puremp::lattice::{
    BkzParams, bkz_reduce, bkz_reduce_parallel, bkz_reduce_with, bkz_reduce_with_parallel,
};
use puremp::{Int, Nat, Rational, SeedRng, parallel};

#[test]
fn dependent_inputs_and_exact_delta() {
    let mut b = vec![
        vec![Int::from(3), Int::from(4)],
        vec![Int::from(3), Int::from(5)],
        vec![Int::ZERO, Int::ZERO],
        vec![Int::from(6), Int::from(9)],
    ];
    let params = BkzParams::new(4).with_delta(Rational::ONE);
    for _ in 0..=b.len() {
        assert_eq!(bkz_reduce_parallel(&b, 3), bkz_reduce(&b, 3));
        assert_eq!(
            bkz_reduce_with_parallel(&b, &params),
            bkz_reduce_with(&b, &params)
        );
        b.pop();
    }
}

#[test]
fn dense_bkz_keeps_tour_order() {
    let mut rng = SeedRng::new(1912);
    let b: Vec<Vec<_>> = (0..28)
        .map(|_| {
            (0..28)
                .map(|_| Int::from(Nat::random_bits(32, &mut rng)))
                .collect()
        })
        .collect();
    let params = BkzParams::new(6).with_max_tours(1);
    let expected = bkz_reduce_with(&b, &params);
    for n in [1, 3] {
        let actual = parallel::with_threads(n, || bkz_reduce_with_parallel(&b, &params));
        assert_eq!(actual, expected);
    }
    #[cfg(feature = "parallel-pool")]
    {
        let pool = parallel::ThreadPool::new(4).unwrap();
        assert_eq!(
            pool.install(|| bkz_reduce_with_parallel(&b, &params)),
            expected
        );
    }
}

#[test]
#[should_panic(expected = "delta must lie")]
fn invalid_delta() {
    let params = BkzParams::new(2).with_delta(Rational::ZERO);
    bkz_reduce_with_parallel(&[], &params);
}
