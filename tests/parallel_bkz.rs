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

#[test]
fn closest_vector_with_a_long_axis_near_a_tie() {
    use puremp::lattice::{CvpPlan, closest_vector, closest_vector_parallel};
    // The two long-axis choices are equidistant. A single unit along the
    // short axis decides the winner, invisible at this scale in f64.
    let h = Int::ONE.mul_2k(180);
    let b = [vec![Int::from(3), Int::ZERO], vec![Int::ONE, h.mul_2k(1)]];
    let targets = [vec![Int::ZERO, h.clone()], vec![Int::ONE, h.clone()]];
    let expected = [vec![Int::ZERO, Int::ZERO], b[1].clone()];
    let plan = CvpPlan::new_parallel(&b);
    assert_eq!(plan.closest_vectors(&targets), expected);
    assert_eq!(plan.closest_vectors_parallel(&targets), expected);
    for (target, answer) in targets.iter().zip(expected) {
        assert_eq!(closest_vector(&b, target), answer);
        assert_eq!(closest_vector_parallel(&b, target), answer);
    }
}

#[test]
fn single_and_batched_search_match_across_budgets() {
    use puremp::lattice::{
        CvpPlan, closest_vector_parallel, shortest_vector, shortest_vector_parallel,
    };
    let n = 18;
    let basis: Vec<Vec<_>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| Int::from(if i == j { 100 } else { (7 * i + 3 * j) % 5 - 2 }))
                .collect()
        })
        .collect();
    let target = vec![Int::from(44); n as usize];
    let plan = CvpPlan::new(&basis);
    let expected = plan.closest_vector(&target);
    let sv = shortest_vector(&basis);
    let check = || {
        assert_eq!(shortest_vector_parallel(&basis), sv);
        assert_eq!(closest_vector_parallel(&basis, &target), expected);
        assert_eq!(plan.closest_vector_parallel(&target), expected);
        assert_eq!(
            plan.closest_vectors_parallel(core::slice::from_ref(&target)),
            core::slice::from_ref(&expected)
        );
    };
    for limit in [1, 2, 4] {
        parallel::with_threads(limit, check);
    }
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(4).unwrap().install(check);
}
