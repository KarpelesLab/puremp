//! Exact integral LLL transformations and deterministic parallel reductions.
#![cfg(feature = "lattice")]
use puremp::lattice::{
    lll_reduce, lll_reduce_delta, lll_reduce_transform, lll_reduce_transform_delta,
};
use puremp::{Int, Rational, SeedRng};

fn check(b: &[Vec<Int>], delta: &Rational) {
    let (r, u) = lll_reduce_transform_delta(b, delta);
    assert_eq!(r, lll_reduce_delta(b, delta));
    assert_eq!(u.len(), b.len());
    for (c, row) in u.iter().zip(&r) {
        assert_eq!(c.len(), b.len());
        let mut sum = vec![Int::ZERO; row.len()];
        for (v, coeff) in b.iter().zip(c) {
            for (dst, x) in sum.iter_mut().zip(v) {
                dst.addmul(coeff, x);
            }
        }
        assert_eq!(&sum, row);
    }
    #[cfg(feature = "matrix")]
    assert!(
        puremp::Matrix::<Int>::new(b.len(), b.len(), u.iter().flatten().cloned().collect())
            .determinant()
            .abs()
            .is_one()
    );
    #[cfg(feature = "parallel")]
    {
        use puremp::{
            lattice::{lll_reduce_delta_parallel, lll_reduce_transform_delta_parallel},
            parallel,
        };
        let verify = || {
            assert_eq!(lll_reduce_delta_parallel(b, delta), r);
            assert_eq!(
                lll_reduce_transform_delta_parallel(b, delta),
                (r.clone(), u.clone())
            );
        };
        for workers in [1, 3] {
            parallel::with_threads(workers, verify);
        }
        #[cfg(feature = "parallel-pool")]
        parallel::ThreadPool::new(4).unwrap().install(verify);
    }
}

#[test]
fn exact_dependent_returns_identity() {
    let z = Int::ZERO;
    for b in [
        vec![],
        vec![vec![]],
        vec![vec![], vec![]],
        vec![vec![z.clone(), z]],
        vec![vec![Int::ONE; 20]; 20],
        vec![vec![Int::ONE], vec![Int::from(2)]],
        vec![
            vec![Int::ONE, Int::from(3)],
            vec![Int::from(2), Int::from(6)],
        ],
    ] {
        let (r, u) = lll_reduce_transform(&b);
        assert_eq!(r, b);
        for (i, row) in u.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                assert_eq!(x, &Int::from(i32::from(i == j)));
            }
        }
        check(&b, &Rational::ONE);
    }
}

#[test]
fn dense_and_half_integer_reductions() {
    let mut rng = SeedRng::new(0x5411);
    for (n, bits) in [(3, 5), (7, 76), (16, 48), (22, 192)] {
        let b: Vec<Vec<_>> = (0..n)
            .map(|_| {
                (0..n + 3)
                    .map(|_| Int::random_bits(bits, &mut rng))
                    .collect()
            })
            .collect();
        check(&b, &Rational::new(Int::from(99), Int::from(100)));
        let (r, _) = lll_reduce_transform(&b);
        assert_eq!(r, lll_reduce(&b));
        #[cfg(feature = "parallel")]
        {
            use puremp::lattice::{lll_reduce_parallel, lll_reduce_transform_parallel};
            assert_eq!(r, lll_reduce_parallel(&b));
            assert_eq!(lll_reduce_transform_parallel(&b), lll_reduce_transform(&b));
        }
    }
    for c in [-5, -3, -1, 1, 3, 5] {
        check(
            &[
                vec![Int::from(2), Int::ZERO],
                vec![Int::from(c), Int::from(7)],
            ],
            &Rational::ONE,
        );
    }
}

#[test]
#[should_panic(expected = "same dimension")]
fn check_dimensions_before_rank_shortcut() {
    lll_reduce_transform(&[vec![Int::ONE], vec![]]);
}

#[test]
fn reject_invalid_delta_before_rank_shortcuts() {
    use std::panic::catch_unwind;
    let big = Int::ONE.mul_2k(200);
    for invalid in [
        Rational::ZERO,
        Rational::new(Int::ONE, Int::from(4)),
        Rational::new(big.add_u64(1), big.clone()),
    ] {
        assert!(catch_unwind(|| lll_reduce_delta(&[], &invalid)).is_err());
        assert!(catch_unwind(|| lll_reduce_transform_delta(&[], &invalid)).is_err());
        #[cfg(feature = "parallel")]
        {
            use puremp::lattice::{lll_reduce_delta_parallel, lll_reduce_transform_delta_parallel};
            assert!(catch_unwind(|| lll_reduce_delta_parallel(&[], &invalid)).is_err());
            assert!(catch_unwind(|| lll_reduce_transform_delta_parallel(&[], &invalid)).is_err());
        }
    }
    // One unit above the lower endpoint must not be lost to floating rounding.
    let near = Rational::new(big.add_u64(1), big.mul_2k(2));
    check(
        &[vec![Int::ONE, Int::ZERO], vec![Int::ZERO, Int::ONE]],
        &near,
    );
}
