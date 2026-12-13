//! Exact parallel product trees across split points and worker budgets.
#![cfg(feature = "parallel")]
use puremp::{Int, parallel};

#[test]
fn small_and_extreme() {
    assert_eq!(Int::factorial_parallel(0), Int::ONE);
    assert_eq!(Int::factorial_parallel(1), Int::ONE);
    for (n, k) in [
        (0, 0),
        (0, 1),
        (21, 22),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
        (80, 41),
    ] {
        assert_eq!(Int::binomial_parallel(n, k), Int::binomial(n, k));
    }
}

#[test]
fn balanced_products_and_symmetry() {
    for (n, k) in [(8192, 4096), (16391, 8194), (u64::MAX, 4097)] {
        let expected = Int::binomial(n, k);
        for threads in [1, 2, 3, 4] {
            parallel::with_threads(threads, || {
                assert_eq!(Int::binomial_parallel(n, k), expected);
                assert_eq!(Int::binomial_parallel(n, n - k), expected);
            });
        }
    }
    for n in [8191, 8192, 8193, 16391] {
        let expected = Int::factorial(n);
        for threads in [1, 2, 3, 4] {
            parallel::with_threads(threads, || assert_eq!(Int::factorial_parallel(n), expected));
        }
    }
}

#[test]
fn large_factorial_root_product() {
    // Large enough for a parallel NTT at the root of the product tree.
    let expected = Int::factorial(65537);
    parallel::with_threads(4, || assert_eq!(Int::factorial_parallel(65537), expected));
}

#[test]
fn central_coefficients_across_sieve_chunks() {
    // At least three chunks, including the last partial word. Use the
    // factorial identity to exercise repeated borrows independently.
    let (n, k) = (393_241, 196_601);
    let expected = Int::binomial(n, k);
    parallel::with_threads(3, || {
        assert_eq!(Int::binomial_parallel(n, k), expected);
        assert_eq!(Int::binomial_parallel(n, n - k), expected);
    });
    for (n, k) in [(512, 64), (729, 364), (1025, 512), (4097, 137)] {
        let lhs = Int::binomial_parallel(n, k)
            .mul(&Int::factorial(k))
            .mul(&Int::factorial(n - k));
        assert_eq!(lhs, Int::factorial(n));
    }
}
