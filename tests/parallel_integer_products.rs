//! Check independent Karatsuba, Toom and transform subproducts.
#![cfg(feature = "parallel")]
use puremp::{Nat, SeedRng, parallel};

fn check(widths: &[usize]) {
    let mut rng = SeedRng::new(9184);
    for &n in widths {
        let base = Nat::one().shl(64 * n as u64);
        let x = base.checked_sub(&Nat::one()).unwrap();
        let y = Nat::random_bits(64 * (n - 1) as u64, &mut rng);
        let z = Nat::random_bits(64 * (2 * n.div_ceil(3) + 1) as u64, &mut rng);
        for (a, b) in [(&x, &x), (&y, &x), (&x, &z), (&z, &y)] {
            let expected = a.mul(b);
            for t in [3, 5] {
                parallel::with_threads(t, || assert_eq!(a.mul_parallel(b), expected));
            }
        }
    }
}

#[test]
fn scoped_subproducts() {
    check(&[1023, 1024, 1025, 1026, 1537, 2048, 3585]);
}

#[cfg(feature = "parallel-pool")]
#[test]
fn pooled_subproducts() {
    let pool = parallel::ThreadPool::new(6).unwrap();
    pool.install(|| {
        check(&[255, 256, 257, 258, 511, 512, 1027]);
        let mut rng = SeedRng::new(9185);
        let x = Nat::random_bits(64 * 32768, &mut rng);
        let y = Nat::random_bits(64 * 32768, &mut rng);
        assert_eq!(x.mul_parallel(&y), x.mul(&y));
    });
}
