//! Reproducible resampling across worker counts and fallback paths.
#![cfg(all(feature = "parallel", feature = "stats"))]
use puremp::{Error, Float, RandomSource, RoundingMode::Nearest, SeedRng, parallel, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
#[test]
fn same_bootstrap_stream() {
    let xs: Vec<_> = (0..47).map(|i| f((i * i) as f64)).collect();
    let mut reference = SeedRng::new(135);
    let expected = bootstrap_interval(&xs, &f(0.95), 131, 110, &mut reference, variance).unwrap();
    let next = reference.next_u64();
    for n in [1, 2, 3, 8] {
        parallel::with_threads(n, || {
            let mut rng = SeedRng::new(135);
            let interval =
                bootstrap_interval_parallel(&xs, &f(0.95), 131, 110, &mut rng, |x, p| {
                    assert_eq!(parallel::threads(), 1);
                    variance(x, p)
                });
            assert_eq!(interval.unwrap(), expected);
            assert_eq!(rng.next_u64(), next);
            assert_eq!(
                bootstrap_mean_interval_parallel(&xs, &f(0.8), 257, 80, &mut rng.clone()),
                bootstrap_mean_interval(&xs, &f(0.8), 257, 80, &mut rng)
            );
        });
    }
}
#[test]
fn errors() {
    struct Bad;
    impl RandomSource for Bad {
        fn fill_bytes(&mut self, dest: &mut [u8]) {
            dest.fill(255);
        }
    }
    let xs = [1., 2., 3.].map(f);
    let mut rng = SeedRng::new(42);
    for n in [2, 131] {
        assert_eq!(
            bootstrap_mean_interval_parallel(&xs, &f(0.8), n, 80, &mut Bad),
            Err(Error::NoConvergence)
        );
        assert_eq!(
            bootstrap_interval_parallel(&xs, &f(0.8), n, 80, &mut rng, |_, _| Err(Error::Overflow)),
            Err(Error::Overflow)
        );
        assert_eq!(
            bootstrap_interval_parallel(&xs, &f(0.8), n, 80, &mut rng, |_, p| Ok(Float::nan(p))),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        bootstrap_mean_interval_parallel(&[], &f(0.8), 201, 80, &mut rng),
        Err(Error::Domain)
    );
}
