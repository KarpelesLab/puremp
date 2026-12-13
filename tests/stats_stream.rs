//! Partitioned and centered streaming moment checks.
#![cfg(feature = "stats")]
use puremp::{Error, Float, Int, RoundingMode::Nearest, stats::*};

fn f(n: i64) -> Float {
    Float::from_int(&Int::from(n), 72, Nearest)
}

#[test]
fn partitions_preserve_centered_moments() {
    let offset = Float::from_int_exp(&Int::ONE, 700, 800, Nearest);
    let x: Vec<_> = (1..=35).map(|n| &offset + f(n)).collect();
    let y: Vec<_> = (1..=35).map(|n| f(4 - n * n)).collect();
    let mut all = StreamingCovariance::new(73).unwrap();
    for (xs, ys) in x.chunks(6).zip(y.chunks(6)) {
        let mut batch = StreamingCovariance::new(73).unwrap();
        for (x, y) in xs.iter().zip(ys) {
            batch.push(x, y).unwrap();
        }
        all.merge(&batch).unwrap();
    }
    assert_eq!(all.count(), 35);
    assert_eq!(all.x().min(), x.first());
    assert_eq!(all.x().max(), x.last());
    assert_eq!(all.x().mean(), mean(&x, 73));
    assert_eq!(all.x().variance(), variance(&x, 73));
    assert_eq!(all.x().sample_variance(), sample_variance(&x, 73));
    assert_eq!(all.x().std_dev(), std_dev(&x, 73));
    assert_eq!(all.y().sample_std_dev(), sample_std_dev(&y, 73));
    assert_eq!(all.covariance(), covariance(&x, &y, 73));
    assert_eq!(all.sample_covariance(), sample_covariance(&x, &y, 73));
    assert_eq!(all.correlation(), correlation(&x, &y, 73));
}

#[test]
fn errors_are_atomic() {
    let mut a = StreamingCovariance::new(64).unwrap();
    assert!(a.x().mean().is_err() && a.covariance().is_err());
    a.push(&f(2), &f(1)).unwrap();
    assert_eq!(a.x().variance(), Ok(f(0)));
    assert!(a.sample_covariance().is_err() && a.correlation().is_err());
    assert!(a.push(&f(1), &Float::infinity(16)).is_err());
    assert!(a.merge(&StreamingCovariance::new(16).unwrap()).is_err());
    assert_eq!(a.count(), 1);
    assert_eq!(a.x().mean(), Ok(f(2)));
    for _ in 0..63 {
        a.merge(&a.clone()).unwrap();
    }
    assert_eq!(a.count(), 1 << 63);
    assert_eq!(a.merge(&a.clone()), Err(Error::Overflow));
    assert_eq!(a.count(), 1 << 63);
    assert_eq!(a.y().mean(), Ok(f(1)));
}

#[test]
fn tiny_sum_survives_cancellation() {
    let big = Float::from_int_exp(&Int::ONE, 10000, 64, Nearest);
    let mut s = StreamingStats::new(64).unwrap();
    for x in [&big, &f(3), &big.neg()] {
        s.push(x).unwrap();
    }
    assert_eq!(s.mean(), Ok(f(1)));
}
