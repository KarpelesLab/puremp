//! Inclusive squarefree and k-free counts.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{DirichletSeries as Series, PowerFreePlan},
};

#[test]
fn independent_sieve_of_forbidden_powers() {
    const N: usize = 8193;
    for k in 2..=14 {
        let mut allowed = vec![true; N + 1];
        allowed[0] = false;
        for d in 2usize.. {
            let Some(power) = d.checked_pow(k).filter(|&p| p <= N) else {
                break;
            };
            for multiple in (power..=N).step_by(power) {
                allowed[multiple] = false;
            }
        }
        let plan = PowerFreePlan::new(k, N as u64).unwrap();
        assert_eq!(plan.exponent(), k);
        assert_eq!(plan.through(), N as u64);
        assert_eq!(plan.count(N as u64 + 1), Err(Error::Domain));
        let mut count = 0;
        for (n, yes) in allowed.into_iter().enumerate() {
            count += u64::from(yes);
            let n = n as u64;
            assert_eq!(plan.count(n), Ok(Int::from(count)), "n={n}, k={k}");
            if n <= 257 || !yes || n.is_power_of_two() {
                assert_eq!(
                    Series::power_free_count(k, n),
                    Ok(Int::from(count)),
                    "n={n}, k={k}"
                );
            }
        }
    }
}

#[test]
fn degree_and_endpoint_limits() {
    for k in [0, 1] {
        for n in [0, 1, u64::MAX] {
            assert_eq!(PowerFreePlan::new(k, n).unwrap_err(), Error::Domain);
            assert_eq!(Series::power_free_count(k, n), Err(Error::Domain));
        }
    }
    for k in [2, 3, 63, 64, u32::MAX] {
        let plan = PowerFreePlan::new(k, 0).unwrap();
        assert_eq!(plan.count(0), Ok(Int::ZERO));
        assert_eq!(plan.count(1), Err(Error::Domain));
        assert_eq!(Series::power_free_count(k, 1), Ok(Int::ONE));
    }
    for k in [64, 65, u32::MAX] {
        assert_eq!(
            Series::power_free_count(k, u64::MAX),
            Ok(Int::from(u64::MAX))
        );
    }
    // For k ≥ 41 only 2^k and its multiples can be excluded.
    for k in 41..=63 {
        let plan = PowerFreePlan::new(k, u64::MAX).unwrap();
        let p = 1u64 << k;
        for n in [p - 1, p, p + 1, u64::MAX] {
            assert_eq!(plan.count(n), Ok(Int::from(n - (n >> k))));
        }
    }
}

// Direct sum with a full Möbius sieve through sqrt(n). No Mertens
// recursion, compressed prefixes or quotient grouping.
fn direct(n: u64) -> Int {
    let r = n.isqrt() as usize;
    let mut composite = vec![false; r + 1];
    let mut mu = vec![1i8; r + 1];
    for p in 2..=r {
        if composite[p] {
            continue;
        }
        for i in (p..=r).step_by(p) {
            composite[i] = true;
            mu[i] = -mu[i];
        }
        if p <= r / p {
            for i in (p * p..=r).step_by(p * p) {
                mu[i] = 0;
            }
        }
    }
    let mut sum = 0i128;
    for (d, &m) in mu.iter().enumerate().skip(1) {
        sum += i128::from(m) * i128::from(n / (d as u64).pow(2));
    }
    Int::from_i128(sum)
}

#[test]
fn squarefree_grouping_and_reused_prefix() {
    let plan = PowerFreePlan::new(2, 1_000_000_000_000).unwrap();
    for r in [31u64, 64, 127, 257, 337, 1024, 3125, 65536, 99991] {
        let sq = r * r;
        for n in sq - 1..=sq + 1 {
            let expected = direct(n);
            assert_eq!(plan.count(n), Ok(expected.clone()), "n={n}");
            assert_eq!(Series::squarefree_count(n), Ok(expected), "n={n}");
        }
    }
}

#[test]
fn count_checkpoints() {
    for (k, n, expected) in [
        (2, 1_000_000, 607_926),
        (2, 1_000_000_000, 607_927_124),
        (2, 1_000_000_000_000, 607_927_102_274),
        (2, 1_000_000_000_000_000, 607_927_101_854_103),
        (3, 1_000_000, 831_910),
        (3, 1_000_000_000_000, 831_907_372_522),
        (3, 1_000_000_000_000_000, 831_907_372_580_692),
        (4, u64::MAX, 17_043_655_258_566_511_333u64),
        (5, u64::MAX, 17_789_806_456_824_013_144),
        (6, u64::MAX, 18_132_274_906_094_090_111),
        (7, u64::MAX, 18_294_002_373_467_913_463),
        (8, u64::MAX, 18_371_835_556_137_121_738),
    ] {
        assert_eq!(
            Series::power_free_count(k, n),
            Ok(Int::from(expected)),
            "n={n}, k={k}"
        );
    }
}

#[test]
#[ignore = "full-width sieve and extreme queries, run in release mode"]
fn full_width_counts() {
    // Independent linear sieve to 10^7, grouping [a,b] with constant
    // floor(n/d²) and recovering M beyond 10^7 by summing equal
    // quotients in M(x) = 1 − ∑_{j=2}^x M(floor(x/j)).
    let plan = PowerFreePlan::new(2, u64::MAX).unwrap();
    for (n, expected) in [
        (0, 0),
        (1, 1),
        (1_000_000_000_000, 607_927_102_274),
        (1 << 48, 171_116_266_836_714),
        (1_000_000_000_000_000, 607_927_101_854_103),
        (1_000_000_000_000_000_000, 607_927_101_854_022_750),
        ((1 << 62) - 1, 2_803_568_915_843_303_403),
        (1 << 62, 2_803_568_915_843_303_403),
        ((1 << 63) - 1, 5_607_137_831_686_600_206),
        (1 << 63, 5_607_137_831_686_600_206),
        (u64::MAX, 11_214_275_663_373_200_251u64),
    ] {
        assert_eq!(plan.count(n), Ok(Int::from(expected)), "n={n}");
    }
    let cubes = PowerFreePlan::new(3, u64::MAX).unwrap();
    for (n, expected) in [
        (1_000_000_000_000, 831_907_372_522),
        (1_000_000_000_000_000_000, 831_907_372_580_707_771),
        (u64::MAX, 15_345_982_395_028_449_439u64),
    ] {
        assert_eq!(cubes.count(n), Ok(Int::from(expected)), "n={n}");
    }
}

#[test]
#[ignore = "compare a full sieve with one-shot and repeated queries"]
fn squarefree_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    fn median(f: impl Fn() -> Int) -> Duration {
        let mut samples = [(); 7].map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        });
        samples.sort_unstable();
        samples[3]
    }
    for n in [1_000_000_000_000, 1_000_000_000_000_000, u64::MAX] {
        let plan = PowerFreePlan::new(2, n).unwrap();
        let once = || Series::squarefree_count(black_box(n)).unwrap();
        let repeated = || plan.count(black_box(n)).unwrap();
        assert_eq!(once(), repeated());
        if n == 1_000_000_000_000 {
            assert_eq!(direct(n), once());
            println!("N={n} full sieve {:?}", median(|| direct(black_box(n))));
        }
        println!(
            "N={n} one-shot {:?}, shared {:?}",
            median(once),
            median(repeated)
        );
    }
}
