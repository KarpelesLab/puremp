//! Large arithmetic sums checked against independent coefficient tables.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, lfunctions::DirichletSeries as Series};

#[test]
fn divisor_sums_match_euler_products() {
    for k in [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 32, 64] {
        let table = Series::divisor_sigma(k, 257).unwrap();
        assert_eq!(Series::divisor_sigma_summatory(k, 0), Ok(Int::ZERO));
        for (i, sum) in table.partial_sums().unwrap().into_iter().enumerate() {
            let n = i as u64 + 1;
            if k == 0 {
                assert_eq!(Series::divisor_count_summatory(n), Ok(sum.clone()));
            }
            assert_eq!(
                Series::divisor_sigma_summatory(k, n),
                Ok(sum),
                "k={k}, n={n}"
            );
        }
    }
}

#[test]
fn divisor_sum_limits() {
    let limit = Err(Error::ResourceLimit);
    assert_eq!(Series::divisor_count_summatory((1 << 48) + 1), limit);
    assert_eq!(Series::divisor_sigma_summatory(1, (1 << 48) + 1), limit);
    assert_eq!(Series::divisor_sigma_summatory(2, (1 << 40) + 1), limit);
    assert_eq!(Series::divisor_sigma_summatory(513, 0), limit);
    assert_eq!(Series::divisor_sigma_summatory(u32::MAX, u64::MAX), limit);
    assert_eq!(Series::divisor_sigma_summatory(512, 1), Ok(Int::ONE));
    let max_root = (1u64 << 28) / 513u64.pow(2);
    assert_eq!(
        Series::divisor_sigma_summatory(512, (max_root + 1).pow(2)),
        limit
    );
}

#[test]
fn large_divisor_sums() {
    // Independent grouped-quotient evaluation, summing
    // q (S_k(b) − S_k(a−1)) over a ≤ d ≤ b with floor(N/d)=q.
    for (k, n, expected) in [
        (0, 1_000_000_000_000, "27785452449086"),
        (1, 1_000_000_000_000, "822467033425357340138978"),
        (2, 1_000_000_000_000, "400685634387260677698918846901198264"),
        (3, 100_000_000, "27058081425562956792568189438347"),
        (4, 100_000_007, "2073856285812876902848948552488165641337"),
        (
            5,
            100_000_007,
            "169557253201934619678796390896534729986881304443",
        ),
        (
            6,
            100_000_007,
            "14404997235040112540336259586616234943222258180125336649",
        ),
    ] {
        assert_eq!(
            Series::divisor_sigma_summatory(k, n),
            expected.parse(),
            "k={k}, n={n}"
        );
    }
}

#[test]
#[ignore = "maximum endpoints and large powers, run in release mode"]
fn divisor_extremes() {
    for (k, n, expected) in [
        (0, 1 << 48, "9408440707221636"),
        (1, 1 << 48, "65162551786750797440906913385"),
        (
            3,
            1_000_000_000_000,
            "270580808428368136058862811569987002421164612762",
        ),
        (
            4,
            1_000_000_000_000,
            "207385551029210356772283171032167151461355284409650828306072",
        ),
        (
            5,
            1_000_000_000_000,
            "169557176997925180443936859891971629259904103879611362386466043848985778",
        ),
        (
            6,
            8_589_934_599,
            "497097927426702665286254562298371307552067209294807093504419363518651",
        ),
    ] {
        assert_eq!(
            Series::divisor_sigma_summatory(k, n),
            expected.parse(),
            "k={k}, n={n}"
        );
    }
    for k in [3u32, 4, 5, 6, 11, 512] {
        let limit = if k <= 5 {
            // First endpoint using the general polynomial in the first strip.
            (1 << if k == 5 { 21 } else { 120 / (k + 1) }) + 1
        } else if k == 512 {
            ((1u64 << 28) / 513u64.pow(2)).pow(2)
        } else {
            1 << 25
        };
        let prev = Series::divisor_sigma_summatory(k, limit - 1).unwrap();
        let next = Series::divisor_sigma_summatory(k, limit).unwrap();
        assert_eq!(next.sub(&prev), Int::from(limit).divisor_sigma(k));
    }
}

fn median<T>(f: impl Fn() -> T) -> std::time::Duration {
    use std::{hint::black_box, time::Instant};
    let sample = |n| {
        let start = Instant::now();
        for _ in 0..n {
            black_box(f());
        }
        start.elapsed()
    };
    let mut n = 1;
    while n < 65536 && sample(n).as_micros() < 1000 {
        n *= 2;
    }
    let mut times = [(); 7].map(|_| sample(n));
    times.sort_unstable();
    times[3] / n
}

#[test]
#[ignore = "large arithmetic sums, run with --release --ignored --nocapture"]
fn divisor_timings() {
    use std::hint::black_box;
    for k in [0, 1, 2, 5, 11] {
        let end = 65_536;
        let table = || {
            Series::divisor_sigma(k, black_box(end))
                .unwrap()
                .summatory(end)
                .unwrap()
        };
        let direct = || Series::divisor_sigma_summatory(k, black_box(end as u64)).unwrap();
        assert_eq!(table(), direct());
        println!(
            "σ_{k} through {end} table {:?}, direct {:?}",
            median(table),
            median(direct)
        );
    }
    for k in [0, 1, 2, 3, 5, 11, 512] {
        let n = if k == 512 {
            1_000_000
        } else {
            1_000_000_000_000
        };
        let t = median(|| Series::divisor_sigma_summatory(k, black_box(n)).unwrap());
        println!("σ_{k} through {n} direct {t:?}");
    }
}
