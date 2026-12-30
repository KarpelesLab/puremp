//! Large arithmetic sums checked against independent coefficient tables.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{DirichletSeries as Series, MertensPlan},
};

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

#[test]
fn mertens_plan_matches_two_convolutions() {
    let n = 4097;
    let zeta = Series::zeta(n).unwrap();
    let mobius = zeta.inverse().unwrap();
    let id = Series::new((1..=n).map(Int::from).collect()).unwrap();
    let phi = id.convolve(&mobius).unwrap();
    let plan = MertensPlan::new(n as u64).unwrap();
    assert_eq!(plan.through(), n as u64);
    let mut m = Int::ZERO;
    let mut t = Int::ZERO;
    for i in 0..=n {
        if i > 0 {
            m += mobius.coefficient(i).unwrap();
            t += phi.coefficient(i).unwrap();
        }
        let end = i as u64;
        assert_eq!(
            plan.mertens_and_totient(end),
            Ok((m.clone(), t.clone())),
            "n={i}"
        );
        if i <= 20 || [255, 256, 257, 1023, 1024, 1025, n].contains(&i) {
            assert_eq!(Series::mertens(end), Ok(m.clone()));
            assert_eq!(Series::euler_phi_summatory(end), Ok(t.clone()));
            assert_eq!(plan.mertens(end), Ok(m.clone()));
            assert_eq!(plan.euler_phi_summatory(end), Ok(t.clone()));
        }
    }
}

#[test]
fn mertens_limits() {
    let plan = MertensPlan::new(0).unwrap();
    assert_eq!(plan.mertens_and_totient(0), Ok((Int::ZERO, Int::ZERO)));
    assert_eq!(plan.mertens(1), Err(Error::Domain));
    assert_eq!(plan.euler_phi_summatory(1), Err(Error::Domain));
    assert_eq!(plan.mertens_and_totient(u64::MAX), Err(Error::Domain));
    for n in [(1 << 40) + 1, u64::MAX] {
        assert_eq!(MertensPlan::new(n).unwrap_err(), Error::ResourceLimit);
        assert_eq!(Series::mertens(n), Err(Error::ResourceLimit));
        assert_eq!(Series::euler_phi_summatory(n), Err(Error::ResourceLimit));
    }
}

#[test]
fn mertens_and_totient_checkpoints() {
    let plan = MertensPlan::new(100_000_000).unwrap();
    // Cross a sieve block, a second block and the end of the prefix.
    for b in [1 << 15, 1 << 16, 1 << 17] {
        for n in b - 1..=b + 1 {
            let (m, phi) = plan.mertens_and_totient(n).unwrap();
            let (prev_m, prev_phi) = plan.mertens_and_totient(n - 1).unwrap();
            assert_eq!(m.sub(&prev_m), Int::from(Int::from(n).moebius_mu()));
            assert_eq!(phi.sub(&prev_phi), Int::from(n).euler_phi());
        }
    }
    for (n, m, phi) in [
        (1_000_000, 212, 303963552392u64),
        (10_000_000, 1037, 30396356427242),
        (100_000_000, 1928, 3039635516365908),
    ] {
        assert_eq!(
            plan.mertens_and_totient(n),
            Ok((Int::from(m), Int::from(phi)))
        );
    }
}

#[test]
#[ignore = "large floor quotients through 2^40, run in release mode"]
fn mertens_extremes() {
    // Independent linear μ/φ sieve through 5,000,000 and separate
    // grouped inversions of μ*1=ε and φ*1=id above that bound.
    let plan = MertensPlan::new(1 << 40).unwrap();
    for (n, m, t) in [
        (1_000_000_000, -222, "303963551173008414"),
        (10_000_000_000, -33722, "30396355092886216366"),
        (12_345_678_901, 11133, "46328844000443283138"),
        (100_000_000_000, -87856, "3039635509283386211140"),
        (1_000_000_000_000, 62366, "303963550927059804025910"),
        (1 << 40, 101597, "367469384937443901769598"),
    ] {
        assert_eq!(
            plan.mertens_and_totient(n),
            Ok((Int::from(m), t.parse().unwrap())),
            "n={n}"
        );
    }
}

#[test]
#[ignore = "compare one-shot and repeated large endpoint queries"]
fn mertens_timings() {
    use std::hint::black_box;
    for through in [1_000_000, 100_000_000, 10_000_000_000] {
        let plan = MertensPlan::new(through).unwrap();
        let separate = || {
            (
                Series::mertens(black_box(through)).unwrap(),
                Series::euler_phi_summatory(black_box(through)).unwrap(),
            )
        };
        let joint = || plan.mertens_and_totient(black_box(through)).unwrap();
        assert_eq!(separate(), joint());
        let build = median(|| MertensPlan::new(black_box(through)).unwrap());
        println!(
            "N={through} separate {:?}, build {build:?}, shared {:?}",
            median(separate),
            median(joint)
        );
    }
}
