//! Quadratic ideal counts compared with coefficient tables and lattice counts.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{QuadraticIdealPlan as Plan, QuadraticZeta},
};

#[test]
fn limits_and_owned_prefix() {
    let field = QuadraticZeta::new(-4).unwrap();
    for n in [(1 << 56) + 1, u64::MAX] {
        assert_eq!(Plan::new(&field, n).unwrap_err(), Error::ResourceLimit);
    }
    let empty = Plan::new(&field, 0).unwrap();
    assert_eq!(empty.summatory(0), Ok(Int::ZERO));
    assert_eq!(empty.summatory(1), Err(Error::Domain));
    let plan = Plan::new(&field, 1 << 56).unwrap();
    drop(field);
    assert_eq!(plan.discriminant(), -4);
    assert_eq!(plan.through(), 1 << 56);
    assert_eq!(plan.summatory(0), Ok(Int::ZERO));
    assert_eq!(plan.summatory(10), Ok(Int::from(9)));
    assert_eq!(plan.summatory((1 << 56) + 1), Err(Error::Domain));
    assert_eq!(plan.summatory(u64::MAX), Err(Error::Domain));
}

#[test]
fn shortened_prefix_and_complete_periods() {
    for d in [
        -65535, -163, -84, -8, -7, -4, -3, 5, 8, 12, 13, 17, 24, 401, 65521,
    ] {
        let field = QuadraticZeta::new(d).unwrap();
        let q = d.unsigned_abs();
        let bound = (2 * q + 1).max(129);
        let plan = Plan::new(&field, bound).unwrap();
        let coefficients = field.coefficients(bound as usize).unwrap();
        let expected = coefficients.partial_sums().unwrap();
        for n in (1..=129).chain([q - 1, q, q + 1, 2 * q - 1, 2 * q, 2 * q + 1]) {
            let want = Ok(expected[n as usize - 1].clone());
            assert_eq!(field.summatory(n), want, "D={d}, N={n}");
            assert_eq!(plan.summatory(n), want, "D={d}, N={n}");
            let short = Plan::new(&field, n).unwrap();
            assert_eq!(short.summatory(n), want, "D={d}, N={n}");
            assert_eq!(short.summatory(n + 1), Err(Error::Domain));
        }
    }
}

// Sum one range at a time over equal values of floor(n/d). This
// checks both hyperbola strips and the reciprocal remainder.
fn grouped(field: &QuadraticZeta, n: u64) -> Int {
    let chi = field.character();
    let q = chi.modulus() as u64;
    let mut sums = vec![0i64; q as usize];
    for j in 1..q as usize {
        sums[j] = sums[j - 1] + i64::from(chi.real_value(j).unwrap());
    }
    let mut value = 0;
    let mut a = 0;
    while a < n {
        let h = n / (a + 1);
        let b = n / h;
        value += h as i64 * (sums[(b % q) as usize] - sums[(a % q) as usize]);
        a = b;
    }
    Int::from(value)
}

#[test]
fn hyperbola_squares_and_character_period_boundaries() {
    for d in [-65535, -163, -7, -4, -3, 5, 8, 401, 65521] {
        let field = QuadraticZeta::new(d).unwrap();
        let plan = Plan::new(&field, 1 << 56).unwrap();
        let q = d.unsigned_abs();
        for a in [q, 2 * q, 65536] {
            for n in a * a - 1..=a * a + 1 {
                let expected = grouped(&field, n);
                assert_eq!(plan.summatory(n), Ok(expected.clone()), "D={d}, N={n}");
                assert_eq!(field.summatory(n), Ok(expected), "D={d}, N={n}");
            }
        }
    }
}

#[test]
#[ignore = "large quadratic ideal counts, run in release mode"]
fn large_counts() {
    // For D = −4 count lattice points by symmetry across the diagonal
    // with x>0, y≥0. For the others group equal floor quotients using
    // explicit square residues for 5, 163, 65521 and the period modulo 8.
    for (d, expected) in [
        (
            -4,
            [
                221069929749811,
                221069929749819,
                3537118876008252,
                56593902016217391,
            ],
        ),
        (
            5,
            [
                121149346635655,
                121149346635655,
                1938389546140860,
                31014232738280287,
            ],
        ),
        (
            -163,
            [
                69262133056486,
                69262133056486,
                1108194128988981,
                17731106063931565,
            ],
        ),
        (
            65521,
            [
                1254890690826455,
                1254890690826455,
                20078251050742594,
                321252016806815160,
            ],
        ),
        (
            8,
            [
                175422309958215,
                175422309958223,
                2806756959263932,
                44908111348221111u64,
            ],
        ),
    ] {
        let field = QuadraticZeta::new(d).unwrap();
        let plan = Plan::new(&field, 1 << 56).unwrap();
        for (n, want) in [1 << 48, (1 << 48) + 1, (1 << 52) + 13, 1 << 56]
            .into_iter()
            .zip(expected)
        {
            assert_eq!(plan.summatory(n), Ok(Int::from(want)), "D={d}, N={n}");
        }
        assert_eq!(field.summatory(1 << 48), Ok(Int::from(expected[0])));
        assert_eq!(field.summatory((1 << 48) + 1), Err(Error::ResourceLimit));
    }
}

#[test]
#[ignore = "time repeated quadratic ideal counts"]
fn ideal_plan_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    fn median<T>(f: impl Fn() -> T) -> Duration {
        let mut samples = [(); 9].map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        });
        samples.sort_unstable();
        samples[4]
    }
    for d in [-4, -163, 65521] {
        let field = QuadraticZeta::new(d).unwrap();
        let plan = Plan::new(&field, 1 << 56).unwrap();
        for n in [65536, 1_000_000_000_000] {
            let full = || field.summatory(black_box(n)).unwrap();
            let shared = || plan.summatory(black_box(n)).unwrap();
            let groups = || grouped(&field, black_box(n));
            assert_eq!(full(), groups());
            assert_eq!(shared(), groups());
            println!(
                "D={d} N={n} grouped {:?}, one-shot {:?}, shared {:?}",
                median(groups),
                median(full),
                median(shared)
            );
        }
    }
}
