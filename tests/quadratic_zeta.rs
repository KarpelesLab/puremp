//! Quadratic zeta coefficients from independent local and global descriptions.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Rational,
    lfunctions::{DirichletSeries, QuadraticZeta},
};

#[test]
fn fundamental_discriminants_only() {
    for d in [
        -65535, -163, -24, -20, -15, -8, -7, -4, -3, 5, 8, 12, 13, 17, 24, 65521,
    ] {
        let z = QuadraticZeta::new(d).unwrap();
        assert_eq!(z.discriminant(), d);
        assert_eq!(z.character().order(), 2);
        assert!(z.character().is_primitive());
    }
    for d in [
        -36, -16, -12, -9, -5, -1, 0, 1, 2, 3, 4, 9, 16, 20, 25, 36, 45,
    ] {
        assert_eq!(QuadraticZeta::new(d), Err(Error::Domain), "{d}");
    }
    assert_eq!(QuadraticZeta::new(65537), Err(Error::ResourceLimit));
}

#[test]
fn splitting_and_local_factors() {
    let k = QuadraticZeta::new(-4).unwrap();
    for (p, d) in [(2, vec![1, -1]), (3, vec![1, 0, -1]), (5, vec![1, -2, 1])] {
        let f = k.euler_factor(p).unwrap();
        assert_eq!(
            f.polynomial().coeffs(),
            d.into_iter().map(Int::from).collect::<Vec<_>>()
        );
    }
    assert_eq!(k.euler_factor(9), Err(Error::Domain));
    assert_eq!(k.coefficients(1 + (1 << 20)), Err(Error::ResourceLimit));
    assert_eq!(k.summatory(1 + (1 << 48)), Err(Error::ResourceLimit));
    assert_eq!(k.coefficients(0).unwrap().through(), 0);
    assert_eq!(k.summatory(0).unwrap(), Int::ZERO);
}

#[test]
fn supplied_prime_powers_agree_with_sieve_and_local_factors() {
    for d in [-163, -7, -4, -3, 5, 8, 12, 21] {
        let k = QuadraticZeta::new(d).unwrap();
        let table = k.coefficients(16 * 27 * 25).unwrap();
        for i in 0..=4 {
            for j in 0..=3 {
                for h in 0..=2 {
                    let n = 2usize.pow(i) * 3usize.pow(j) * 5usize.pow(h);
                    let factors: Vec<_> = [(2, i), (3, j), (5, h)]
                        .into_iter()
                        .filter_map(|(p, e)| (e != 0).then_some((p, u64::from(e))))
                        .collect();
                    let value = k.coefficient_from_prime_powers(&factors).unwrap();
                    assert_eq!(&value, table.coefficient(n).unwrap(), "D={d}, n={n}");
                }
            }
        }
        for p in [2, 3, 5, 7, 11, 13] {
            let local = k.euler_factor(p).unwrap().coefficients(32).unwrap();
            for (e, a) in local.iter().enumerate().skip(1) {
                assert_eq!(
                    &k.coefficient_from_prime_powers(&[(p as u64, e as u64)])
                        .unwrap(),
                    a
                );
            }
        }
    }
}

#[test]
fn large_ideal_counts_and_invalid_prime_powers() {
    let k = QuadraticZeta::new(-4).unwrap();
    let count = |pairs: &[(u64, u64)]| k.coefficient_from_prime_powers(pairs);
    assert_eq!(count(&[]), Ok(Int::ONE));
    assert_eq!(count(&[(2, u64::MAX), (3, u64::MAX - 1)]), Ok(Int::ONE));
    assert_eq!(count(&[(3, u64::MAX), (5, u64::MAX)]), Ok(Int::ZERO));
    let split = [
        5, 13, 17, 29, 37, 41, 53, 61, 73, 89, 97, 101, 109, 113, 137, 149,
    ];
    assert_eq!(
        count(&split.map(|p| (p, u64::MAX))),
        Ok(Int::ONE.mul_2k(1024))
    );

    // The largest 64-bit prime is split for D=-4. For D=-7 it is inert
    // but its low 32 bits alone would give the wrong character value.
    let p = 18_446_744_073_709_551_557;
    assert_eq!(count(&[(p, u64::MAX)]), Ok(Int::ONE.mul_2k(64)));
    let k7 = QuadraticZeta::new(-7).unwrap();
    assert_eq!(k7.coefficient_from_prime_powers(&[(p, 1)]), Ok(Int::ZERO));
    for bad in [
        &[(0, 1)][..],
        &[(1, 1)],
        &[(2, 0)],
        &[(9, 1)],
        &[(5, 1), (5, 2)],
        &[(5, 1), (3, 2)],
        &[(3, 1), (7, 1), (9, 1)],
        &[(3, 1), (5, 0)],
    ] {
        assert_eq!(count(bad), Err(Error::Domain));
    }
    assert_eq!(
        count(&vec![(2, 1); (1 << 20) + 1]),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn sieve_and_hyperbola_agree_with_convolution() {
    for d in [-163, -84, -20, -7, -4, -3, 5, 8, 12, 21, 40, 401] {
        let k = QuadraticZeta::new(d).unwrap();
        let n = 1000;
        let a = k.coefficients(n).unwrap();
        let z = DirichletSeries::zeta(n).unwrap();
        assert_eq!(a, z.convolve(&z.twist(k.character()).unwrap()).unwrap());
        assert_eq!(
            a,
            DirichletSeries::from_euler_product(n, |p| k.euler_factor(p)).unwrap()
        );
        for (index, expected) in a.partial_sums().unwrap().iter().enumerate() {
            let end = index as u64 + 1;
            assert_eq!(&k.summatory(end).unwrap(), expected, "D={d}, N={end}");
        }
    }
}

#[test]
fn large_gaussian_disk() {
    let z = QuadraticZeta::new(-4).unwrap();
    // Each orbit under the four units has one point with x > 0 and y ≥ 0.
    for n in [99_999_999u64, 100_000_000, 100_000_001, 10_000_000_007] {
        let expected = (1..=n.isqrt())
            .map(|x| 1 + (n - x * x).isqrt())
            .sum::<u64>();
        assert_eq!(z.summatory(n).unwrap(), Int::from(expected));
    }
}

#[test]
fn special_values() {
    for (d, n, value) in [
        (-4, 0, "-1/4"),
        (-3, 0, "-1/6"),
        (-7, 0, "-1/2"),
        (-23, 0, "-3/2"),
        (-163, 11, "0"),
        (5, 0, "0"),
        (5, 1, "1/30"),
        (8, 1, "1/12"),
        (13, 2, "0"),
    ] {
        let z = QuadraticZeta::new(d).unwrap();
        assert_eq!(z.zeta_at_nonpositive(n), value.parse::<Rational>());
        assert_eq!(z.zeta_at_nonpositive(513), Err(Error::ResourceLimit));
    }
}

#[cfg(feature = "numberfield")]
#[test]
fn maximal_orders_and_large_discriminants() {
    use puremp::{NumberField, Poly};
    let field = |c: &[i64]| {
        NumberField::new(Poly::new(c.iter().copied().map(Rational::from).collect()))
            .unwrap()
            .maximal_order()
    };
    let quadratic = field(&[-5, 0, 1]);
    let z = quadratic.quadratic_zeta().unwrap();
    assert_eq!(z.discriminant(), 5);
    assert_eq!(
        z.coefficients(750).unwrap().coefficients(),
        quadratic.dedekind_zeta_coefficients(750).unwrap()
    );
    assert_eq!(field(&[-2, 0, 0, 1]).quadratic_zeta(), Err(Error::Domain));
    let large = field(&[-65537, 0, 1]);
    assert_eq!(large.quadratic_zeta(), Err(Error::ResourceLimit));
    let expected =
        DirichletSeries::from_euler_product(512, |p| large.dedekind_zeta_factor(&Int::from(p)))
            .unwrap();
    assert_eq!(
        large.dedekind_zeta_coefficients(512).unwrap(),
        expected.coefficients()
    );
}

#[test]
#[ignore = "paired release timings"]
fn quadratic_ideal_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    let z = QuadraticZeta::new(-163).unwrap();
    let n = 65536;
    let table = || z.coefficients(n).unwrap();
    let product = || DirichletSeries::from_euler_product(n, |p| z.euler_factor(p)).unwrap();
    let sum = || z.summatory(n as u64).unwrap();
    assert_eq!(product(), table());
    assert_eq!(sum(), table().summatory(n).unwrap());
    fn measure<T>(f: impl Fn() -> T) -> Duration {
        let start = Instant::now();
        black_box(f());
        start.elapsed()
    }
    let mut times = [
        Vec::with_capacity(9),
        Vec::with_capacity(9),
        Vec::with_capacity(9),
    ];
    for j in 0..9 {
        for t in 0..3 {
            let i = (j + t) % 3;
            times[i].push(match i {
                0 => measure(product),
                1 => measure(table),
                _ => measure(sum),
            });
        }
    }
    for (label, mut data) in ["Euler factors", "sieve", "hyperbola"]
        .into_iter()
        .zip(times)
    {
        data.sort_unstable();
        println!("{label} D=-163 through {n} median {:?}", data[4]);
    }
}
