//! Independent coefficient formulas and inverses for finite Dirichlet tables.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{DirichletCharacter, DirichletSeries as Series, EulerFactor},
};

fn ints(xs: &[i64]) -> Vec<Int> {
    xs.iter().copied().map(Int::from_i64).collect()
}

fn series(xs: &[i64]) -> Series {
    Series::new(ints(xs)).unwrap()
}

// Slow direct sum over all divisors, deliberately independent of the
// multiplication and power code which scatters contributions by multiples.
fn product(a: &Series, b: &Series) -> Series {
    let values = (1..=a.through())
        .map(|m| {
            (1..=m)
                .filter(|d| m.is_multiple_of(*d))
                .map(|d| a.coefficient(d).unwrap() * b.coefficient(m / d).unwrap())
                .sum()
        })
        .collect();
    Series::new(values).unwrap()
}

#[test]
fn prefixes_and_summatory_coefficients() {
    let f = series(&[0, -2, 5, 0, 11, 0]);
    assert_eq!(f.through(), 6);
    assert_eq!(f.coefficients(), ints(&[0, -2, 5, 0, 11, 0]));
    assert_eq!(f.coefficient(0), None);
    assert_eq!(f.coefficient(7), None);
    assert_eq!(f.coefficient(usize::MAX), None);
    assert_eq!(f.coefficient(6), Some(&Int::ZERO));
    let sums = f.partial_sums().unwrap();
    assert_eq!(sums, ints(&[0, -2, 3, 3, 14, 14]));
    assert_eq!(f.summatory(0).unwrap(), Int::ZERO);
    for n in 1..=f.through() {
        assert_eq!(f.summatory(n).unwrap(), sums[n - 1]);
        assert_eq!(
            f.truncate(n).unwrap().into_coefficients(),
            &f.coefficients()[..n]
        );
    }
    assert_eq!(f.truncate(7), Err(Error::Domain));
    assert_eq!(f.summatory(7), Err(Error::Domain));
    assert_eq!(f.convolve(&series(&[1])), Err(Error::Domain));

    let empty = series(&[]);
    assert_eq!(f.truncate(0).unwrap(), empty);
    assert_eq!(empty.inverse(), Err(Error::Domain));
    assert_eq!(empty.pow(-2), Err(Error::Domain));
    assert_eq!(empty.pow(17).unwrap(), empty);
    assert_eq!(empty.to_euler_product(), Err(Error::Domain));
    assert_eq!(Series::unit(1).unwrap().to_euler_product().unwrap(), []);
}

#[test]
fn powers_match_repeated_naive_products() {
    for n in [1, 4, 13, 50, 128] {
        let unit = Series::unit(n).unwrap();
        for first in [-2, -1, 0, 1, 5] {
            let mut values: Vec<_> = (0..n)
                .map(|j| Int::from((j * j + 3 * j + 13) % 11) - Int::from(5))
                .collect();
            values[0] = Int::from(first);
            let a = Series::new(values).unwrap();
            let mut expected = unit.clone();
            for k in 0..=10 {
                assert_eq!(
                    a.pow(k).unwrap(),
                    expected,
                    "k = {k}, n = {n}, a1 = {first}"
                );
                expected = product(&expected, &a);
            }
            if first == -1 || first == 1 {
                let b = a.inverse().unwrap();
                assert_eq!(product(&a, &b), unit);
                let mut expected = unit.clone();
                for k in 1..=5 {
                    expected = product(&expected, &b);
                    assert_eq!(a.pow(-k).unwrap(), expected);
                }
            } else {
                let error = if first == 0 {
                    Error::DivisionByZero
                } else {
                    Error::Domain
                };
                assert_eq!(a.inverse(), Err(error));
                assert_eq!(a.pow(-2), Err(error));
            }
        }
    }
}

#[test]
fn exact_large_powers_and_resource_bounds() {
    // (1 − 2^(-s))^r has coefficients (-1)^j binom(r,j) at powers of two.
    let mut v = vec![Int::ZERO; 256];
    v[0] = Int::ONE;
    v[1] = -Int::ONE;
    let f = Series::new(v).unwrap();
    for exponent in [i64::MIN, i64::MAX, -73, 13] {
        let g = f.pow(exponent).unwrap();
        let mut binomial = Int::ONE;
        let mut j = 0;
        for n in 1usize..=256 {
            if n.is_power_of_two() {
                assert_eq!(g.coefficient(n), Some(&binomial));
                binomial =
                    (binomial * (Int::from(j) - Int::from(exponent))).div_exact(&Int::from(j + 1));
                j += 1;
            } else {
                assert_eq!(g.coefficient(n), Some(&Int::ZERO));
            }
        }
    }
    let z = Series::zeta(256).unwrap();
    assert_eq!(
        z.pow(i64::MIN)
            .unwrap()
            .convolve(&z.pow(i64::MAX).unwrap())
            .unwrap(),
        z.inverse().unwrap()
    );
    assert_eq!(
        series(&[0, 2, 4]).pow(i64::MAX).unwrap(),
        series(&[0, 0, 0])
    );
    assert_eq!(series(&[2, 1]).pow(i64::MAX), Err(Error::ResourceLimit));
    assert_eq!(Series::unit(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(Series::zeta(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(Series::divisor_sigma(513, 1), Err(Error::ResourceLimit));
    assert_eq!(
        Series::from_euler_product(usize::MAX, |_| unreachable!()),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn divisor_sums_and_mobius_inversion() {
    let n = 300;
    let zeta = Series::zeta(n).unwrap();
    let mu = zeta.inverse().unwrap();
    assert_eq!(
        mu.truncate(12).unwrap(),
        series(&[1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0])
    );
    assert_eq!(mu.convolve(&zeta).unwrap(), Series::unit(n).unwrap());
    for k in [0, 1, 2, 5, 11, 99] {
        let sigma = Series::divisor_sigma(k, n).unwrap();
        let powers =
            Series::new((1..=n).map(|d| Int::from(d).pow(u64::from(k))).collect()).unwrap();
        assert_eq!(sigma, powers.convolve(&zeta).unwrap());
        assert_eq!(powers, mu.convolve(&sigma).unwrap());
        assert_eq!(sigma, product(&powers, &zeta));
    }
}

#[test]
fn divisor_sieve_matches_local_euler_factors() {
    for (k, n) in [
        (0, 0),
        (512, 1),
        (512, 257),
        (0, 4096),
        (3, 4096),
        (10, 4096),
        (11, 4096),
    ] {
        let expected = Series::from_euler_product(n, |p| {
            let power = Int::from(p).pow(u64::from(k));
            EulerFactor::new(vec![Int::ONE, -&power - Int::ONE, power])
        })
        .unwrap();
        assert_eq!(Series::divisor_sigma(k, n).unwrap(), expected);
    }
    assert_eq!(
        Series::divisor_sigma(0, (1 << 20) + 1),
        Err(Error::ResourceLimit)
    );
    assert_eq!(Series::divisor_sigma(513, 0), Err(Error::ResourceLimit));
}

#[test]
fn euler_recovery_respects_known_prime_powers() {
    let sigma = Series::divisor_sigma(1, 100).unwrap();
    let factors = sigma.to_euler_product().unwrap();
    assert_eq!(factors.len(), 25);
    let mut iter = factors.into_iter();
    let expanded = Series::from_euler_product(100, |p| {
        let (prime, factor) = iter.next().unwrap();
        assert_eq!(prime, p);
        assert_eq!(sigma.euler_factor(p)?, factor);
        let mut expected = vec![Int::ONE, -Int::from(p + 1)];
        if p * p <= 100 {
            expected.push(Int::from(p));
        }
        assert_eq!(factor.polynomial().coeffs(), expected);
        Ok(factor)
    })
    .unwrap();
    assert_eq!(expanded, sigma);
    assert!(iter.next().is_none());
    for p in [0, 1, 4, 9, 101, usize::MAX] {
        assert_eq!(sigma.euler_factor(p), Err(Error::Domain));
    }
    // A mixed index can fail multiplicativity even with valid prime powers.
    let bad = series(&[1, 1, 1, 1, 1, 4]);
    assert_eq!(
        bad.euler_factor(2).unwrap().polynomial().coeffs(),
        ints(&[1, -1])
    );
    assert_eq!(bad.to_euler_product(), Err(Error::Domain));
    let unnormalized = series(&[-1, 3]);
    assert_eq!(unnormalized.euler_factor(2), Err(Error::Domain));
    assert_eq!(unnormalized.to_euler_product(), Err(Error::Domain));
}

#[test]
fn twists_include_imprimitive_characters_and_complex_partial_sums() {
    let q = DirichletCharacter::quadratic(-4)
        .unwrap()
        .induce(12)
        .unwrap();
    let n = 144;
    let z = Series::zeta(n).unwrap();
    let chi = Series::from_character(&q, n).unwrap();
    assert_eq!(z.twist(&q).unwrap(), chi);
    assert_eq!(
        chi.truncate(12).unwrap(),
        series(&[1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0])
    );
    let a = Series::divisor_sigma(5, n).unwrap();
    let twisted = a.twist(&q).unwrap();
    assert_eq!(
        twisted.convolve(&chi).unwrap(),
        a.convolve(&z).unwrap().twist(&q).unwrap()
    );
    for (p, factor) in a.to_euler_product().unwrap() {
        assert_eq!(
            factor.twist(&q, p).unwrap(),
            twisted.euler_factor(p).unwrap()
        );
    }
    let sums = a.twisted_summatory(&q, n).unwrap();
    assert_eq!(&sums[0] - &sums[1], twisted.summatory(n).unwrap());
    assert_eq!(a.twisted_summatory(&q, n + 1), Err(Error::Domain));
    let quartic =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])
            .unwrap();
    let x = series(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(
        x.twisted_summatory(&quartic, 6).unwrap(),
        ints(&[7, 2, 4, 3])
    );
    assert_eq!(a.twist(&quartic), Err(Error::Domain));
    assert_eq!(Series::from_character(&quartic, 0), Err(Error::Domain));
    let f = EulerFactor::from_parameters(&[Int::ONE]).unwrap();
    assert_eq!(f.twist(&quartic, 2), Err(Error::Domain));
    assert_eq!(f.twist(&q, 4), Err(Error::Domain));
}

#[test]
fn reusable_plan_matches_mixed_prime_factors_and_detects_corruption() {
    use puremp::lfunctions::EulerProductPlan;
    assert!(matches!(
        EulerProductPlan::new(usize::MAX),
        Err(Error::ResourceLimit)
    ));
    for n in [0, 1, 2, 3, 4, 5, 15, 16, 17, 48, 49, 50, 1024, 8193] {
        let plan = EulerProductPlan::new(n).unwrap();
        assert_eq!(plan.through(), n);
        for phase in 0..=3 {
            let factor = |p| {
                let c = match (p + phase) % 4 {
                    0 => vec![1],
                    1 => vec![1, 0, -1],
                    2 => vec![1, 2, 5],
                    _ => vec![1, -3, 0, -1],
                };
                EulerFactor::new(ints(&c))
            };
            let expected = Series::from_euler_product(n, factor).unwrap();
            let mut primes = Vec::new();
            let actual = plan
                .expand(|p| {
                    primes.push(p);
                    factor(p)
                })
                .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.is_multiplicative(), n > 0);
            assert!(primes.windows(2).all(|x| x[0] < x[1]));
            if n >= 6 {
                let mut bad = actual.into_coefficients();
                bad[5] += &Int::ONE;
                assert!(!Series::new(bad).unwrap().is_multiplicative());
            }
        }
    }
    let plan = EulerProductPlan::new(100).unwrap();
    let mut seen = Vec::new();
    let result = plan.expand(|p| {
        seen.push(p);
        if p == 5 {
            Err(Error::NoConvergence)
        } else {
            EulerFactor::new(vec![Int::ONE])
        }
    });
    assert_eq!(result, Err(Error::NoConvergence));
    assert_eq!(seen, [2, 3, 5]);
    assert_eq!(
        plan.expand(|_| EulerFactor::new(vec![Int::ONE])).unwrap(),
        Series::unit(100).unwrap()
    );
}
