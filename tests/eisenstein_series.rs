//! Exact Eisenstein series over real character pairs.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Rational,
    lfunctions::{
        DirichletCharacter as Character, DirichletSeries, EisensteinSeries, EulerFactor, QExpansion,
    },
};

fn series(k: u32, a: i64, b: i64) -> EisensteinSeries {
    EisensteinSeries::new(
        k,
        &Character::quadratic(a).unwrap(),
        &Character::quadratic(b).unwrap(),
    )
    .unwrap()
}

fn fraction(a: i64, b: i64) -> Rational {
    Rational::new(Int::from(a), Int::from(b))
}

#[test]
fn weight_one_theta_square_and_symmetric_constants() {
    let f = series(1, 1, -4);
    let g = series(1, -4, 1);
    assert_eq!(f.weight(), 1);
    assert_eq!(f.level(), 4);
    assert!(!f.is_quasimodular());
    assert_eq!(f.constant_term().unwrap(), fraction(1, 4));
    assert_eq!(g.coefficient(0).unwrap(), fraction(1, 4));
    let q = f.q_expansion(256).unwrap();
    assert_eq!(q, g.q_expansion(256).unwrap());
    let mut count = [0i64; 257];
    for x in -16i32..=16 {
        for y in -16i32..=16 {
            if let Some(c) = count.get_mut((x * x + y * y) as usize) {
                *c += 1;
            }
        }
    }
    assert_eq!(
        q.scale(&Rational::from(4)).unwrap().coefficients(),
        &count.map(Rational::from)
    );
    assert_eq!(series(1, 1, -3).constant_term().unwrap(), fraction(1, 6));
    assert_eq!(series(1, -3, 5).constant_term().unwrap(), Rational::ZERO);
}

#[test]
fn constant_one_normalization_and_weight_two_exception() {
    for k in [2, 4, 6, 8, 10, 12, 14, 32, 64, 128, 512] {
        let f = series(k, 1, 1);
        assert_eq!(f.level(), 1);
        assert_eq!(f.is_quasimodular(), k == 2);
        assert_eq!(f.coefficient(1).unwrap(), Rational::ONE);
        let c = f.constant_term().unwrap();
        let q = QExpansion::eisenstein(k, 12).unwrap();
        assert_eq!(f.q_expansion(12).unwrap(), q.scale(&c).unwrap());
        assert_eq!(
            f.coefficients(12),
            DirichletSeries::divisor_sigma(k - 1, 12)
        );
    }
    assert_eq!(series(2, 1, 1).constant_term().unwrap(), fraction(-1, 24));
    let f = series(2, 1, 5);
    assert!(!f.is_quasimodular());
    assert_eq!(f.constant_term().unwrap(), fraction(-1, 5));
    assert_eq!(f.coefficient(2).unwrap(), Rational::from(-1));
    let g = series(2, 5, 1);
    assert_eq!(g.constant_term().unwrap(), Rational::ZERO);
    assert_eq!(g.coefficient(2).unwrap(), Rational::ONE);
    assert_eq!(series(3, 1, -4).constant_term().unwrap(), fraction(-1, 4));
    assert_eq!(series(3, -4, 1).constant_term().unwrap(), Rational::ZERO);
}

fn divisor_sums(f: &EisensteinSeries, n: usize) -> Vec<Int> {
    let mut coefficients = vec![Int::ZERO; n];
    for d in 1..=n {
        let term = Int::from(d).pow(u64::from(f.weight() - 1));
        let sign = f.second_character().real_value(d).unwrap();
        for m in 1..=n / d {
            let x = &mut coefficients[m * d - 1];
            match sign * f.first_character().real_value(m).unwrap() {
                1 => *x += &term,
                -1 => *x -= &term,
                _ => (),
            }
        }
    }
    coefficients
}

#[test]
fn classical_eisenstein_tables_match_direct_divisor_sums() {
    // Cross both the single-coefficient shortcut and the native
    // arithmetic bound for the exponent 11 used in E₄³ and j.
    for (k, n) in [(4, 0), (4, 1), (4, 2), (4, 64), (12, 1024), (12, 2048)] {
        let f = series(k, 1, 1);
        let expected = divisor_sums(&f, n);
        let scaled = QExpansion::eisenstein(k, n)
            .unwrap()
            .scale(&f.constant_term().unwrap())
            .unwrap();
        assert_eq!(
            scaled.to_dirichlet_series().unwrap().coefficients(),
            expected
        );
    }
}

#[test]
fn sieve_and_isolated_arithmetic_match_the_divisor_definition() {
    for (k, a, b) in [
        (1, -4, 5),
        (1, 1, -3),
        (2, -3, -4),
        (3, 5, -4),
        (4, 8, 5),
        (7, -8, 8),
        (10, -4, -4),
        (13, 5, -7),
        (16, 5, 13),
        (32, 8, 1),
        (126, -11, -3),
        (512, -4, -3),
    ] {
        let f = series(k, a, b);
        let n = if k <= 32 { 512 } else { 80 };
        let expected = divisor_sums(&f, n);
        let table = f.coefficients(n).unwrap();
        assert_eq!(table.coefficients(), expected);
        assert!(table.is_multiplicative());
        assert_eq!(
            f.q_expansion(n).unwrap().to_dirichlet_series().unwrap(),
            table
        );
        assert_eq!(
            DirichletSeries::from_euler_product(n, |p| f.euler_factor(p)).unwrap(),
            table
        );
        for (i, value) in expected.into_iter().enumerate() {
            assert_eq!(
                f.coefficient(i + 1).unwrap(),
                Rational::from(value),
                "k={k}, n={}",
                i + 1
            );
        }
    }
}

#[test]
fn bad_primes_and_prime_powers() {
    let f = series(2, -4, -3);
    assert_eq!(f.level(), 12);
    for (p, expected) in [(2, vec![1, 2]), (3, vec![1, 1]), (5, vec![1, 4, -5])] {
        assert_eq!(
            f.euler_factor(p).unwrap().polynomial().coeffs(),
            expected.into_iter().map(Int::from).collect::<Vec<_>>()
        );
    }
    let g = series(3, -4, 8);
    assert_eq!(g.level(), 32);
    assert_eq!(g.euler_factor(2).unwrap().degree(), 0);
    assert_eq!(g.coefficient(2 * 65_537).unwrap(), Rational::ZERO);
    let p = 65_537;
    let big = f.euler_factor(p).unwrap().coefficient(1).unwrap();
    assert_eq!(f.coefficient(p).unwrap(), Rational::from(big.clone()));
    assert_eq!(
        f.coefficient(12 * p).unwrap(),
        Rational::from(big) * f.coefficient(12).unwrap()
    );
    let n = 1usize << (usize::BITS - 1);
    assert_eq!(f.coefficient(n).unwrap(), Rational::from(-Int::from(n)));
    #[cfg(target_pointer_width = "64")]
    {
        let p = (1usize << 61) - 1;
        assert_eq!(
            f.coefficient(p).unwrap(),
            Rational::from(f.euler_factor(p).unwrap().coefficient(1).unwrap())
        );
        assert_eq!(f.coefficient(65_537usize.pow(2)), Err(Error::ResourceLimit));
    }
}

#[test]
fn character_and_resource_checks() {
    let one = Character::principal(1).unwrap();
    let beta = Character::quadratic(-4).unwrap();
    let quartic =
        Character::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    for (k, a, b) in [
        (0, &one, &one),
        (1, &one, &one),
        (2, &one, &beta),
        (3, &beta, &beta),
        (2, &beta, &quartic),
        (2, &quartic, &beta),
        (2, &Character::principal(2).unwrap(), &one),
        (2, &beta, &Character::quadratic(-16).unwrap()),
    ] {
        assert_eq!(EisensteinSeries::new(k, a, b), Err(Error::Domain));
    }
    assert_eq!(
        EisensteinSeries::new(514, &one, &one),
        Err(Error::ResourceLimit)
    );
    let f = series(512, 1, 257);
    assert_eq!(f.constant_term(), Err(Error::ResourceLimit));
    assert_eq!(f.q_expansion(1), Err(Error::ResourceLimit));
    assert_eq!(f.coefficient(0), Err(Error::ResourceLimit));
    assert_eq!(f.coefficients(1).unwrap().coefficient(1), Some(&Int::ONE));
    assert_eq!(
        f.coefficient(3).unwrap(),
        Rational::from(f.euler_factor(3).unwrap().coefficient(1).unwrap())
    );
    let f = series(2, 1, 1);
    assert_eq!(f.coefficients(0).unwrap().through(), 0);
    assert_eq!(f.q_expansion(0).unwrap().through(), 0);
    for n in [0, 1, 4, 49] {
        assert_eq!(f.euler_factor(n), Err(Error::Domain));
    }
    assert_eq!(f.q_expansion(65_537), Err(Error::ResourceLimit));
    assert_eq!(f.coefficients((1 << 20) + 1), Err(Error::ResourceLimit));
    assert_eq!(f.coefficients(usize::MAX), Err(Error::ResourceLimit));
}

#[test]
#[ignore = "release timing and aggregate bounds for large Eisenstein tables"]
fn eisenstein_table_benchmark() {
    use std::time::Instant;
    for (k, n) in [
        (1, 1 << 20),
        (4, 65_536),
        (10, 65_536),
        (32, 65_536),
        (512, 8192),
    ] {
        let f = series(k, -4, if k == 1 { 5 } else { -3 });
        let start = Instant::now();
        let a = f.coefficients(n).unwrap();
        let sieve = start.elapsed();
        // The Euler product callback already receives a prime, so skip
        // testing primality again when timing the generic expansion.
        let start = Instant::now();
        let b = DirichletSeries::from_euler_product(n, |p| {
            let x = Int::from(f.first_character().real_value(p)?);
            let y = Int::from(f.second_character().real_value(p)?)
                .mul(&Int::from(p).pow(u64::from(k - 1)));
            EulerFactor::new(vec![Int::ONE, -(&x + &y), x.mul(&y)])
        })
        .unwrap();
        println!(
            "k={k} through {n}, sieve {sieve:?}, generic {:?}",
            start.elapsed()
        );
        assert_eq!(a, b);
    }
    assert_eq!(
        series(512, 1, 1).coefficients(65_536),
        Err(Error::ResourceLimit)
    );
}
