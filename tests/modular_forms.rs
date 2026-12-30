//! Exact level-one q expansions, with independent formal series identities.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Rational,
    lfunctions::{DirichletSeries, QExpansion},
};

fn q(values: &[i64]) -> Vec<Rational> {
    values.iter().copied().map(Rational::from).collect()
}

fn e(k: u32, n: usize) -> QExpansion {
    QExpansion::eisenstein(k, n).unwrap()
}

#[test]
fn normalized_eisenstein_series() {
    for (weight, terms) in [
        (2, [1, -24, -72, -96, -168]),
        (4, [1, 240, 2160, 6720, 17520]),
        (6, [1, -504, -16632, -122976, -532728]),
        (8, [1, 480, 61920, 1050240, 7926240]),
    ] {
        let f = e(weight, 4);
        assert_eq!(f.first_exponent(), 0);
        assert_eq!(f.through(), 4);
        assert_eq!(f.coefficients(), q(&terms));
        assert_eq!(f.truncate(0).unwrap(), e(weight, 0));
    }
    let e12 = e(12, 10);
    assert_eq!(e12.coefficient(1), Some(&"65520/691".parse().unwrap()));
    assert_eq!(e12.to_dirichlet_series(), Err(Error::Domain));
    let e4 = e(4, 100);
    let e6 = e(6, 100);
    assert_eq!(e4.mul(&e4).unwrap(), e(8, 100));
    assert_eq!(e4.mul(&e6).unwrap(), e(10, 100));
    assert_eq!(e6.mul(&e(8, 100)).unwrap(), e(14, 100));
}

#[test]
fn ramanujan_differential_identities() {
    let n = 128;
    let (e2, e4, e6) = (e(2, n), e(4, n), e(6, n));
    assert_eq!(
        e2.theta().unwrap().scale(&Rational::from(12)).unwrap(),
        e2.mul(&e2).unwrap().sub(&e4).unwrap()
    );
    assert_eq!(
        e4.theta().unwrap().scale(&Rational::from(3)).unwrap(),
        e2.mul(&e4).unwrap().sub(&e6).unwrap()
    );
    assert_eq!(
        e6.theta().unwrap().scale(&Rational::from(2)).unwrap(),
        e2.mul(&e6).unwrap().sub(&e4.mul(&e4).unwrap()).unwrap()
    );
    let delta = QExpansion::discriminant(n).unwrap();
    assert_eq!(delta.theta().unwrap(), e2.mul(&delta).unwrap());
    let scaled = e4
        .mul(&e4)
        .unwrap()
        .mul(&e4)
        .unwrap()
        .sub(&e6.mul(&e6).unwrap())
        .unwrap();
    assert_eq!(scaled, delta.scale(&Rational::from(1728)).unwrap());
}

#[test]
fn eta_product_and_ramanujan_coefficients() {
    let n = 120;
    // Direct product q ∏(1−q^m)^24 modulo q^(n+1).
    let mut expected = vec![Int::ZERO; n + 1];
    expected[1] = Int::ONE;
    for m in 1..n {
        for _ in 0..24 {
            for j in (m..=n).rev() {
                let a = expected[j - m].clone();
                expected[j] -= &a;
            }
        }
    }
    let delta = QExpansion::discriminant(n).unwrap();
    let tau = DirichletSeries::ramanujan_tau(n).unwrap();
    assert_eq!(tau.coefficients(), &expected[1..]);
    assert_eq!(delta.to_dirichlet_series().unwrap(), tau);
    assert!(tau.is_multiplicative());
    assert_eq!(
        delta.truncate(8).unwrap().coefficients(),
        q(&[0, 1, -24, 252, -1472, 4830, -6048, -16744, 84480])
    );
    assert_eq!(QExpansion::discriminant(0).unwrap().coefficients(), q(&[0]));
}

#[test]
fn j_invariant_laurent_principal_part_and_identity() {
    let j = QExpansion::j_invariant(255).unwrap();
    assert_eq!(j.first_exponent(), -1);
    assert_eq!(j.through(), 255);
    assert_eq!(j.truncate(0).unwrap(), QExpansion::j_invariant(0).unwrap());
    assert_eq!(
        j.truncate(10).unwrap().coefficients(),
        q(&[
            1,
            744,
            196884,
            21493760,
            864299970,
            20245856256,
            333202640600,
            4252023300096,
            44656994071935,
            401490886656000,
            3176440229784420,
            22567393309593600,
        ])
    );
    assert_eq!(
        j.theta().unwrap().truncate(2).unwrap().coefficients(),
        q(&[-1, 0, 196884, 42987520])
    );
    let j_delta = j.mul(&QExpansion::discriminant(260).unwrap()).unwrap();
    let e4 = e(4, 256);
    let e4_cube = e4.mul(&e4).unwrap().mul(&e4).unwrap();
    assert_eq!(j_delta.first_exponent(), -1);
    assert_eq!(j_delta.through(), 256);
    assert_eq!(j_delta.coefficient(-1), Some(&Rational::ZERO));
    assert_eq!(&j_delta.coefficients()[1..], e4_cube.coefficients());
    let short_delta = QExpansion::discriminant(50).unwrap();
    assert_eq!(short_delta.mul(&j).unwrap().through(), 49);
}

#[test]
fn laurent_algebra_includes_implicit_zeros_and_reduced_fractions() {
    let a = QExpansion::new(-2, q(&[1, 2, 0, 1, 2])).unwrap();
    let b = QExpansion::new(1, q(&[4, 0, 5, 7])).unwrap();
    assert_eq!(a.add(&b).unwrap().coefficients(), q(&[1, 2, 0, 5, 2]));
    assert_eq!(b.sub(&a).unwrap().coefficients(), q(&[-1, -2, 0, 3, -2]));
    assert_eq!(
        b.to_dirichlet_series().unwrap().coefficients(),
        [4, 0, 5, 7].map(Int::from)
    );
    let c = a.mul(&b).unwrap();
    assert_eq!((c.first_exponent(), c.through()), (-1, 2));
    assert_eq!(c.coefficients(), q(&[4, 8, 5, 21]));
    let zero = QExpansion::new(-2, q(&[0, 0, 0, 0])).unwrap();
    assert_eq!(zero.mul(&zero).unwrap().through(), 3);
    let r = QExpansion::new(
        -1,
        ["1/2", "-2/3", "5/6"].map(|s| s.parse().unwrap()).to_vec(),
    )
    .unwrap();
    assert_eq!(
        r.mul(&r).unwrap().coefficients(),
        ["1/4", "-2/3", "23/18"].map(|s| s.parse::<Rational>().unwrap())
    );
    let leading = QExpansion::new(3, q(&[1, 2])).unwrap();
    assert_eq!(
        leading.to_dirichlet_series().unwrap().coefficients(),
        [0, 0, 1, 2].map(Int::from)
    );
}

#[test]
fn invalid_weights_ranges_and_size_limits() {
    for weight in [0, 1, 3, 13] {
        assert_eq!(QExpansion::eisenstein(weight, 10), Err(Error::Domain));
    }
    assert_eq!(QExpansion::eisenstein(514, 10), Err(Error::ResourceLimit));
    assert_eq!(
        QExpansion::eisenstein(2, usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::discriminant(usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(QExpansion::j_invariant(8193), Err(Error::ResourceLimit));
    assert_eq!(QExpansion::new(1, Vec::new()), Err(Error::Domain));
    for first in [i32::MIN, i32::MAX, -65537, 65536] {
        assert_eq!(
            QExpansion::new(first, q(&[1, 1])),
            Err(Error::ResourceLimit)
        );
    }
    let high = QExpansion::new(65536, q(&[1])).unwrap();
    assert_eq!(high.mul(&high), Err(Error::ResourceLimit));
    let j = QExpansion::j_invariant(0).unwrap();
    assert_eq!(j.truncate(-2), Err(Error::Domain));
    assert_eq!(j.truncate(1), Err(Error::Domain));
    for index in [i32::MIN, i32::MAX, -2, 1] {
        assert_eq!(j.coefficient(index), None);
    }
    let large_denominator = Rational::new(Int::ONE, Int::ONE.mul_2k(262144));
    let x = QExpansion::new(0, vec![large_denominator]).unwrap();
    assert_eq!(x.mul(&x), Err(Error::ResourceLimit));
    let mut xs = vec![Rational::ONE; 1024];
    xs[0] = Rational::from(Int::ONE.mul_2k(1 << 16));
    let x = QExpansion::new(0, xs).unwrap();
    assert_eq!(x.mul(&x), Err(Error::ResourceLimit));
}

#[test]
fn hecke_eigenforms_at_primes_and_composites() {
    let n = 255;
    let delta = QExpansion::discriminant(n).unwrap();
    let e12 = e(12, n);
    let sigma = DirichletSeries::divisor_sigma(11, n).unwrap();
    for m in [1, 2, 3, 4, 6, 8, 9, 12, 25, 64, 127, 255] {
        let end = (n / m) as i32;
        assert_eq!(
            delta.hecke(12, m).unwrap(),
            delta
                .truncate(end)
                .unwrap()
                .scale(delta.coefficient(m as i32).unwrap())
                .unwrap()
        );
        let eigenvalue = Rational::from(sigma.coefficient(m).unwrap().clone());
        assert_eq!(
            e12.hecke(12, m).unwrap(),
            e12.truncate(end).unwrap().scale(&eigenvalue).unwrap()
        );
    }
}

#[test]
fn hecke_algebra_and_laurent_coefficients() {
    let j = QExpansion::j_invariant(100).unwrap();
    let t2 = j.hecke(0, 2).unwrap();
    assert_eq!(t2.coefficient(-2), Some(&"1/2".parse().unwrap()));
    assert_eq!(t2.coefficient(-1), Some(&Rational::ZERO));
    assert_eq!(t2.coefficient(0), Some(&Rational::from(1116)));
    assert_eq!(t2.coefficient(1), j.coefficient(2));
    assert_eq!(
        j.u_operator(2)
            .unwrap()
            .add(
                &j.v_operator(2)
                    .unwrap()
                    .scale(&"1/2".parse().unwrap())
                    .unwrap()
            )
            .unwrap(),
        t2
    );
    for f in [j, e(4, 90), QExpansion::new(-4, q(&[1, 0, -2])).unwrap()] {
        assert_eq!(f.hecke(0, 1).unwrap(), f);
        for p in [2, 3, 5] {
            assert_eq!(f.v_operator(p).unwrap().u_operator(p).unwrap(), f);
            // T_p² = T_{p²} + p^{k−1} T_1 on arbitrary Laurent polynomials.
            let twice = f.hecke(4, p).unwrap().hecke(4, p).unwrap();
            let p2 = f.hecke(4, p * p).unwrap();
            let correction = f.scale(&Rational::from(Int::from(p).pow(3))).unwrap();
            assert_eq!(twice, p2.add(&correction).unwrap());
        }
        assert_eq!(
            f.hecke(4, 6).unwrap(),
            f.hecke(4, 3).unwrap().hecke(4, 2).unwrap()
        );
    }
    let missing = QExpansion::new(1, q(&[2, 3])).unwrap();
    assert_eq!(missing.u_operator(3).unwrap().coefficients(), q(&[0]));
    assert_eq!(missing.hecke(4, 3).unwrap().coefficients(), q(&[0]));
}

#[test]
fn scalar_tau_and_local_hecke_polynomials() {
    use puremp::lfunctions::{EulerFactor, ramanujan_tau};
    let n = 1024;
    let tau = DirichletSeries::ramanujan_tau(n).unwrap();
    let rebuilt = DirichletSeries::from_euler_product(n, |p| {
        EulerFactor::hecke(12, p, tau.coefficient(p).unwrap().clone())
    })
    .unwrap();
    assert_eq!(rebuilt, tau);
    let f = EulerFactor::ramanujan(2).unwrap();
    assert_eq!(f.polynomial().coeffs(), [1, 24, 2048].map(Int::from));
    assert_eq!(ramanujan_tau(0).unwrap(), Int::ZERO);
    for i in 1..=128 {
        assert_eq!(tau.coefficient(i), Some(&ramanujan_tau(i).unwrap()));
    }
    let sigma = DirichletSeries::divisor_sigma(11, n).unwrap();
    for (a, b) in tau.coefficients().iter().zip(sigma.coefficients()) {
        assert!((a - b).rem_euclid(&Int::from(691)).is_zero());
    }
    for j in 1..=(usize::BITS - 2) {
        let a = ramanujan_tau(1usize << (j - 1)).unwrap();
        let b = ramanujan_tau(1usize << j).unwrap();
        let c = ramanujan_tau(1usize << (j + 1)).unwrap();
        assert_eq!(c, -b.mul_u64(24) - a.mul_u64(2048));
    }
}

#[test]
fn hecke_bounds_and_invalid_indices() {
    use puremp::lfunctions::{EulerFactor, ramanujan_tau};
    let f = QExpansion::j_invariant(3).unwrap();
    assert_eq!(f.hecke(4, 0), Err(Error::Domain));
    assert_eq!(f.hecke(u32::MAX, 1), Err(Error::ResourceLimit));
    assert_eq!(f.v_operator(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(f.u_operator(0), Err(Error::Domain));
    assert_eq!(f.v_operator(65536), Err(Error::ResourceLimit));
    let pole = QExpansion::new(-65536, q(&[1])).unwrap();
    assert_eq!(pole.hecke(0, 65536), Err(Error::ResourceLimit));
    assert_eq!(EulerFactor::hecke(0, 2, Int::ZERO), Err(Error::Domain));
    assert_eq!(EulerFactor::hecke(12, 6, Int::ONE), Err(Error::Domain));
    assert_eq!(EulerFactor::ramanujan(1), Err(Error::Domain));
    assert_eq!(ramanujan_tau(65537), Err(Error::ResourceLimit));
}

#[test]
fn large_tau_matches_the_hecke_recurrence() {
    use puremp::lfunctions::ramanujan_tau;
    let tau = DirichletSeries::ramanujan_tau(8192).unwrap();
    assert!(tau.coefficients().iter().any(|x| x.bit_len() > 64));
    for n in [
        13,
        17,
        97,
        509,
        4093,
        4096,
        2 * 3 * 997,
        79 * 79,
        8000,
        8191,
        8192,
    ] {
        assert_eq!(tau.coefficient(n), Some(&ramanujan_tau(n).unwrap()));
    }
}

#[test]
fn serre_derivatives_and_real_twists() {
    use puremp::lfunctions::DirichletCharacter;
    let n = 70;
    let e4 = e(4, n);
    let e6 = e(6, n);
    let delta = QExpansion::discriminant(n).unwrap();
    assert_eq!(
        e4.serre_derivative(4).unwrap(),
        e6.scale(&"-1/3".parse().unwrap()).unwrap()
    );
    assert_eq!(
        e6.serre_derivative(6).unwrap(),
        e(8, n).scale(&"-1/2".parse().unwrap()).unwrap()
    );
    assert!(
        delta
            .serre_derivative(12)
            .unwrap()
            .coefficients()
            .iter()
            .all(Rational::is_zero)
    );
    assert_eq!(delta.serre_derivative(513), Err(Error::ResourceLimit));
    let j = QExpansion::j_invariant(n).unwrap();
    assert_eq!(j.serre_derivative(0).unwrap(), j.theta().unwrap());
    assert_eq!(
        j.mul(&delta).unwrap().serre_derivative(12).unwrap(),
        j.theta().unwrap().mul(&delta).unwrap()
    );
    let chi = DirichletCharacter::quadratic(-4).unwrap();
    let twisted = j.twist(&chi).unwrap();
    assert_eq!(
        twisted.truncate(3).unwrap().coefficients(),
        q(&[-1, 0, 196884, 0, -864299970])
    );
    assert_eq!(
        delta.twist(&chi).unwrap().to_dirichlet_series().unwrap(),
        delta.to_dirichlet_series().unwrap().twist(&chi).unwrap()
    );
    let quartic =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])
            .unwrap();
    assert_eq!(delta.twist(&quartic), Err(Error::Domain));
}

#[test]
fn level_one_triangular_bases() {
    use puremp::lfunctions::ModularFormBasis;
    let n = 30;
    for weight in 0..=60 {
        let dimension = (0..=weight / 6)
            .filter(|b| (weight - 6 * b) % 4 == 0)
            .count();
        let basis = ModularFormBasis::new(weight, n).unwrap();
        assert_eq!(basis.weight(), weight);
        assert_eq!(basis.through(), n);
        assert_eq!(basis.dimension(), dimension);
        for (j, f) in basis.forms().iter().enumerate() {
            assert_eq!(f.through(), n as i32);
            assert!(f.coefficients()[..j].iter().all(Rational::is_zero));
            assert_eq!(f.coefficient(j as i32), Some(&Rational::ONE));
        }
        let coordinates = (0..dimension)
            .map(|j| Rational::new(Int::from(2 * j + 1), Int::from(j + 2)))
            .collect::<Vec<_>>();
        let f = basis.compose(&coordinates).unwrap();
        assert_eq!(basis.decompose(&f).unwrap(), coordinates);
        if weight >= 4 && dimension != 0 {
            let normalized = e(weight, n);
            let c = basis.decompose(&normalized).unwrap();
            assert_eq!(c[0], Rational::ONE);
            assert_eq!(basis.compose(&c).unwrap(), normalized);
        }
    }
    let basis = ModularFormBasis::new(12, n).unwrap();
    assert_eq!(
        basis.decompose(&e(12, n)).unwrap(),
        [Rational::ONE, "-432000/691".parse().unwrap()]
    );
    let short_delta = QExpansion::new(1, q(&[1, -24, 252])).unwrap();
    assert_eq!(basis.decompose(&short_delta).unwrap(), q(&[0, 1]));
    let zero_pole = QExpansion::new(-1, q(&[0, 0, 1, -24, 252])).unwrap();
    assert_eq!(basis.decompose(&zero_pole).unwrap(), q(&[0, 1]));
}

#[test]
fn hecke_matrices_and_relations() {
    use puremp::{Matrix, lfunctions::ModularFormBasis};
    let basis = ModularFormBasis::new(12, 50).unwrap();
    assert_eq!(
        basis.hecke_matrix(2).unwrap(),
        Matrix::new(2, 2, q(&[2049, 0, -1296000, -24]))
    );
    let basis = ModularFormBasis::new(36, 80).unwrap();
    let t2 = basis.hecke_matrix(2).unwrap();
    let t3 = basis.hecke_matrix(3).unwrap();
    assert_eq!(t2.mul(&t3), t3.mul(&t2));
    assert_eq!(t2.mul(&t3), basis.hecke_matrix(6).unwrap());
    let t4 = basis.hecke_matrix(4).unwrap();
    let square = t2.mul(&t2);
    for i in 0..basis.dimension() {
        for j in 0..basis.dimension() {
            let correction = if i == j {
                Rational::from(1i64 << 35)
            } else {
                Rational::ZERO
            };
            assert_eq!(square.get(i, j), &t4.get(i, j).add(&correction));
        }
    }
    assert_eq!(
        ModularFormBasis::new(2, 0)
            .unwrap()
            .hecke_matrix(2)
            .unwrap()
            .rows(),
        0
    );
    assert_eq!(
        ModularFormBasis::new(0, 0)
            .unwrap()
            .hecke_matrix(6)
            .unwrap()
            .as_slice(),
        q(&[2])
    );
}

#[test]
fn basis_precision_and_inconsistent_data() {
    use puremp::lfunctions::ModularFormBasis;
    assert_eq!(ModularFormBasis::new(24, 1), Err(Error::Domain));
    assert_eq!(ModularFormBasis::new(514, 20), Err(Error::ResourceLimit));
    assert_eq!(
        ModularFormBasis::new(0, usize::MAX),
        Err(Error::ResourceLimit)
    );
    let basis = ModularFormBasis::new(24, 12).unwrap();
    assert_eq!(basis.compose(&q(&[1, 2])), Err(Error::Domain));
    assert_eq!(basis.decompose(&e(24, 1)), Err(Error::Domain));
    assert_eq!(basis.decompose(&e(24, 13)), Err(Error::Domain));
    assert_eq!(
        basis.decompose(&QExpansion::j_invariant(8).unwrap()),
        Err(Error::Domain)
    );
    let mut altered = e(24, 12).coefficients().to_vec();
    altered[12] = Rational::ZERO;
    assert_eq!(
        basis.decompose(&QExpansion::new(0, altered).unwrap()),
        Err(Error::Domain)
    );
    assert!(basis.hecke_matrix(6).is_ok());
    assert_eq!(basis.hecke_matrix(7), Err(Error::Domain));
    assert_eq!(basis.hecke_matrix(0), Err(Error::Domain));
    assert_eq!(basis.hecke_matrix(65537), Err(Error::ResourceLimit));
}

#[test]
fn q_products_and_partitions() {
    let n = 200;
    let p = QExpansion::partitions(n).unwrap();
    let mut counts = vec![Int::ZERO; n + 1];
    counts[0] = Int::ONE;
    for part in 1..=n {
        for i in part..=n {
            let prev = counts[i - part].clone();
            counts[i] += prev;
        }
    }
    assert_eq!(
        p.to_dirichlet_series().unwrap().coefficients(),
        &counts[1..]
    );
    assert_eq!(p.coefficient(0), Some(&Rational::ONE));
    assert_eq!(
        QExpansion::partitions(1000).unwrap().coefficient(1000),
        Some(&"24061467864032622473692149727991".parse().unwrap())
    );
    let euler = QExpansion::q_product(&[(1, 1)], n).unwrap();
    let identity = QExpansion::q_product(&[], n).unwrap();
    assert_eq!(p.mul(&euler).unwrap(), identity);
    assert_eq!(
        QExpansion::q_product(&[(1, -2), (3, 4), (1, 2), (3, -4)], n).unwrap(),
        identity
    );
    // Distinct parts and odd parts give the same partition counts.
    let distinct = QExpansion::q_product(&[(2, 1), (1, -1)], n).unwrap();
    let mut odd = vec![Int::ZERO; n + 1];
    odd[0] = Int::ONE;
    for part in (1..=n).step_by(2) {
        for i in part..=n {
            let prev = odd[i - part].clone();
            odd[i] += prev;
        }
    }
    assert_eq!(
        distinct.to_dirichlet_series().unwrap().coefficients(),
        &odd[1..]
    );
}

#[test]
fn eta_quotient_includes_the_laurent_shift() {
    let n = 80;
    let delta = QExpansion::discriminant(n).unwrap();
    assert_eq!(QExpansion::eta_quotient(&[(1, 24)], n).unwrap(), delta);
    let reciprocal = QExpansion::eta_quotient(&[(1, -24)], n).unwrap();
    assert_eq!(reciprocal.first_exponent(), -1);
    assert_eq!(
        reciprocal.truncate(2).unwrap().coefficients(),
        q(&[1, 24, 324, 3200])
    );
    let one = delta.mul(&reciprocal).unwrap();
    assert_eq!(one.first_exponent(), -1);
    assert_eq!(one.through(), 79);
    assert_eq!(one.coefficient(-1), Some(&Rational::ZERO));
    assert_eq!(
        &one.coefficients()[1..],
        QExpansion::q_product(&[], 79).unwrap().coefficients()
    );
    let quotient = QExpansion::eta_quotient(&[(1, 24), (2, -24)], n).unwrap();
    assert_eq!(
        quotient.truncate(2).unwrap().coefficients(),
        q(&[1, -24, 276, -2048])
    );
    assert_eq!(
        QExpansion::eta_quotient(&[(2, 24)], 1)
            .unwrap()
            .coefficients(),
        q(&[0, 0])
    );
}

#[test]
fn integer_lattice_theta_series() {
    let n = 128;
    let theta = QExpansion::theta_series(1, n).unwrap();
    assert_eq!(
        theta,
        QExpansion::eta_quotient(&[(2, 5), (1, -2), (4, -2)], n).unwrap()
    );
    let squares = QExpansion::theta_series(2, n).unwrap();
    assert_eq!(theta.mul(&theta).unwrap(), squares);
    let four = QExpansion::theta_series(4, n).unwrap();
    assert_eq!(squares.mul(&squares).unwrap(), four);
    assert_eq!(
        QExpansion::theta_series(0, n).unwrap(),
        QExpansion::q_product(&[], n).unwrap()
    );
    for i in 1..=n {
        // Jacobi's four-square theorem.
        let sigma = (1..=i).filter(|d| i % d == 0 && d % 4 != 0).sum::<usize>();
        assert_eq!(
            four.coefficient(i as i32),
            Some(&Rational::from(Int::from(8 * sigma)))
        );
    }
}

#[test]
fn product_limits_and_fractional_shifts() {
    assert_eq!(QExpansion::eta_quotient(&[(1, 1)], 8), Err(Error::Domain));
    assert_eq!(QExpansion::q_product(&[(0, 1)], 8), Err(Error::Domain));
    assert_eq!(
        QExpansion::q_product(&[(usize::MAX, 1)], 8),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::q_product(&[(1, i32::MIN)], 8),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::q_product(&[(1, 1); 65], 8),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::q_product(&[(1, 500), (3, -13)], 8),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::eta_quotient(&[(1, -24)], 8192),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::partitions(usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(QExpansion::theta_series(513, 8), Err(Error::ResourceLimit));
}

// Multiply each (1−q^m) directly or divide by it, using no
// divisor-sum, pentagonal, triangular or block recurrence.
fn finite_product(factors: &[(usize, i32)], n: usize) -> Vec<Rational> {
    let mut a = vec![Int::ZERO; n + 1];
    a[0] = Int::ONE;
    for &(d, r) in factors {
        for m in (d..=n).step_by(d) {
            for _ in 0..r.unsigned_abs() {
                for i in m..=n {
                    let j = if r < 0 { i } else { n - (i - m) };
                    let (left, right) = a.split_at_mut(j);
                    if r < 0 {
                        right[0] += &left[j - m];
                    } else {
                        right[0] -= &left[j - m];
                    }
                }
            }
        }
    }
    a.into_iter().map(Rational::from).collect()
}

#[test]
fn many_q_factors_match_direct_multiplication_across_block_sizes() {
    let mut factors: Vec<_> = (1..=60)
        .map(|d| (d, if d % 3 == 0 { 2 } else { -1 }))
        .collect();
    factors.extend([(5, 1), (8, -3), (1, -1), (13, 1)]);
    for n in [0, 7, 8, 16, 62, 63, 64, 65, 127, 128, 129, 255, 512] {
        let expected = finite_product(&factors, n);
        assert_eq!(
            QExpansion::q_product(&factors, n).unwrap().coefficients(),
            expected
        );
    }
    for factors in [
        vec![(1, 1), (2, -1), (3, -1), (5, 1)],
        vec![(3, -2), (7, -1), (11, 1), (13, 1), (2, 3)],
        (1..=8).map(|d| (d, -2)).collect(),
        (1..=8).map(|d| (d * 32, 1)).collect(),
    ] {
        let expected = finite_product(&factors, 300);
        assert_eq!(
            QExpansion::q_product(&factors, 300).unwrap().coefficients(),
            expected
        );
    }
    let factors: Vec<_> = (1..=8).map(|d| (d, -2)).collect();
    let eta = QExpansion::eta_quotient(&factors, 300).unwrap();
    assert_eq!(eta.first_exponent(), -3);
    assert_eq!(eta.coefficients(), finite_product(&factors, 303));
}

// Compute the Cauchy product independently using the common
// denominator of the unreduced input fractions.
fn check_product(a: &[Int], b: &[Int], denominator: i32, padded: bool) {
    let len = if padded {
        a.len() + b.len() + 2
    } else {
        a.len().min(b.len())
    };
    let series = |first, xs: &[Int]| {
        let mut coefficients: Vec<_> = xs
            .iter()
            .map(|x| Rational::new(x.clone(), Int::from(denominator)))
            .collect();
        if padded {
            coefficients.resize(len, Rational::ZERO);
        }
        QExpansion::new(first, coefficients).unwrap()
    };
    let got = series(-7, a).mul(&series(5, b)).unwrap();
    assert_eq!((got.first_exponent(), got.through()), (-2, len as i32 - 3));
    let mut expected = vec![Int::ZERO; len];
    for (i, x) in a.iter().take(len).enumerate() {
        for (z, y) in expected[i..].iter_mut().zip(b) {
            z.addmul(x, y);
        }
    }
    let expected: Vec<_> = expected
        .into_iter()
        .map(|x| Rational::new(x, Int::from(denominator * denominator)))
        .collect();
    assert_eq!(got.coefficients(), expected);
}

#[test]
fn signed_products_across_limb_boundaries() {
    // Vary the left operand width one bit at a time to cover all
    // possible offsets of a coefficient within a limb.
    let b: Vec<_> = (0..32).map(|i| Int::from((17 * i + 3) % 31 - 15)).collect();
    for width in 1..=132 {
        let max = Int::ONE.mul_2k(width) - Int::ONE;
        let a: Vec<_> = (0..35)
            .map(|i| match i % 5 {
                0 => max.clone(),
                1 => Int::ONE,
                2 => Int::ZERO,
                3 => -Int::ONE,
                _ => -&max,
            })
            .collect();
        check_product(&a, &b, 1, true);
    }
    for n in [31, 32, 33, 63, 64, 65, 129] {
        let a: Vec<_> = (0..n)
            .map(|i| Int::from(7 - (i * 5) % 19).mul_2k((3 * i) as u64))
            .collect();
        check_product(&a, &a, 35, true);
        check_product(&a, &b, 35, false);
    }
}

#[test]
fn signed_products_with_long_borrows() {
    // Let X = q^128. In −1 + X² the borrow starting at the constant
    // term runs right through to the omitted high digit.
    let mut a = vec![Int::ZERO; 129];
    a[0] = -Int::ONE;
    a[128] = Int::ONE;
    let mut b = a.clone();
    b[0] = Int::ONE;
    check_product(&a, &b, 1, true);
    check_product(&a, &a, 1, true);
    b[0] = -Int::ONE;
    b[128] = -Int::ONE;
    check_product(&a, &b, 1, true);
    check_product(&a, &b, 1, false);
}

#[test]
fn signed_products_with_exceptionally_wide_terms() {
    let mut a = vec![Int::ONE; 96];
    let mut b = vec![-Int::ONE; 96];
    a[0] = -Int::ONE.mul_2k(2048);
    a[95] = Int::ONE.mul_2k(1536);
    check_product(&a, &b, 1, true);
    check_product(&b, &a, 1, false);
    b[40] = Int::ONE.mul_2k(1792);
    // Three wide terms use the ordinary dense path.
    check_product(&a, &b, 3, false);
    a[0] = Int::ONE;
    // The product of the two wide terms lies beyond the prefix.
    check_product(&a, &b, 5, false);
    check_product(&a, &b, 5, true);
    // The narrow product is identically zero.
    b.fill(Int::ZERO);
    b[0] = Int::ONE.mul_2k(1536);
    b[95] = -Int::ONE.mul_2k(2048);
    a.fill(Int::ONE);
    check_product(&a, &b, 1, true);
}

#[test]
fn high_weight_basis_matches_independent_monomial_products() {
    use puremp::lfunctions::ModularFormBasis;
    // Cross the order crossover at dimension 5, cover every seed
    // weight, and check all 43 rows at maximum weight.
    for (k, n) in [
        (48, 64),
        (48, 65),
        (52, 32),
        (54, 32),
        (56, 32),
        (58, 32),
        (62, 32),
        (512, 48),
    ] {
        let b = ModularFormBasis::new(k, n).unwrap();
        let e4 = e(4, n);
        let e6 = e(6, n);
        let delta = QExpansion::discriminant(n).unwrap();
        let mut unit = vec![Rational::ZERO; n + 1];
        unit[0] = Rational::ONE;
        let mut delta_power = QExpansion::new(0, unit).unwrap();
        let mut e4_powers = vec![delta_power.clone()];
        for i in 0..k as usize / 4 {
            e4_powers.push(e4_powers[i].mul(&e4).unwrap());
        }
        for (j, f) in b.forms().iter().enumerate() {
            let wt = k as usize - 12 * j;
            let mut g = if wt % 4 == 0 {
                e4_powers[wt / 4].clone()
            } else {
                e4_powers[(wt - 6) / 4].mul(&e6).unwrap()
            };
            if j != 0 {
                delta_power = delta_power.mul(&delta).unwrap().truncate(n as i32).unwrap();
                g = g.mul(&delta_power).unwrap();
            }
            assert_eq!(&g, f, "weight={k}, n={n}, j={j}");
        }
    }
}
