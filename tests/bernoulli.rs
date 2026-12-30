//! Exact identities independent of the tangent recurrence.
#![cfg(feature = "rational")]

use puremp::{Error, Int, Rational};

fn r(x: &str) -> Rational {
    x.parse().unwrap()
}

#[test]
fn numbers_satisfy_binomial_recurrence() {
    let b = Rational::bernoulli_numbers(96).unwrap();
    assert_eq!(b.len(), 97);
    assert_eq!(Rational::bernoulli_numbers(0).unwrap(), [Rational::ONE]);
    assert_eq!(b[1], r("-1/2"));
    assert_eq!(b[12], r("-691/2730"));
    assert_eq!(
        b[60],
        r("-1215233140483755572040304994079820246041491/56786730")
    );
    for n in 1..b.len() {
        assert_eq!(Rational::bernoulli(n as u64).unwrap(), b[n]);
        let mut sum = Rational::ZERO;
        for (k, x) in b[..=n].iter().enumerate() {
            sum.addmul(&Rational::from(Int::binomial(n as u64 + 1, k as u64)), x);
        }
        assert!(sum.is_zero(), "n={n}");
    }
}

#[test]
fn polynomial_differences_and_reflection() {
    for x in [
        r("-5/3"),
        r("-2"),
        r("0"),
        r("1/2"),
        r("7/11"),
        r("18446744073709551619/18446744073709551617"),
    ] {
        let y = x.add(&Rational::ONE);
        let complement = Rational::ONE.sub(&x);
        for n in 0..=20 {
            let b = x.bernoulli_polynomial(n).unwrap();
            let e = x.euler_polynomial(n).unwrap();
            let signed = |a: &Rational| if n % 2 == 1 { a.neg() } else { a.clone() };
            assert_eq!(complement.bernoulli_polynomial(n).unwrap(), signed(&b));
            assert_eq!(complement.euler_polynomial(n).unwrap(), signed(&e));
            assert_eq!(
                y.euler_polynomial(n).unwrap().add(&e),
                x.pow(n as i32).mul(&Rational::from(2))
            );
            if n > 0 {
                assert_eq!(
                    y.bernoulli_polynomial(n).unwrap().sub(&b),
                    x.pow(n as i32 - 1).mul(&Rational::from(Int::from(n)))
                );
            }
        }
    }
    for (n, v) in [1, 0, -1, 0, 5, 0, -61, 0, 1385, 0, -50521]
        .into_iter()
        .enumerate()
    {
        assert_eq!(Int::euler_number(n as u64), Ok(Int::from(v)));
    }
}

#[test]
fn exact_zeta_values_and_character_specialization() {
    assert_eq!(Rational::riemann_zeta_at_nonpositive(0), Ok(r("-1/2")));
    assert_eq!(Rational::riemann_zeta_at_nonpositive(1), Ok(r("-1/12")));
    assert_eq!(Rational::riemann_zeta_at_nonpositive(3), Ok(r("1/120")));
    let a = r("1/3");
    let mut power = Rational::ONE;
    for n in 0..=40 {
        let z = a.hurwitz_zeta_at_nonpositive(n).unwrap();
        let shifted = r("4/3").hurwitz_zeta_at_nonpositive(n).unwrap();
        assert_eq!(shifted.add(&power), z);
        power = power.mul(&a);
        let riemann = Rational::riemann_zeta_at_nonpositive(n).unwrap();
        assert_eq!(
            Rational::ONE.hurwitz_zeta_at_nonpositive(n).unwrap(),
            riemann
        );
        assert_eq!(
            r("1/2").hurwitz_zeta_at_nonpositive(n).unwrap(),
            riemann.mul(&Rational::power_of_two(-(n as i32)).sub(&Rational::ONE))
        );
        #[cfg(feature = "lfunctions")]
        {
            let chi = puremp::lfunctions::DirichletCharacter::quadratic(-3).unwrap();
            let difference = z.sub(&r("2/3").hurwitz_zeta_at_nonpositive(n).unwrap());
            assert_eq!(
                chi.l_at_nonpositive(n).unwrap(),
                difference.mul(&Rational::from(3).pow(n as i32))
            );
        }
    }
}

#[test]
fn faulhaber_on_word_and_large_endpoints() {
    for n in [0, 1, 2, 25] {
        for k in 0..=15 {
            let direct: Int = (1..=n).map(|a| Int::from(a).pow(k)).sum();
            assert_eq!(Int::from(n).power_sum(k).unwrap(), direct);
        }
    }
    let n = Int::pow10(100);
    let triangular = n.mul(&n.add_u64(1)).div_2k_trunc(1);
    assert_eq!(n.power_sum(0).unwrap(), n);
    assert_eq!(n.power_sum(1).unwrap(), triangular);
    assert_eq!(n.power_sum(3).unwrap(), triangular.square());
    assert_eq!(
        n.power_sum(37)
            .unwrap()
            .sub(&n.sub_u64(1).power_sum(37).unwrap()),
        n.pow(37)
    );
}

#[test]
fn invalid_inputs_and_budgets() {
    assert_eq!(Int::from(-1).power_sum(0), Err(Error::Domain));
    for x in [r("0"), r("-1/2")] {
        assert_eq!(x.hurwitz_zeta_at_nonpositive(2), Err(Error::Domain));
    }
    assert_eq!(Rational::bernoulli(2049), Err(Error::ResourceLimit));
    assert_eq!(
        Rational::bernoulli_numbers(u64::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Rational::riemann_zeta_at_nonpositive(u64::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        r("2/3").euler_polynomial(u64::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Rational::power_of_two(-4096).bernoulli_polynomial(64),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Int::ONE.mul_2k(4096).power_sum(63),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn signed_euler_numbers_match_polynomials() {
    let half = Rational::power_of_two(-1);
    for n in 0..=96 {
        // Translation at 1/2 exercises the general polynomial at 3/2.
        let value = r("3/2").euler_polynomial(n).unwrap();
        let signed = Rational::from(Int::euler_number(n).unwrap());
        assert_eq!(
            signed,
            half.euler_polynomial(n)
                .unwrap()
                .mul(&Rational::power_of_two(n as i32))
        );
        assert_eq!(
            signed,
            Rational::from(2).sub(&value.mul(&Rational::power_of_two(n as i32))),
            "E_{n}"
        );
    }
    assert_eq!(Int::euler_number(2047), Ok(Int::ZERO));
    assert_eq!(Int::euler_number(2048), Err(Error::ResourceLimit));
}

#[cfg(feature = "poly")]
#[test]
fn exact_polynomial_coefficients_and_derivatives() {
    use puremp::Poly;

    let points = [r("-5/3"), r("0"), r("1/2"), r("1"), r("13/7")];
    let mut previous = [Poly::zero(), Poly::zero()];
    for n in 0..=48 {
        let b = Poly::<Rational>::bernoulli(n).unwrap();
        let e = Poly::<Rational>::euler(n).unwrap();
        for (p, prev) in [&b, &e].into_iter().zip(&previous) {
            assert_eq!(p.degree(), Some(n as usize));
            assert_eq!(p.coeff(n as usize), Rational::ONE);
            assert_eq!(
                p.derivative(),
                prev.scalar_mul(&Rational::from(Int::from(n)))
            );
        }
        assert_eq!(b.coeff(0), Rational::bernoulli(n).unwrap());
        for x in &points {
            assert_eq!(b.eval(x), x.bernoulli_polynomial(n).unwrap());
            assert_eq!(e.eval(x), x.euler_polynomial(n).unwrap());
        }
        previous = [b, e];
    }
    for n in [2049, u64::MAX] {
        assert_eq!(Poly::<Rational>::bernoulli(n), Err(Error::ResourceLimit));
    }
    for n in [2048, u64::MAX] {
        assert_eq!(Poly::<Rational>::euler(n), Err(Error::ResourceLimit));
    }
}

#[cfg(feature = "poly")]
#[test]
#[ignore = "large exact polynomial limits, run in release mode"]
fn polynomial_degree_limits() {
    use puremp::Poly;
    let b = Poly::<Rational>::bernoulli(2048).unwrap();
    let e = Poly::<Rational>::euler(2047).unwrap();
    assert_eq!(b.degree(), Some(2048));
    assert_eq!(e.degree(), Some(2047));
    assert_eq!(b.coeff(0), Rational::bernoulli(2048).unwrap());
    assert_eq!(e.coeff(0), Rational::ZERO.euler_polynomial(2047).unwrap());
    for p in [r("1/3"), r("-2")] {
        assert_eq!(b.eval(&p), p.bernoulli_polynomial(2048).unwrap());
        assert_eq!(e.eval(&p), p.euler_polynomial(2047).unwrap());
    }
}
