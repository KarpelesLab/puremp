//! Formal first-order linear initial value problems.
#![cfg(feature = "series")]

use puremp::{Error, Int, ModInt, Rational, Ring, Taylor};

#[test]
fn closed_forms_and_manufactured_solutions() {
    for n in [0, 1, 2, 7, 32, 62, 63, 126, 129] {
        let t = Taylor::variable(Rational::ZERO, n);
        let x = Taylor::variable(Rational::ZERO, n + 1);
        let a = &t + &t;
        let b = Taylor::constant(Rational::ZERO, n);
        let y = a.solve_linear_ode(&b, Rational::ONE).unwrap();
        assert_eq!(y, x.pow(2).exp().unwrap());

        // a = 1/(1-t). Choose a dense solution and recover the forcing,
        // including its final coefficient of degree n.
        let a = (t.one() - t).checked_recip().unwrap();
        let y = (x.one() + x).checked_recip().unwrap();
        let low = Taylor::new(y.coefficients()[..=n].to_vec());
        let b = y.differentiate().unwrap() - a.mul(&low);
        assert_eq!(a.solve_linear_ode(&b, Rational::ONE).unwrap(), y);
        assert_eq!(
            a.zero().solve_linear_ode(&b, Rational::from(3)),
            b.antiderivative(Rational::from(3))
        );
    }
}

#[test]
fn modular_divisors_and_order_errors() {
    let z = ModInt::new(Int::ZERO, Int::from(5));
    let a = Taylor::constant(z.one(), 3);
    let b = Taylor::constant(z.clone(), 3);
    let y = a.solve_linear_ode(&b, z.one()).unwrap();
    assert_eq!(y.derivatives(), vec![z.one(); 5]);
    let long = Taylor::constant(z.clone(), 4);
    assert_eq!(a.solve_linear_ode(&long, z.clone()), Err(Error::Domain));
    assert_eq!(long.solve_linear_ode(&long, z), Err(Error::Domain));

    // A composite modulus can have a nonzero nonunit before the modulus.
    let z = ModInt::new(Int::ZERO, Int::from(4));
    let a = Taylor::constant(z.one(), 1);
    assert_eq!(a.solve_linear_ode(&a, z), Err(Error::Domain));
}

#[cfg(feature = "float")]
#[test]
fn floating_equation_and_nonfinite_data() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 144;
    let z = Float::zero(p);
    let t = Taylor::variable(z.clone(), 16);
    let a = t.one() - t.clone();
    let b = t.exp().unwrap();
    let y = a.solve_linear_ode(&b, -z.one()).unwrap();
    let low = Taylor::new(y.coefficients()[..=t.order()].to_vec());
    let error = y.differentiate().unwrap() - (&a * &low + b.clone());
    let tolerance = Float::from_int_exp(&Int::ONE, -132, p, Nearest);
    assert!(error.coefficients().iter().all(|c| c.abs() < tolerance));

    let mut bad = b.coefficients().to_vec();
    bad[16] = Float::infinity(p);
    let bad = Taylor::new(bad);
    assert_eq!(bad.solve_linear_ode(&b, z.clone()), Err(Error::Domain));
    assert_eq!(a.solve_linear_ode(&bad, z), Err(Error::Domain));
    assert_eq!(a.solve_linear_ode(&b, Float::nan(p)), Err(Error::Domain));
}

#[test]
fn dense_exponential_and_recursive_ode_residuals() {
    // exp(-ln(1-t)) = 1/(1-t). Every input and output term is nonzero
    // beyond the constant, including across the recursive block splits.
    for n in [63, 64, 95, 128, 171] {
        let mut log = vec![Rational::ZERO];
        log.extend((1..=n).map(|k| Rational::new(Int::ONE, Int::from(k))));
        let log = Taylor::new(log);
        let y = log.exp().unwrap();
        assert_eq!(y.coefficients(), vec![Rational::ONE; n + 1]);
        let multiplier = log.differentiate().unwrap();
        assert_eq!(
            multiplier
                .solve_linear_ode(&multiplier.zero(), Rational::ONE)
                .unwrap(),
            y
        );
    }
    // The first noninvertible degree can occur in a later block.
    let z = ModInt::new(Int::ZERO, Int::from(101));
    let a = Taylor::new(vec![z.one(); 129]);
    assert_eq!(a.solve_linear_ode(&a, z), Err(Error::Domain));
}
