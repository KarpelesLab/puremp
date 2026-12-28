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

#[test]
fn second_order_oscillator_and_variable_coefficients() {
    for n in [0, 1, 2, 9, 32] {
        let t = Taylor::variable(Rational::ZERO, n);
        let x = Taylor::variable(Rational::ZERO, n + 2);
        let z = t.zero();
        for (initial, slope, expected) in [
            (Rational::ONE, Rational::ZERO, x.cos().unwrap()),
            (Rational::ZERO, Rational::ONE, x.sin().unwrap()),
        ] {
            let y = z
                .solve_second_order_ode(&-t.one(), &z, initial, slope)
                .unwrap();
            assert_eq!(y, expected);
        }

        let a = (t.one() - t.clone()).checked_recip().unwrap();
        let b = t.one() + t.pow(2);
        let y = (x.one() + x).checked_recip().unwrap();
        let dy = y.differentiate().unwrap();
        let low = |f: &Taylor<Rational>| Taylor::new(f.coefficients()[..=n].to_vec());
        let forcing = dy.differentiate().unwrap() - a.mul(&low(&dy)) - b.mul(&low(&y));
        assert_eq!(
            a.solve_second_order_ode(&b, &forcing, Rational::ONE, -Rational::ONE)
                .unwrap(),
            y
        );
    }
}

#[test]
fn second_order_requires_all_input_orders_and_divisors() {
    let z = ModInt::new(Int::ZERO, Int::from(5));
    let a = Taylor::constant(z.clone(), 2);
    let y = a
        .solve_second_order_ode(&a.one(), &a, z.one(), z.one())
        .unwrap();
    assert_eq!(y.derivatives(), vec![z.one(); 5]);
    let b = Taylor::constant(z.clone(), 3);
    for (a, b, f) in [(&a, &b, &a), (&b, &b, &a), (&b, &b, &b)] {
        assert_eq!(
            a.solve_second_order_ode(b, f, z.clone(), z.clone()),
            Err(Error::Domain)
        );
    }
}

#[cfg(feature = "float")]
#[test]
fn second_order_rounded_solution_and_finite_inputs() {
    use puremp::{Float, RoundingMode::Nearest};
    let p = 144;
    let x = Float::from_f64(0.5, p, Nearest);
    let t = Taylor::variable(Float::zero(p), 14);
    let c = x.exp(p, Nearest);
    let y = t
        .solve_second_order_ode(&(t.one() - t.clone()), &t.zero(), c.clone(), c.clone())
        .unwrap();
    let expected = Taylor::variable(x.round(2 * p, Nearest), 16).exp().unwrap();
    let tolerance = Float::from_int_exp(&Int::ONE, -135, p, Nearest);
    for (actual, exact) in y.coefficients().iter().zip(expected.coefficients()) {
        assert!(((actual - exact) / exact.clone()).abs() < tolerance);
    }
    let bad = Taylor::constant(Float::infinity(p), 14);
    assert_eq!(
        t.solve_second_order_ode(&bad, &t, c.clone(), c.clone()),
        Err(Error::Domain)
    );
    assert_eq!(
        t.solve_second_order_ode(&t, &t, c, Float::nan(p)),
        Err(Error::Domain)
    );
}
