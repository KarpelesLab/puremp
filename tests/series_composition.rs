//! Formal substitution and compositional inversion.
#![cfg(feature = "series")]

use puremp::{Error, Int, ModInt, Rational, Ring, Taylor};

fn q(n: i64) -> Rational {
    Rational::from(n)
}

// Independent full-width Horner evaluation with schoolbook products.
fn product<T: Ring>(a: &Taylor<T>, b: &Taylor<T>) -> Taylor<T> {
    let mut out = vec![a.value().zero(); a.order() + 1];
    for (i, x) in a.coefficients().iter().enumerate() {
        for (v, y) in out[i..].iter_mut().zip(b.coefficients()) {
            if !x.is_zero() && !y.is_zero() {
                *v = v.clone() + x.clone() * y.clone();
            }
        }
    }
    Taylor::new(out)
}

fn horner<T: Ring>(outer: &Taylor<T>, inner: &Taylor<T>) -> Taylor<T> {
    let mut out = outer.zero();
    for c in outer.coefficients().iter().rev() {
        let mut values = product(&out, inner).coefficients().to_vec();
        values[0] = c.clone();
        out = Taylor::new(values);
    }
    out
}

#[test]
fn truncated_and_blocked_products_match_schoolbook() {
    for order in [0, 1, 7, 14, 15, 16, 20, 31, 32, 33, 48] {
        let f = Taylor::new((0..=order).map(|i| q((i * 3) % 7 - 3)).collect());
        let g = Taylor::new((0..=order).map(|i| q((i * 5) % 11)).collect());
        assert_eq!(f.mul(&g), product(&f, &g));
        assert_eq!(f.compose(&g).unwrap(), horner(&f, &g));
    }
    let t = Taylor::variable(q(0), 64);
    let f = Taylor::new((0..=64).map(|i| q(i % 5 - 2)).collect());
    let sparse = t.pow(3) - t.pow(8) + t.pow(15);
    for g in [t.zero(), t.clone(), t.pow(3), -t.pow(2), sparse] {
        assert_eq!(f.compose(&g).unwrap(), horner(&f, &g));
    }
    // Coefficients above floor(64/3) cannot contribute.
    let only_high = t.pow(22);
    assert_eq!(only_high.compose(&t.pow(3)).unwrap(), t.zero());
}

#[test]
fn inverse_expansions_and_both_compositions() {
    let t = Taylor::variable(q(0), 19);
    let e = t.exp().unwrap();
    assert_eq!(
        (&e - &t.one()).revert().unwrap(),
        (&t.one() + &t).ln().unwrap()
    );
    // W(t) is the inverse of t exp(t). Its kth derivative at zero is
    // (-k)^(k-1) for every positive k.
    let w = (&t * &e).revert().unwrap();
    for (k, derivative) in w.derivatives().iter().enumerate().skip(1) {
        assert_eq!(derivative, &q(-(k as i64)).pow(k as i32 - 1));
    }
    let nonlinear = -t.clone() - t.clone() + t.pow(3) + t.pow(7);
    for input in [t.clone(), t.clone() - t.pow(15), nonlinear, e - t.one()] {
        let inverse = input.revert().unwrap();
        assert_eq!(input.compose(&inverse).unwrap(), t);
        assert_eq!(inverse.compose(&input).unwrap(), t);
        assert_eq!(inverse.revert().unwrap(), input);
    }
}

#[test]
fn inversion_needs_only_an_invertible_linear_term() {
    assert_eq!(Taylor::variable(q(0), 0).revert(), Err(Error::Domain));
    assert_eq!(Taylor::variable(q(1), 5).revert(), Err(Error::Domain));
    assert_eq!(
        Taylor::variable(q(0), 5).pow(2).revert(),
        Err(Error::Domain)
    );
    let linear = Taylor::new(vec![q(0), q(-3)]);
    assert_eq!(
        linear.revert().unwrap().coefficients(),
        [q(0), q(-1).div(&q(3))]
    );

    let residue = |n| ModInt::new(Int::from(n), Int::from(8));
    assert_eq!(
        Taylor::new(vec![residue(0), residue(2)]).revert(),
        Err(Error::Domain)
    );
    // Newton correction only inverts the linear coefficient, even when
    // some degrees are divisible by the characteristic.
    for p in [2, 3, 5] {
        let t = Taylor::variable(ModInt::new(Int::ZERO, Int::from(p)), 26);
        let f = &t + &t.pow(p as u64);
        let inv = f.revert().unwrap();
        assert_eq!(f.compose(&inv).unwrap(), t);
        assert_eq!(inv.compose(&f).unwrap(), t);
    }
}

#[cfg(feature = "float")]
#[test]
fn rounded_composition_keeps_horner_order() {
    use puremp::{Float, RoundingMode::Nearest};
    let scalar = |i: i64| Float::from_int(&Int::from(i), 13 + i.unsigned_abs() % 9, Nearest);
    let f = Taylor::new((0..=30).map(|i| scalar(i * 3 % 11 - 5)).collect());
    let g = Taylor::new((0..=30).map(|i| scalar(i * 5 % 7)).collect());
    let expected = horner(&f, &g);
    let actual = f.compose(&g).unwrap();
    assert_eq!(actual, expected);
    for (a, b) in actual.coefficients().iter().zip(expected.coefficients()) {
        assert_eq!(a.precision(), b.precision());
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
    }

    let f = Taylor::new(vec![Float::zero(10), Float::zero(50), scalar(2)]);
    let g = Taylor::variable(Float::zero(7), 2);
    for inner in [g.zero(), g] {
        let result = f.compose(&inner).unwrap();
        assert_eq!(result.coefficient(2).unwrap().precision(), 50);
    }

    let t = Taylor::variable(Float::zero(176), 17);
    let g = (t.exp().unwrap() - t.one()).revert().unwrap();
    let error = &g - &(&t.one() + &t).ln().unwrap();
    let tolerance = Float::from_int_exp(&Int::ONE, -140, 176, Nearest);
    assert!(error.coefficients().iter().all(|v| v.abs() < tolerance));
    for bad in [Float::nan(64), Float::infinity(64)] {
        assert_eq!(
            Taylor::new(vec![Float::zero(64), scalar(1), bad]).revert(),
            Err(Error::Domain)
        );
    }
}

#[test]
fn binomial_inverses_with_rational_scales() {
    for n in [31, 32, 33, 47, 64] {
        let t = Taylor::variable(q(0), n);
        for m in 2..=9 {
            let mut coefficients = vec![q(0); n + 1];
            coefficients[1] = "-3/2".parse().unwrap();
            coefficients[m] = "2/7".parse().unwrap();
            let f = Taylor::new(coefficients);
            let g = f.revert().unwrap();
            assert_eq!(f.compose(&g).unwrap(), t);
            assert_eq!(g.compose(&f).unwrap(), t);
        }
    }
    let t = Taylor::variable(q(0), 256);
    let inverse = (&t - &t.pow(2)).revert().unwrap();
    for (k, c) in inverse.coefficients().iter().enumerate().skip(1) {
        let expected = Rational::new(Int::binomial(2 * k as u64 - 2, k as u64 - 1), Int::from(k));
        assert_eq!(c, &expected);
    }
}

#[test]
fn reversion_at_uneven_precision_steps() {
    for n in [34, 45, 63, 65, 77, 94, 131] {
        let z = ModInt::new(Int::ZERO, Int::from(3));
        let t = Taylor::variable(z.clone(), n);
        let f = Taylor::new(
            (0..=n)
                .map(|i| {
                    if i == 1 || (i >= 5 && i % 4 != 0) {
                        z.one()
                    } else {
                        z.clone()
                    }
                })
                .collect(),
        );
        let g = f.revert().unwrap();
        assert_eq!(f.compose(&g).unwrap(), t);
        assert_eq!(g.compose(&f).unwrap(), t);
    }
}

#[test]
fn short_inner_powers_match_full_horner() {
    for order in [15, 16, 17, 32, 47] {
        let outer = Taylor::new((0..=order).map(|k| q(k as i64 % 5 - 2)).collect());
        for degree in [2, 3, 5, 7, 8] {
            let mut terms = vec![q(0); order + 1];
            terms[1] = q(-2);
            terms[degree] = q(3);
            let inner = Taylor::new(terms);
            assert_eq!(outer.compose(&inner).unwrap(), horner(&outer, &inner));
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn sparse_right_operand_preserves_rounded_order() {
    use puremp::{Float, RoundingMode::Nearest};
    let scalar = |i: i64| Float::from_int(&Int::from(i), 7 + i.unsigned_abs() % 11, Nearest);
    let f = Taylor::new((0..=48).map(|k| scalar(k * 5 % 37 - 17)).collect());
    let mut terms = vec![Float::zero(23); 49];
    for (k, c) in [(1, 13), (13, -19), (31, 17), (47, 31)] {
        terms[k] = scalar(c);
    }
    let g = Taylor::new(terms);
    for (expected, actual) in [
        (product(&f, &g), f.mul(&g)),
        (horner(&f, &g), f.compose(&g).unwrap()),
    ] {
        assert_eq!(actual, expected);
        for (x, y) in actual.coefficients().iter().zip(expected.coefficients()) {
            assert_eq!(x.precision(), y.precision());
            assert_eq!(x.is_sign_negative(), y.is_sign_negative());
        }
    }
}
